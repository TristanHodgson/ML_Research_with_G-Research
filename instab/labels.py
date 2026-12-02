"""
Offline labelling of runs: did a run fail, how, when, and where did it start.

Labels are a pure function of a run's logged statistics (stats/*.parquet), status.json and
config.json, so the definitions can be changed and every run relabelled without retraining
(scripts/label_runs.py). The online FailureMonitor only decides when to stop a run.

Per run (RunLabels.to_dict(), written to labels.json):

  outcome        healthy | nan_inf | diverged | unrecovered_spike | crashed | incomplete
  failure_mode   how it failed:
                   sudden_nan            NaN/Inf with no loss spike or divergence before it
                   spike_then_nan        a loss spike that never recovered, then NaN/Inf
                   divergence_then_nan   sustained loss divergence, then NaN/Inf
                   divergence            sustained divergence without NaN/Inf
                   unrecovered_spike     a spike after which loss stays elevated, no NaN/divergence
  t_fail         onset step of the failure episode (earliest spike/divergence/NaN step of the episode)
  t_nan, t_div   first non-finite step; onset of the final sustained divergence
  events         every loss spike (recovered or not), divergence and NaN event
  nan            for NaN/Inf: the first non-finite tensor in execution order, and its phase
  mechanisms     heuristic scores over the window before t_fail (attention-logit growth, output-logit
                 growth, FP8 saturation/underflow, update/grad spikes, weight growth, activation
                 outliers, attention-entropy collapse); each with the tensor/layer where it is largest
  first_anomalies  the earliest tensors whose statistics left their trailing range before t_fail

`experiment.family`/`severity` are copied in as `family`/`severity` for analysis only.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from instab.telemetry import load_scalars, load_tensor_stats


@dataclass
class LabelConfig:
    spike_window: int = 50          # trailing window for the spike baseline (median, MAD)
    spike_k: float = 6.0            # spike if loss > median + k * 1.4826 * MAD ...
    spike_min_jump: float = 0.3     # ... and loss - median > this many nats
    warmup_ignore: int = 100        # no spike/divergence detection before this step (baseline not settled)
    recover_steps: int = 300        # a spike is recovered if loss returns to baseline within this many steps
    recover_tol: float = 0.1        # "returned to baseline" = median-filtered loss <= baseline + max(2*sigma, tol)
    smooth: int = 21                # median filter width for divergence detection
    divergence_margin: float = 1.0  # diverged if smoothed loss stays > running min + margin ...
    divergence_patience: int = 100  # ... for at least this many steps, through the end of the run
    precursor_window: int = 200     # window before t_fail used for mechanism scores / anomalies
    anomaly_k: float = 8.0          # robust z-score for "anomalous" in first_anomalies
    anomaly_top: int = 15


@dataclass
class Event:
    type: str                       # loss_spike | divergence | nan_inf
    start: int
    peak: int | None = None
    end: int | None = None
    magnitude: float | None = None  # nats above baseline at the peak
    zscore: float | None = None
    recovered: bool | None = None   # spikes only; None = run ended before it could be decided


@dataclass
class RunLabels:
    run_id: str
    outcome: str
    failure_mode: str | None = None
    failed: bool = False
    t_fail: int | None = None
    t_nan: int | None = None
    t_div: int | None = None
    steps_logged: int = 0
    num_steps: int = 0
    status: str | None = None
    stop_reason: str | None = None
    n_spikes: int = 0
    n_spikes_recovered: int = 0
    first_spike: int | None = None
    events: list[Event] = field(default_factory=list)
    nan: dict | None = None
    mechanisms: dict = field(default_factory=dict)
    first_anomalies: list[dict] = field(default_factory=list)
    family: list[str] = field(default_factory=list)
    severity: dict = field(default_factory=dict)
    label_config: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


# ----------------------------------------------------------------------------
# Loss-curve events

def _robust_baseline(loss: np.ndarray, t: int, w: int) -> tuple[float, float]:
    win = loss[max(0, t - w):t]
    win = win[np.isfinite(win)]
    if len(win) < max(5, w // 4):
        return math.nan, math.nan
    med = float(np.median(win))
    sigma = 1.4826 * float(np.median(np.abs(win - med)))
    return med, sigma


def _medfilt(x: np.ndarray, k: int) -> np.ndarray:
    s = pd.Series(x)
    return s.rolling(k, center=True, min_periods=1).median().to_numpy()


def detect_spikes(steps: np.ndarray, loss: np.ndarray, cfg: LabelConfig, run_ended_early: bool) -> list[Event]:
    events: list[Event] = []
    n = len(loss)
    smooth = _medfilt(loss, 5)
    t = 0
    while t < n:
        if steps[t] < cfg.warmup_ignore or not np.isfinite(loss[t]):
            t += 1
            continue
        mu, sigma = _robust_baseline(loss, t, cfg.spike_window)
        if not np.isfinite(mu):
            t += 1
            continue
        thresh = mu + max(cfg.spike_k * sigma, cfg.spike_min_jump)
        if loss[t] <= thresh:
            t += 1
            continue
        # spike: extend while above threshold (non-finite counts as above)
        start = t
        while t < n and (not np.isfinite(loss[t]) or loss[t] > thresh):
            t += 1
        seg = loss[start:t]
        finite = np.where(np.isfinite(seg), seg, -np.inf)
        peak = start + int(np.argmax(finite))
        tol = mu + max(2 * sigma, cfg.recover_tol)
        horizon = min(n, peak + cfg.recover_steps + 1)
        back = np.nonzero(np.isfinite(smooth[peak:horizon]) & (smooth[peak:horizon] <= tol))[0]
        if len(back):
            recovered, end = True, peak + int(back[0])
        elif horizon < peak + cfg.recover_steps + 1 and not run_ended_early:
            recovered, end = None, None  # completed run ended before the recovery window closed
        else:
            recovered, end = False, None
        mag = float(loss[peak] - mu) if np.isfinite(loss[peak]) else math.inf
        z = mag / sigma if sigma > 0 else math.inf
        events.append(Event("loss_spike", int(steps[start]), int(steps[peak]), None if end is None else int(steps[end]),
                            mag, z, recovered))
        if recovered:
            t = max(t, end)  # do not re-detect the same excursion while it comes back down
    return events


def detect_divergence(steps: np.ndarray, loss: np.ndarray, cfg: LabelConfig,
                      reference: np.ndarray | None = None) -> Event | None:
    """Sustained excursion above the running minimum (or a healthy reference curve) lasting to the end of the run."""
    s = _medfilt(np.where(np.isfinite(loss), loss, np.nan), cfg.smooth)
    s = pd.Series(s).ffill().to_numpy()
    if len(s) == 0:
        return None
    above = np.zeros(len(s), dtype=bool)
    ok = steps >= cfg.warmup_ignore
    run_min = np.fmin.accumulate(np.where(ok, s, np.inf))
    above |= ok & (s - run_min > cfg.divergence_margin)
    if reference is not None:
        ref = np.interp(steps, np.arange(len(reference)), reference)
        above |= ok & (s - ref > cfg.divergence_margin)
    if not above[-1]:
        return None
    # onset = first step of the final contiguous run of `above`
    i = len(above) - 1
    while i > 0 and above[i - 1]:
        i -= 1
    if len(above) - i < cfg.divergence_patience:
        return None
    mag = float(np.nanmax(s[i:] - run_min[i]))
    return Event("divergence", int(steps[i]), int(steps[i + int(np.nanargmax(s[i:]))]), int(steps[-1]), mag)


# ----------------------------------------------------------------------------
# NaN localisation

_PHASE = {"act_in": "forward", "w_q": "forward", "resid": "forward", "attn": "forward",
          "grad_out": "backward", "grad": "backward", "update": "optimizer", "weight": "optimizer",
          "opt_m": "optimizer", "opt_v": "optimizer"}


def locate_nan(scal: pd.DataFrame, tens: pd.DataFrame | None) -> dict | None:
    nf = ~np.isfinite(scal["loss"].to_numpy()) | (scal["nonfinite_grads"].to_numpy() > 0) | (
        scal["nonfinite_params"].to_numpy() > 0)
    t_scal = int(scal.index[np.argmax(nf)]) if nf.any() else None
    t_tens = None
    first = None
    if tens is not None and len(tens):
        bad = tens[tens["nonfinite"] > 0]
        if len(bad):
            t_tens = int(bad["step"].min())
    cands = [t for t in (t_scal, t_tens) if t is not None]
    if not cands:
        return None
    t = min(cands)
    if tens is not None:
        rows = tens[(tens["step"] == t) & (tens["nonfinite"] > 0)].sort_values("idx")
        if len(rows):
            r = rows.iloc[0]
            first = {"name": str(r["name"]), "kind": str(r["kind"]), "layer": int(r["layer"]),
                     "module": str(r["module"]), "idx": int(r["idx"]), "phase": _PHASE.get(str(r["kind"]), "unknown"),
                     "n_nonfinite_tensors": int(len(rows))}
    row = scal.loc[t]
    return {"step": t, "loss_nonfinite": bool(not np.isfinite(row["loss"])),
            "nonfinite_grads": int(row["nonfinite_grads"]), "nonfinite_params": int(row["nonfinite_params"]),
            "first_tensor": first}


# ----------------------------------------------------------------------------
# Mechanism scores and early anomalies

def _ratio(pre: pd.Series, base: pd.Series) -> float:
    a, b = np.nanmax(pre.to_numpy()) if len(pre) else np.nan, np.nanmedian(base.to_numpy()) if len(base) else np.nan
    if not (np.isfinite(a) and np.isfinite(b)) or b == 0:
        return float("nan")
    return float(a / b)


def mechanism_scores(scal: pd.DataFrame, tens: pd.DataFrame | None, t_fail: int, cfg: LabelConfig) -> dict:
    W = cfg.precursor_window
    pre_s = scal.loc[(scal.index >= t_fail - W) & (scal.index <= t_fail)]
    base_s = scal.loc[(scal.index >= t_fail - 3 * W) & (scal.index < t_fail - W)]
    if len(base_s) < 10:
        base_s = scal.loc[(scal.index >= cfg.warmup_ignore) & (scal.index < t_fail - W)]
    out = {
        "grad_norm_ratio": {"score": _ratio(pre_s["grad_norm"], base_s["grad_norm"])},
        "update_ratio_ratio": {"score": _ratio(pre_s["update_ratio"], base_s["update_ratio"])},
        "param_norm_ratio": {"score": _ratio(pre_s["param_norm"], base_s["param_norm"])},
        "output_logit_ratio": {"score": _ratio(pre_s["logits_absmax"], base_s["logits_absmax"])},
        "z_max_ratio": {"score": _ratio(pre_s["z_max"], base_s["z_max"])},
    }
    if tens is None or not len(tens):
        return out
    pre = tens[(tens["step"] >= t_fail - W) & (tens["step"] <= t_fail)]
    base = tens[(tens["step"] >= t_fail - 3 * W) & (tens["step"] < t_fail - W)]
    if base["step"].nunique() < 10:
        base = tens[(tens["step"] >= cfg.warmup_ignore) & (tens["step"] < t_fail - W)]

    def per_tensor_ratio(kinds, stat, how="max"):
        p = pre[pre["kind"].isin(kinds)].groupby(["name", "kind"], observed=True)[stat]
        b = base[base["kind"].isin(kinds)].groupby(["name", "kind"], observed=True)[stat]
        pv = p.max() if how == "max" else p.min()
        r = pv / b.median()
        r = r.replace([np.inf, -np.inf], np.nan).dropna()
        if not len(r):
            return {"score": float("nan"), "where": None}
        k = r.idxmax() if how == "max" else r.idxmin()
        return {"score": float(r.loc[k]), "where": f"{k[0]}:{k[1]}"}

    def per_tensor_max(kinds, stat):
        p = pre[pre["kind"].isin(kinds)]
        if not len(p) or p[stat].isna().all():
            return {"score": float("nan"), "where": None}
        r = p.loc[p[stat].idxmax()]
        b = base[base["kind"].isin(kinds)][stat]
        return {"score": float(r[stat]), "baseline": float(b.max()) if len(b) else float("nan"),
                "where": f"{r['name']}:{r['kind']}", "step": int(r["step"])}

    out["attn_logit_growth"] = per_tensor_ratio(["attn"], "absmax")
    out["attn_entropy_collapse"] = per_tensor_ratio(["attn"], "entropy", how="min")
    out["fp8_saturation"] = per_tensor_max(["act_in", "w_q", "grad_out"], "sat_frac")
    out["fp8_underflow"] = per_tensor_max(["act_in", "w_q", "grad_out"], "underflow_frac")
    out["fp8_qerr_growth"] = per_tensor_ratio(["act_in", "w_q", "grad_out"], "qerr")
    out["activation_outliers"] = per_tensor_ratio(["act_in", "resid"], "kurt")
    out["outlier_channels"] = per_tensor_ratio(["act_in", "resid"], "chan_ratio")
    out["residual_growth"] = per_tensor_ratio(["resid"], "rms")
    out["weight_growth"] = per_tensor_ratio(["weight"], "rms")
    out["update_spike"] = per_tensor_ratio(["update"], "rms")
    out["grad_spike"] = per_tensor_ratio(["grad", "grad_out"], "rms")
    return out


ANOMALY_STATS = ("absmax", "rms", "kurt", "chan_ratio", "sat_frac", "underflow_frac", "qerr", "entropy")


def first_anomalies(tens: pd.DataFrame, t_fail: int, cfg: LabelConfig) -> list[dict]:
    """Earliest (tensor, stat) series that leave their trailing robust range in [t_fail - W, t_fail]."""
    W, w = cfg.precursor_window, cfg.spike_window
    win = tens[(tens["step"] >= t_fail - W - w) & (tens["step"] <= t_fail)]
    if not len(win):
        return []
    found = []
    for stat in ANOMALY_STATS:
        if stat not in win or win[stat].isna().all():
            continue
        piv = win.pivot_table(index="step", columns=["name", "kind"], values=stat, observed=True, dropna=False)
        piv = piv.dropna(axis=1, how="all")
        if piv.shape[1] == 0:
            continue
        x = np.log(np.abs(piv) + 1e-12) if stat in ("absmax", "rms", "kurt", "chan_ratio") else piv
        hist = x.shift(1).rolling(w, min_periods=max(5, w // 4))
        med = hist.median()
        mad = (x.shift(1) - med).abs().rolling(w, min_periods=max(5, w // 4)).median() * 1.4826
        floor = 0.01 if stat in ("sat_frac", "underflow_frac") else 1e-3
        z = (x - med) / np.maximum(mad, floor)
        z = z.loc[z.index >= t_fail - W]
        hit = (z.abs() > cfg.anomaly_k) | (~np.isfinite(piv.loc[z.index]) & piv.loc[z.index].notna())
        for col in z.columns:
            h = hit[col].to_numpy()
            if h.any():
                i = int(np.argmax(h))
                zi = float(z[col].iloc[i])
                found.append({"step": int(z.index[i]), "name": col[0], "kind": col[1], "stat": stat,
                              "z": zi if np.isfinite(zi) else None, "lead": int(t_fail - z.index[i])})
    found.sort(key=lambda d: (d["step"], -abs(d["z"] or 1e9)))
    return found[:cfg.anomaly_top]


# ----------------------------------------------------------------------------

def label_run(run_dir: str | Path, cfg: LabelConfig | None = None, reference: np.ndarray | None = None) -> RunLabels:
    cfg = cfg or LabelConfig()
    run_dir = Path(run_dir)
    conf = json.loads((run_dir / "config.json").read_text())
    status = json.loads((run_dir / "status.json").read_text()) if (run_dir / "status.json").exists() else {}
    exp = conf.get("experiment", {})
    lab = RunLabels(run_id=conf.get("run_id") or run_dir.name, outcome="incomplete",
                    num_steps=conf["schedule"]["num_steps"], status=status.get("state"),
                    stop_reason=status.get("stop_reason"), family=exp.get("family", []),
                    severity=exp.get("severity", {}), label_config=asdict(cfg))
    scal = load_scalars(run_dir)
    if scal is None or not len(scal):
        lab.outcome = "crashed" if status.get("state") == "crashed" else "incomplete"
        return lab
    tens = load_tensor_stats(run_dir)
    steps = scal.index.to_numpy()
    loss = scal["loss"].to_numpy(dtype=float)
    lab.steps_logged = len(steps)

    nan = locate_nan(scal, tens)
    lab.nan = nan
    lab.t_nan = nan["step"] if nan else None
    ended_early = status.get("state") in ("stopped",) or nan is not None
    spikes = detect_spikes(steps, loss, cfg, ended_early)
    div = detect_divergence(steps[np.isfinite(loss)], loss[np.isfinite(loss)], cfg, reference)
    lab.t_div = div.start if div else None
    lab.events = list(spikes) + ([div] if div else []) + (
        [Event("nan_inf", nan["step"])] if nan else [])
    lab.events.sort(key=lambda e: e.start)
    lab.n_spikes = len(spikes)
    lab.n_spikes_recovered = sum(1 for e in spikes if e.recovered)
    lab.first_spike = spikes[0].start if spikes else None
    unrecovered = [e for e in spikes if e.recovered is False]

    if nan is not None:
        lab.outcome = "nan_inf"
        precursors = [e.start for e in unrecovered] + ([div.start] if div else [])
        if div is not None and (not unrecovered or div.start <= min(e.start for e in unrecovered)):
            lab.failure_mode, lab.t_fail = "divergence_then_nan", div.start
        elif unrecovered:
            lab.failure_mode, lab.t_fail = "spike_then_nan", min(precursors)
        else:
            lab.failure_mode, lab.t_fail = "sudden_nan", nan["step"]
    elif div is not None:
        lab.outcome, lab.failure_mode = "diverged", "divergence"
        lab.t_fail = min([div.start] + [e.start for e in unrecovered if e.start <= div.start])
    elif unrecovered:
        lab.outcome, lab.failure_mode, lab.t_fail = "unrecovered_spike", "unrecovered_spike", unrecovered[0].start
    elif status.get("state") == "completed":
        lab.outcome = "healthy"
    elif status.get("state") == "crashed":
        lab.outcome = "crashed"
    elif status.get("state") == "paused":
        lab.outcome = "incomplete"  # truncated with runtime.max_steps, no failure so far
    elif status.get("state") == "stopped":
        # the online monitor stopped the run but no offline definition fired: treat as divergence at the stop step
        lab.outcome, lab.failure_mode, lab.t_fail = "diverged", "divergence", status.get("stop_step")
    lab.failed = lab.outcome in ("nan_inf", "diverged", "unrecovered_spike")
    if lab.failed and lab.t_fail is not None:
        lab.mechanisms = mechanism_scores(scal, tens, lab.t_fail, cfg)
        if tens is not None:
            lab.first_anomalies = first_anomalies(tens, lab.t_fail, cfg)
    return lab


def write_labels(run_dir: str | Path, cfg: LabelConfig | None = None, reference=None) -> RunLabels:
    lab = label_run(run_dir, cfg, reference)
    (Path(run_dir) / "labels.json").write_text(json.dumps(lab.to_dict(), indent=2, default=_json_default))
    return lab


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    return str(o)


def per_step_targets(scal: pd.DataFrame, lab: RunLabels) -> pd.DataFrame:
    """Per-step prediction targets for Phase 2: steps until the failure onset (inf for healthy runs or
    after the onset). P(failure within n steps) at step t is then `steps_to_fail <= n`."""
    out = pd.DataFrame(index=scal.index)
    if lab.failed and lab.t_fail is not None:
        stf = lab.t_fail - out.index.to_numpy()
        out["steps_to_fail"] = np.where(stf > 0, stf, np.where(stf == 0, 0, -1)).astype(float)
        out.loc[out["steps_to_fail"] < 0, "steps_to_fail"] = np.nan  # after onset: excluded from training targets
    else:
        out["steps_to_fail"] = np.inf
    spike = np.zeros(len(out), dtype=bool)
    for e in lab.events:
        if e.type == "loss_spike":
            end = e.end if e.end is not None else e.peak
            spike |= (out.index >= e.start) & (out.index <= end)
    out["in_spike"] = spike
    return out
