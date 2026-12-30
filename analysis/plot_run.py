"""
Plot one run's telemetry on a laptop: fetch it from S3 (telemetry only), then draw
validation loss, amax and the other candidate precursor signals over time.

    python analysis/plot_run.py                     # the run named in analysis/settings.toml
    python analysis/plot_run.py pilot_lr/r007       # another run in the bucket
    python analysis/plot_run.py runs/first-base     # a local run directory
    python analysis/plot_run.py --list              # what runs the bucket holds
    python analysis/plot_run.py first-base --steps 1500 2200 --no-sync

Settings (bucket, profile, cache, output, zoom) live in analysis/settings.toml; command-line flags
override them. Needs the AWS CLI v2 and a valid login (`aws login --profile research-edge`) for S3
runs. To plot what only full snapshots show, see analysis/plot_updates.py.

Output in plots/<run>/:
  overview     every candidate signal stacked on one time axis, with failure events marked
  val_loss     validation loss against the smoothed training loss
  amax         absmax of every FP8 quantiser input (activations, weights, gradients) per step
  amax_heatmap the same, tensor x step, to see which layer grows first
  fp8          saturation, underflow and quantisation error (FP8 runs only)
  attention    attention logit max and entropy, residual RMS, per layer
  optimizer    grad norm, update ratio, parameter norm, learning rate
  signals.csv  the per-step signals behind the plots, one column each (a first feature table)
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from analysis import common
from analysis.common import clean, finish, mark_events, stacked, style_panel
from instab.telemetry import load_scalars, load_tensor_stats

FP8_ROLES = ("act_in", "w_q", "grad_out")
ROLE_NAMES = {"act_in": "activations (fwd input)", "w_q": "weights", "grad_out": "gradients (bwd)"}
ROLE_COLORS = {"act_in": "#1f77b4", "w_q": "#2ca02c", "grad_out": "#d62728"}


# ----------------------------------------------------------------------------
# Signals

def derive_signals(scal: pd.DataFrame, tens: pd.DataFrame | None) -> pd.DataFrame:
    """One row per step, one column per candidate signal. Column names are 'source.stat[.kind]'."""
    keep = ["loss", "smooth_loss", "val_loss", "loss_max_micro", "grad_norm", "param_norm", "update_norm",
            "update_ratio", "logits_absmax", "logits_rms", "z_max", "z_mean", "lr_mult", "lr_matrix",
            "nonfinite_grads", "nonfinite_params", "dt", "tokens"]
    sig = scal[[c for c in keep if c in scal]].copy()
    if "loss_max_micro" in sig and "loss" in sig:
        sig["loss_micro_spread"] = sig["loss_max_micro"] - sig["loss"]
    if tens is None or not len(tens):
        return sig

    def agg(kinds, stat, how, name):
        sub = tens[tens["kind"].isin(kinds)]
        if not len(sub) or sub[stat].isna().all():
            return
        s = sub.groupby("step", observed=True)[stat].agg(how)
        sig[name] = s.reindex(sig.index)

    for k in FP8_ROLES:
        agg([k], "absmax", "max", f"amax.max.{k}")
        agg([k], "absmax", "median", f"amax.median.{k}")
        agg([k], "amax_used", "max", f"amax_used.max.{k}")
        agg([k], "sat_frac", "max", f"sat_frac.max.{k}")
        agg([k], "underflow_frac", "mean", f"underflow_frac.mean.{k}")
        agg([k], "qerr", "max", f"qerr.max.{k}")
        agg([k], "kurt", "max", f"kurt.max.{k}")
    agg(["act_in"], "chan_ratio", "max", "chan_ratio.max.act_in")
    agg(["attn"], "absmax", "max", "attn.logit_max")
    agg(["attn"], "entropy", "min", "attn.entropy_min")
    agg(["resid"], "rms", "max", "resid.rms_max")
    agg(["resid"], "absmax", "max", "resid.absmax_max")
    agg(["resid"], "chan_ratio", "max", "resid.chan_ratio_max")
    agg(["weight"], "rms", "max", "weight.rms_max")
    agg(["grad"], "absmax", "max", "grad.absmax_max")
    agg(["update"], "rms", "max", "update.rms_max")
    agg(["opt_v"], "absmax", "max", "opt_v.absmax_max")
    agg(list(tens["kind"].unique()), "nonfinite", "sum", "nonfinite.total")
    return sig


# ----------------------------------------------------------------------------
# Plotting

def _val_points(sig):
    return clean(sig["val_loss"]).dropna() if "val_loss" in sig else pd.Series(dtype=float)


def plot_overview(sig, lab, title):
    panels = []  # (ylabel, [(series, label, color, style)], log)
    panels.append(("loss (nats)", [(sig.get("loss"), "train", "#bbbbbb", "-"),
                                   (sig.get("smooth_loss"), "train (EMA)", "#333333", "-"),
                                   (_val_points(sig), "val", "#d62728", "o-")], False))
    panels.append(("amax (max over tensors)",
                   [(sig.get(f"amax.max.{k}"), ROLE_NAMES[k], ROLE_COLORS[k], "-") for k in FP8_ROLES], True))
    if any(f"sat_frac.max.{k}" in sig for k in FP8_ROLES):
        panels.append(("FP8 saturated fraction (max)",
                       [(sig.get(f"sat_frac.max.{k}"), ROLE_NAMES[k], ROLE_COLORS[k], "-") for k in FP8_ROLES], False))
        panels.append(("FP8 underflow fraction (mean)",
                       [(sig.get(f"underflow_frac.mean.{k}"), ROLE_NAMES[k], ROLE_COLORS[k], "-") for k in FP8_ROLES],
                       False))
    panels.append(("attention logit max", [(sig.get("attn.logit_max"), "max attn logit", "#9467bd", "-")], False))
    panels.append(("output logits", [(sig.get("logits_absmax"), "logits absmax", "#8c564b", "-"),
                                     (sig.get("z_max"), "z max (logsumexp)", "#e377c2", "-")], False))
    panels.append(("outliers", [(sig.get("kurt.max.act_in"), "act kurtosis (max)", "#17becf", "-"),
                                (sig.get("chan_ratio.max.act_in"), "act channel ratio (max)", "#bcbd22", "-")], True))
    panels.append(("grad norm", [(sig.get("grad_norm"), "grad norm", "#ff7f0e", "-")], True))
    panels.append(("update / param", [(sig.get("update_ratio"), "update ratio", "#7f7f7f", "-")], True))
    # Drop panels with no data, and flat-zero ones (e.g. no saturation at all: fp8.png still shows it).
    panels = [p for p in panels
              if any(s is not None and clean(s).notna().any() and clean(s).abs().max() > 0 for s, *_ in p[1])]

    fig, axes = stacked(len(panels), 1.9, width=13, extra_height=0.8)
    for i, (ax, (ylabel, series, log)) in enumerate(zip(axes, panels)):
        for s, name, color, style in series:
            if s is None:
                continue
            s = clean(s)
            if style == "o-":
                ax.plot(s.index, s.values, "o-", color=color, ms=3, lw=1, label=name)
            else:
                ax.plot(s.index, s.values, style, color=color, lw=0.9, label=name)
        style_panel(ax, lab, ylabel, log, dict(fontsize=7, ncol=4, framealpha=0.7), mark_label=(i == 0))
    return finish(fig, axes, title)


def plot_val_loss(sig, lab, title):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(layout="constrained", figsize=(11, 4.5))
    if "loss" in sig:
        ax.plot(sig.index, clean(sig["loss"]), color="#cccccc", lw=0.7, label="train loss")
    if "smooth_loss" in sig:
        ax.plot(sig.index, clean(sig["smooth_loss"]), color="#666666", lw=1, label="train loss (EMA)")
    v = _val_points(sig)
    if len(v):
        ax.plot(v.index, v.values, "o-", color="#d62728", ms=4, label="validation loss (bf16 eval)")
        i = v.idxmin()
        ax.annotate(f"min {v[i]:.3f} @ {i}", (i, v[i]), textcoords="offset points", xytext=(5, -15), fontsize=8)
        ax.annotate(f"last {v.iloc[-1]:.3f}", (v.index[-1], v.iloc[-1]), textcoords="offset points",
                    xytext=(5, 5), fontsize=8)
    else:
        ax.text(0.5, 0.5, "no validation points in this range (runtime.eval_every)", transform=ax.transAxes,
                ha="center")
    mark_events(ax, lab, label=True)
    ax.set_xlabel("step")
    ax.set_ylabel("loss (nats)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title(title)
    return fig


def plot_amax(tens, sig, lab, title):
    roles = [k for k in FP8_ROLES if (tens["kind"] == k).any()]
    if not roles:
        return None
    fig, axes = stacked(len(roles), 3.2)
    for ax, k in zip(axes, roles):
        wide = tens[tens["kind"] == k].pivot_table(index="step", columns="name", values="absmax",
                                                   aggfunc="max", observed=True)
        wide = wide.replace([np.inf, -np.inf], np.nan)
        ax.plot(wide.index, wide.values, color=ROLE_COLORS[k], alpha=0.12, lw=0.6)
        ax.plot(wide.index, wide.max(axis=1), color=ROLE_COLORS[k], lw=1.4, label="max over tensors")
        ax.plot(wide.index, wide.median(axis=1), color="black", lw=1, ls="--", label="median over tensors")
        used = sig.get(f"amax_used.max.{k}")
        if used is not None and not np.allclose(clean(used).fillna(0), clean(sig[f"amax.max.{k}"]).fillna(0)):
            ax.plot(used.index, clean(used), color="grey", lw=1, ls=":", label="amax used for scale (max)")
        top = wide.max().nlargest(1)
        ax.set_title(f"{ROLE_NAMES[k]}: {wide.shape[1]} tensors (faint lines); largest: {top.index[0]}", fontsize=9)
        ax.set_ylabel("absmax")
        style_panel(ax, lab, log=True, legend=dict(fontsize=7))
    return finish(fig, axes, title)


def plot_amax_heatmap(tens, lab, title):
    from matplotlib.colors import LogNorm
    roles = [k for k in FP8_ROLES if (tens["kind"] == k).any()]
    if not roles:
        return None
    mats = []
    for k in roles:
        sub = tens[tens["kind"] == k]
        order = sub.groupby("name", observed=True)["idx"].min().sort_values().index
        wide = sub.pivot_table(index="name", columns="step", values="absmax", aggfunc="max", observed=True)
        mats.append((k, wide.reindex(order).replace([np.inf, -np.inf], np.nan)))
    heights = [max(2.0, 0.14 * len(m)) for _, m in mats]
    fig, axes = stacked(len(mats), 0, width=13, extra_height=sum(heights) + 1, sharex=False,
                      gridspec_kw={"height_ratios": heights})
    for ax, (k, m) in zip(axes, mats):
        vals = m.to_numpy(dtype=float)
        pos = vals[np.isfinite(vals) & (vals > 0)]
        norm = LogNorm(vmin=pos.min(), vmax=pos.max()) if len(pos) and pos.max() > pos.min() else None
        steps = m.columns.to_numpy()
        im = ax.imshow(vals, aspect="auto", interpolation="nearest", norm=norm, cmap="magma",
                       extent=(steps[0] - 0.5, steps[-1] + 0.5, len(m) - 0.5, -0.5))
        ax.set_yticks(range(len(m)))
        ax.set_yticklabels([n.replace("transformer.", "") for n in m.index], fontsize=5)
        ax.set_title(f"absmax, {ROLE_NAMES[k]} (rows in execution order)", fontsize=9)
        fig.colorbar(im, ax=ax, pad=0.005)
        if lab is not None:
            for t, c in ((lab.t_fail, "white"), (lab.t_nan, "red")):
                if t is not None:
                    ax.axvline(t, color=c, ls=":", lw=1)
    return finish(fig, axes, title)


def plot_fp8(sig, lab, title):
    rows = [("sat_frac.max", "saturated fraction (max over tensors)"),
            ("underflow_frac.mean", "underflow fraction (mean over tensors)"),
            ("qerr.max", "relative quantisation error (max)")]
    rows = [r for r in rows if any(f"{r[0]}.{k}" in sig for k in FP8_ROLES)]
    if not rows:
        return None
    fig, axes = stacked(len(rows), 2.8)
    for ax, (col, ylabel) in zip(axes, rows):
        for k in FP8_ROLES:
            if f"{col}.{k}" in sig:
                ax.plot(sig.index, clean(sig[f"{col}.{k}"]), color=ROLE_COLORS[k], lw=0.9, label=ROLE_NAMES[k])
        style_panel(ax, lab, ylabel, legend=dict(fontsize=7))
    return finish(fig, axes, title)


def plot_per_layer(tens, lab, title):
    import matplotlib.pyplot as plt
    rows = [("attn", "absmax", "attention logit max"), ("attn", "entropy", "attention entropy (nats)"),
            ("resid", "rms", "residual stream RMS"), ("resid", "chan_ratio", "residual channel ratio")]
    rows = [r for r in rows if ((tens["kind"] == r[0]) & tens[r[1]].notna()).any()]
    if not rows:
        return None
    fig, axes = stacked(len(rows), 2.8)
    for ax, (kind, stat, ylabel) in zip(axes, rows):
        wide = tens[tens["kind"] == kind].pivot_table(index="step", columns="layer", values=stat,
                                                      aggfunc="max", observed=True)
        cmap = plt.get_cmap("viridis", max(len(wide.columns), 2))
        for j, layer in enumerate(wide.columns):
            ax.plot(wide.index, clean(wide[layer]), color=cmap(j), lw=0.9, label=f"layer {layer}")
        style_panel(ax, lab, ylabel, legend=dict(fontsize=6, ncol=8))
    return finish(fig, axes, title)


def plot_optimizer(sig, lab, title):
    rows = [("grad_norm", "grad norm", True), ("update_ratio", "update norm / param norm", True),
            ("param_norm", "param norm", False), ("grad.absmax_max", "largest grad element", True),
            ("loss_micro_spread", "loss: max micro-step - mean", False), ("lr_mult", "LR multiplier", False)]
    rows = [r for r in rows if r[0] in sig and clean(sig[r[0]]).notna().any()]
    fig, axes = stacked(len(rows), 2.2)
    for ax, (col, ylabel, log) in zip(axes, rows):
        ax.plot(sig.index, clean(sig[col]), lw=0.9, color="#ff7f0e")
        style_panel(ax, lab, ylabel, log)
    return finish(fig, axes, title)


# ----------------------------------------------------------------------------

def main(argv=None) -> int:
    s = common.load_settings(common.parser(__doc__).parse_args(argv))
    if s["list"]:
        common.list_runs(s)
        return 0
    plt = common.pyplot(s["show"])
    run_dir, name = common.resolve_run(s)
    scal = load_scalars(run_dir)
    if scal is None or not len(scal):
        raise SystemExit(f"{run_dir} has no scalar telemetry yet.")
    tens = load_tensor_stats(run_dir)
    if tens is not None:
        tens["kind"] = tens["kind"].astype(str)
        tens["name"] = tens["name"].astype(str)

    lab = common.find_events(run_dir) if s["mark_events"] else None
    if s["steps"]:
        a, b = s["steps"]
        first, last = scal.index.min(), scal.index.max()
        scal = scal.loc[a:b]
        if tens is not None:
            tens = tens[(tens["step"] >= a) & (tens["step"] <= b)]
        if not len(scal):
            raise SystemExit(f"no steps in [{a}, {b}]; the run covers {first}-{last}")
    title = common.figure_title(name, run_dir, lab, scal.index.min(), scal.index.max())

    sig = derive_signals(scal, tens)
    out = common.out_dir(s, name)
    sig.to_csv(out / "signals.csv")

    figs = {"overview": plot_overview(sig, lab, title), "val_loss": plot_val_loss(sig, lab, title),
            "optimizer": plot_optimizer(sig, lab, title)}
    if tens is not None and len(tens):
        figs |= {"amax": plot_amax(tens, sig, lab, title), "amax_heatmap": plot_amax_heatmap(tens, lab, title),
                 "fp8": plot_fp8(sig, lab, title), "attention": plot_per_layer(tens, lab, title)}
    else:
        print("(no tensor telemetry in this run: only loss/optimizer plots)")
    written = common.save(figs, out, s)

    status = common.read_json(run_dir / "status.json")
    v = _val_points(sig)
    print(f"run       {run_dir}")
    print(f"status    {status.get('state', '?')}  stop_reason={status.get('stop_reason')}  "
          f"steps {scal.index.min()}-{scal.index.max()}")
    if lab:
        extra = f"  failure_mode={lab.failure_mode}  t_fail={lab.t_fail}  t_nan={lab.t_nan}" if lab.failed else ""
        print(f"outcome   {lab.outcome}{extra}  spikes={lab.n_spikes}")
    if len(v):
        print(f"val loss  min {v.min():.4f} @ step {v.idxmin()}, last {v.iloc[-1]:.4f} @ step {v.index[-1]}")
    print(f"signals   {sig.shape[1]} columns x {len(sig)} steps -> signals.csv")
    print(f"wrote     {out}/  ({', '.join(written)})")
    if s["show"]:
        plt.show()
    return 0


if __name__ == "__main__":
    sys.exit(main())
