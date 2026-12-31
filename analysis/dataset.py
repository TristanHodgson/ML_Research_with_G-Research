"""
Assemble the labelled dataset from run directories.

    build_dataset([runs/pilot_lr, runs/sweep_main], out="dataset/")

writes
    runs.parquet        one row per run: labels + run metadata; config flattened into `cfg.*` columns
    events.parquet      one row per labelled event (loss spikes, divergence, NaN)
    mechanisms.parquet  one row per (failed run, mechanism score)

Per-step statistics stay in each run directory (stats/*.parquet); `run_dir` in runs.parquet points
to them, and load_stats() reads them.

Leakage guard: `cfg.*`, `family`, `severity` and `gpu` columns describe how and where a run was trained.
They are for analysis, stratification and held-out splits only, never predictor features (docs/DATASET.md).
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.labels import LabelConfig, RunLabels, label_run, write_labels
from instab.telemetry import load_scalars, load_tensor_stats


def find_runs(roots) -> list[Path]:
    out = []
    for r in roots:
        r = Path(r)
        if (r / "config.json").exists():
            out.append(r)
        else:
            out += sorted(p.parent for p in r.glob("*/config.json") if not p.parent.name.startswith("_"))
    return out


def _flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, key + "."))
        elif isinstance(v, list):
            out[key] = json.dumps(v)
        else:
            out[key] = v
    return out


def healthy_reference(labels: list[RunLabels], run_dirs: list[Path]) -> np.ndarray | None:
    """Median loss per step over healthy runs (for the 'above the healthy median' divergence criterion)."""
    curves = []
    for lab, rd in zip(labels, run_dirs):
        if lab.outcome == "healthy":
            s = load_scalars(rd)
            if s is not None:
                curves.append(s["loss"])
    if len(curves) < 3:
        return None
    return pd.concat(curves, axis=1).median(axis=1).sort_index().to_numpy()


def build_dataset(roots, out: str | Path, cfg: LabelConfig | None = None, use_reference: bool = False,
                  write_run_labels: bool = True) -> pd.DataFrame:
    run_dirs = find_runs(roots)
    label = write_labels if write_run_labels else label_run
    labels = [label(rd, cfg) for rd in run_dirs]
    if use_reference and (ref := healthy_reference(labels, run_dirs)) is not None:
        labels = [label(rd, cfg, ref) for rd in run_dirs]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows, events, mechs = [], [], []
    for lab, rd in zip(labels, run_dirs):
        conf = json.loads((rd / "config.json").read_text())
        env = json.loads((rd / "env.json").read_text()) if (rd / "env.json").is_file() else {}
        d = asdict(lab)
        nan = d.pop("nan") or {}
        first = nan.get("first_tensor") or {}
        for e in d.pop("events"):
            events.append({"run_id": lab.run_id, **e})
        for name, m in d.pop("mechanisms").items():
            mechs.append({"run_id": lab.run_id, "mechanism": name, "score": m.get("score"), "where": m.get("where")})
        anomalies = d.pop("first_anomalies")
        d.pop("label_config")
        row = {**d, "family": ",".join(lab.family), "severity": json.dumps(lab.severity, sort_keys=True),
               "nan_first_tensor": first.get("name"), "nan_first_kind": first.get("kind"),
               "nan_phase": first.get("phase"), "first_anomaly": anomalies[0]["name"] if anomalies else None,
               "first_anomaly_lead": anomalies[0]["lead"] if anomalies else None, "run_dir": str(rd),
               "sweep": conf.get("experiment", {}).get("sweep", ""),
               # runs come from several GPU types (L4, A10G): a run replays bitwise only on its own type
               "gpu": (env.get("gpu") or {}).get("name") or env.get("device")}
        row.update({f"cfg.{k}": v for k, v in _flatten(conf).items() if not k.startswith("experiment.")})
        rows.append(row)
    runs = pd.DataFrame(rows)
    runs.to_parquet(out / "runs.parquet", index=False)
    pd.DataFrame(events).to_parquet(out / "events.parquet", index=False)
    pd.DataFrame(mechs).to_parquet(out / "mechanisms.parquet", index=False)
    (out / "label_config.json").write_text(json.dumps(asdict(cfg or LabelConfig()), indent=2))
    return runs


def load_stats(run_dir: str | Path, tensors: bool = True):
    """(scalars indexed by step, tensor stats long-format or None) for one run."""
    return load_scalars(run_dir), (load_tensor_stats(run_dir) if tensors else None)
