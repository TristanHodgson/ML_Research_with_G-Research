"""
Full snapshots of a run: saved copies of every weight, and metrics computed from them.

The telemetry (stats/*.parquet) keeps a dozen summary numbers per tensor per step. Snapshots keep the
tensors themselves, so anything about their structure, or about how they moved between two points in
training, can be computed afterwards. A run has up to three kinds:

  checkpoints/ckpt_SSSSSS.pt     every checkpoint.every steps while training; when the run ends, step 0,
                                 multiples of checkpoint.keep_every, the last one and the 500 steps before
                                 a failure are kept (docs/BUDGET.md)
  dense/dense_TTTTTT.pt          the ring buffer: the last few steps before a NaN (failed runs only)
  dense/replay/dense_TTTTTT.pt   any window you like, recreated on the GPU machine with
                                 python scripts/replay.py RUN --start A --end B --dump-dense --params-only

Every snapshot gets a `step`: the step whose start it records, i.e. the weights after `step` optimizer
updates. A checkpoint file is already named that way; a dense file is named after the update it has just
applied, so dense_T.pt is step T + 1.

update_coherence() is the worked example. To add another snapshot metric, follow it: iterate over
find_snapshots(), load_params() each one, and compare consecutive ones.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import torch

from instab.telemetry import load_scalars, load_tensor_stats, module_of, parse_layer

ALL = "<all parameters>"
_SNAPSHOT_RE = re.compile(r"^(?:checkpoints/(ckpt)|dense/(?:.+/)?(dense))_(\d{6})\.pt$")


@dataclass(frozen=True)
class Snapshot:
    step: int        # the weights at the start of this step
    path: Path
    kind: str        # "checkpoint" | "dense"


def snapshot_step(relpath: str) -> tuple[int, str] | None:
    """(step, kind) of a snapshot file, given its path relative to the run directory; None if it isn't one."""
    m = _SNAPSHOT_RE.match(relpath.replace("\\", "/"))
    if not m:
        return None
    n = int(m.group(3))
    return (n, "checkpoint") if m.group(1) else (n + 1, "dense")


def find_snapshots(run_dir: str | Path, steps: list[int] | None = None) -> list[Snapshot]:
    """Every snapshot of a run in step order (one per step; a checkpoint wins over a dense file of the same
    state). With `steps` = [start, end], only those in that range."""
    run_dir = Path(run_dir)
    found: dict[int, Snapshot] = {}
    for p in sorted(run_dir.glob("checkpoints/ckpt_*.pt")) + sorted(run_dir.glob("dense/**/dense_*.pt")):
        hit = snapshot_step(p.relative_to(run_dir).as_posix())
        if hit and (not steps or steps[0] <= hit[0] <= steps[1]):
            found.setdefault(hit[0], Snapshot(hit[0], p, hit[1]))
    return [found[k] for k in sorted(found)]


def load_params(snap: Snapshot) -> dict[str, torch.Tensor]:
    """Every parameter of a snapshot, by name (as in model.named_parameters()). The file is memory-mapped,
    so only the parameters are read from disk, not the optimizer state."""
    obj = torch.load(snap.path, map_location="cpu", mmap=True, weights_only=False)
    if snap.kind == "checkpoint":
        # The model state also holds the FP8 delayed-scaling buffers (amax_hist_*, amax_seen_*).
        return {k: v for k, v in obj["model"].items() if ".amax_" not in k}
    return {k.removeprefix("param/"): v for k, v in obj["tensors"].items() if k.startswith("param/")}


def interval_edges(steps: list[int], min_steps: int) -> list[int]:
    """The snapshot steps that bound the intervals: consecutive snapshots, merged until each interval spans
    at least `min_steps` steps (over one step coherence is 1 by definition). The latest snapshot always ends
    the last interval, so the state just before a failure is never dropped."""
    edges = steps[:1]
    for s in steps[1:]:
        if s - edges[-1] >= min_steps:
            edges.append(s)
    if len(steps) > 1 and edges[-1] != steps[-1]:
        if len(edges) > 1:
            edges[-1] = steps[-1]       # stretch the last interval
        else:
            edges.append(steps[-1])     # every snapshot is closer than min_steps to the first: one interval
    return edges


def update_coherence(run_dir: str | Path, min_steps: int = 10, steps: list[int] | None = None) -> pd.DataFrame:
    """How directly each parameter moved between consecutive snapshots a < b:

        coherence = |W(b) - W(a)| / sum over t = a .. b-1 of |dW_t|        (Frobenius norms)

    The numerator, how far the weights ended up from where they started, needs the two snapshots. The
    denominator, how far they travelled to get there, adds up the per-step update sizes the telemetry
    records (stat `rms` of kind `update`, times sqrt(numel); for all parameters together, the scalar
    `update_norm`). Neither source gives the ratio on its own.

    It lies between 0 and 1:
      * near 1: every step pushed the same way (steady drift, e.g. weights growing without bound);
      * near 1/sqrt(n) over n steps (column `random_walk`): the steps were as uncorrelated as a random walk;
      * well below that: successive updates cancel out (oscillation), the signature of a learning rate at
        the edge of stability.

    Returns one row per (interval, tensor), plus a row named ALL for every parameter together, with columns
    start, end, steps, name, layer, module, displacement, path_length, coherence, random_walk.
    """
    run_dir = Path(run_dir)
    snaps = find_snapshots(run_dir, steps)
    edges = interval_edges([s.step for s in snaps], min_steps)
    if len(edges) < 2:
        raise ValueError(f"{run_dir} has {len(snaps)} snapshot(s) in range; at least two are needed")
    at = {s.step: s for s in snaps}
    scal, tens = load_scalars(run_dir), load_tensor_stats(run_dir)
    upd = None
    if tens is not None:
        u = tens[tens["kind"].astype(str) == "update"]
        upd = u.assign(name=u["name"].astype(str)).pivot(index="step", columns="name", values="rms")

    rows = []
    prev = load_params(at[edges[0]])
    for a, b in zip(edges, edges[1:]):
        cur, n = load_params(at[b]), b - a
        window = upd.loc[a:b - 1] if upd is not None else None
        complete = window is not None and len(window) == n   # update sizes for every step (telemetry.every = 1)
        total = 0.0
        for name, w in cur.items():
            d = (w.double() - prev[name].double()).norm().item()
            total += d * d
            path = (window[name].sum(skipna=False) * math.sqrt(w.numel()) if complete and name in window
                    else math.nan)
            rows.append((a, b, name, parse_layer(name), module_of(name), d, path))
        g = scal.loc[a:b - 1, "update_norm"]
        rows.append((a, b, ALL, -1, "all", math.sqrt(total), g.sum(skipna=False) if len(g) == n else math.nan))
        prev = cur
    df = pd.DataFrame(rows, columns=["start", "end", "name", "layer", "module", "displacement", "path_length"])
    df.insert(2, "steps", df["end"] - df["start"])
    df["coherence"] = df["displacement"] / df["path_length"]
    df["random_walk"] = 1 / df["steps"] ** 0.5
    return df
