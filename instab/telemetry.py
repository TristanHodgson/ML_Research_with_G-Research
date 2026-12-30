"""
Per-step telemetry: tensor statistics collected on device, one host sync per step,
written to Parquet in chunks aligned with checkpoints.

Two tables per run (see docs/DATASET.md for the full schema):

  stats/tensors_*.parquet   long format, one row per (step, tensor)
      step, idx, name, kind, layer, module, <STAT_COLS...>
  stats/scalars_*.parquet   one row per step: loss, lr, grad norm, logit stats, ...

`idx` is the order in which a tensor is first recorded within a step, which is the
execution order (forward activations, then backward gradients, then parameters,
gradients, updates and optimizer state). The labeller uses it to find the *first*
tensor to go non-finite inside a failing step.

Statistics are a fixed vector of STAT_COLS; a tensor kind fills the columns that make
sense for it and leaves the rest NaN.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from instab.common import atomic_path
from instab.config import TelemetryConfig

STAT_COLS = (
    "rms",            # sqrt(mean(x^2))
    "absmax",         # max |x|   (kind=attn: max attention logit)
    "mean",           # mean(x)   (activations only)
    "kurt",           # mean(x^4) / mean(x^2)^2  (non-central; ~3 for a Gaussian, large = heavy tails/outliers)
    "nonfinite",      # count of NaN/Inf elements (params: 1 if the tensor's norm is non-finite)
    "chan_ratio",     # max over channels of channel-RMS / mean channel-RMS (outlier features); activations
    "scale",          # FP8 scale applied (fp8_max / amax_used, maybe rounded to a power of two); mean over rows/blocks
    "amax_used",      # amax the scale was computed from (differs from absmax under delayed scaling)
    "sat_frac",       # fraction of elements clipped by saturation (beyond the FP8 max + half an ulp)
    "underflow_frac", # fraction of non-zero elements that quantise to zero
    "qerr",           # relative quantisation error ||q(x) - x|| / ||x||
    "entropy",        # kind=attn: mean attention entropy (nats)
)
S = len(STAT_COLS)
COL = {c: i for i, c in enumerate(STAT_COLS)}
# How a stat is combined across gradient-accumulation micro-steps.
_MAX_COLS = {"absmax", "chan_ratio", "amax_used"}
_SUM_COLS = {"nonfinite"}

# Tensor kinds
KINDS = ("act_in", "w_q", "grad_out",          # FP8 quantiser inputs, by role (forward input, weight, backward grad)
         "resid", "attn",                       # residual stream after a block; attention logits
         "weight", "grad", "update", "opt_m", "opt_v")  # parameters and optimizer state

_LAYER_RE = re.compile(r"(?:^|\.)h\.(\d+)\.|^(?:resid|attn)\.(\d+)$|value_embeds\.(\d+)")


def parse_layer(name: str) -> int:
    m = _LAYER_RE.search(name)
    if not m:
        return -1
    return int(next(g for g in m.groups() if g is not None))


def module_of(name: str) -> str:
    """Short module label shared across layers, e.g. 'transformer.h.3.attn.c_q.weight' -> 'attn.c_q'."""
    n = re.sub(r"^transformer\.", "", name)
    n = re.sub(r"^h\.\d+\.", "", n)
    n = re.sub(r"\.weight$", "", n)
    n = re.sub(r"^value_embeds\.\d+$", "value_embeds", n)
    n = re.sub(r"^(resid|attn)\.\d+$", r"\1", n)
    return n


# ----------------------------------------------------------------------------
# Statistic kernels. All return a dict of 0-d fp32 tensors; missing stats are NaN.

def act_stats(x: torch.Tensor) -> dict[str, torch.Tensor]:
    """Stats of a 2D activation/gradient [rows, channels]."""
    xf = x.float()
    sq = xf * xf
    ms = sq.mean()
    chan_ms = sq.mean(dim=0)
    return {
        "rms": ms.sqrt(),
        "absmax": xf.abs().amax(),
        "mean": xf.mean(),
        "kurt": (sq * sq).mean() / (ms * ms),
        "nonfinite": (~torch.isfinite(xf)).sum().float(),
        "chan_ratio": (chan_ms.amax() / chan_ms.mean()).sqrt(),
    }


def stat_vector(stats: dict[str, torch.Tensor]) -> torch.Tensor:
    """A dict of 0-d stats as an [S] fp32 vector in STAT_COLS order, NaN where a stat is missing."""
    nan = next(iter(stats.values())).new_full((), float("nan"), dtype=torch.float32)
    return torch.stack([stats[c].float() if c in stats else nan for c in STAT_COLS])


@torch.no_grad()
def foreach_stats(tensors: list[torch.Tensor]) -> torch.Tensor:
    """Stats for a list of parameter-like tensors in a handful of multi-tensor kernels. Returns [n, S]."""
    ts = [t.float() if t.dtype != torch.float32 else t for t in tensors]
    n2 = torch.stack(torch._foreach_norm(ts, 2))
    n4 = torch.stack(torch._foreach_norm(ts, 4))
    ninf = torch.stack(torch._foreach_norm(ts, float("inf")))
    numel = torch.tensor([t.numel() for t in ts], dtype=torch.float32, device=n2.device)
    out = torch.full((len(ts), S), float("nan"), dtype=torch.float32, device=n2.device)
    out[:, COL["rms"]] = n2 / numel.sqrt()
    out[:, COL["absmax"]] = ninf
    out[:, COL["kurt"]] = numel * (n4 / n2) ** 4
    out[:, COL["nonfinite"]] = (~torch.isfinite(n2)).float()
    return out


@dataclass
class RowInfo:
    idx: int
    name: str
    kind: str
    layer: int
    module: str


class Telemetry:
    """Collects stat vectors during a step and reduces them across micro-steps on device."""

    def __init__(self, device: torch.device | str, cfg: TelemetryConfig | None = None):
        cfg = cfg or TelemetryConfig()
        self.enabled, self.every, self.attention_rows = cfg.enabled, cfg.every, cfg.attention_rows
        self.want = {"activations": cfg.activations, "params": cfg.params, "residual": cfg.residual,
                     "attention": cfg.attention}
        self.rows: list[RowInfo] = []
        self._index: dict[tuple[str, str], int] = {}
        device = torch.device(device)
        self._max_mask = torch.tensor([c in _MAX_COLS for c in STAT_COLS], device=device)
        self._sum_mask = torch.tensor([c in _SUM_COLS for c in STAT_COLS], device=device)
        self.active = False
        self._micro_blocks: list[tuple[tuple[int, ...], torch.Tensor]] = []
        self._cur: list[tuple[int, torch.Tensor]] | None = None
        self._step_recs: list[tuple[int, torch.Tensor]] = []

    # --- step structure -----------------------------------------------------
    def begin_step(self, step: int) -> None:
        self.active = self.enabled and (step % self.every == 0)
        self._micro_blocks = []
        self._step_recs = []
        self._cur = None

    def begin_micro(self) -> None:
        self._cur = []

    def end_micro(self) -> None:
        if self._cur:
            idxs = tuple(i for i, _ in self._cur)
            self._micro_blocks.append((idxs, torch.stack([v for _, v in self._cur])))
        self._cur = None

    def wants(self, what: str) -> bool:
        return self.active and self.want.get(what, True)

    # --- recording ------------------------------------------------------------
    def _row(self, name: str, kind: str) -> int:
        key = (name, kind)
        idx = self._index.get(key)
        if idx is None:
            idx = len(self.rows)
            self._index[key] = idx
            self.rows.append(RowInfo(idx, name, kind, parse_layer(name), module_of(name)))
        return idx

    def record(self, name: str, kind: str, stats: dict[str, torch.Tensor] | torch.Tensor) -> None:
        if not self.active:
            return
        v = stats if isinstance(stats, torch.Tensor) else stat_vector(stats)
        rec = (self._row(name, kind), v.detach())
        (self._cur if self._cur is not None else self._step_recs).append(rec)

    def record_many(self, names: list[str], kind: str, mat: torch.Tensor) -> None:
        if not self.active:
            return
        for i, n in enumerate(names):
            self._step_recs.append((self._row(n, kind), mat[i]))

    # --- reduction ------------------------------------------------------------
    def _reduce(self, m: torch.Tensor) -> torch.Tensor:
        """[micro-steps, ..., S] -> [..., S]: max, sum or mean per stat column."""
        return torch.where(self._max_mask, m.amax(0), torch.where(self._sum_mask, m.sum(0), m.mean(0)))

    def _reduce_micro(self) -> tuple[list[int], torch.Tensor | None]:
        if not self._micro_blocks:
            return [], None
        if len({k for k, _ in self._micro_blocks}) == 1:
            return list(self._micro_blocks[0][0]), self._reduce(torch.stack([b for _, b in self._micro_blocks]))
        # Rows differ between micro-steps (should not happen in normal training): group in Python.
        groups: dict[int, list[torch.Tensor]] = {}
        for idxs, block in self._micro_blocks:
            for j, i in enumerate(idxs):
                groups.setdefault(i, []).append(block[j])
        order = sorted(groups)
        return order, torch.stack([self._reduce(torch.stack(groups[i])) for i in order])

    def end_step(self) -> tuple[np.ndarray, torch.Tensor] | None:
        """(row indices, values [n, S] still on the device), or None if nothing was recorded.
        The trainer copies the values to the host together with the step's scalars (one sync per step)."""
        if not self.active:
            return None
        idxs, red = self._reduce_micro()
        parts = [red] if red is not None else []
        if self._step_recs:
            idxs = idxs + [i for i, _ in self._step_recs]
            parts.append(torch.stack([v for _, v in self._step_recs]))
        self._micro_blocks, self._step_recs = [], []
        if not parts:
            return None
        return np.asarray(idxs, dtype=np.int32), torch.cat(parts)


# ----------------------------------------------------------------------------
# Writer

class StatsWriter:
    """Buffers per-step rows in memory and writes Parquet parts on flush().

    Parts are named by the step range they cover, so a resumed run can drop any part
    that starts at or after the resume step (see truncate_from)."""

    def __init__(self, run_dir: str | Path, telemetry: Telemetry):
        self.dir = Path(run_dir) / "stats"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.tel = telemetry
        self._t_steps: list[np.ndarray] = []
        self._t_idx: list[np.ndarray] = []
        self._t_vals: list[np.ndarray] = []
        self._scalars: list[dict] = []
        self._first_step: int | None = None

    def add(self, step: int, tensor_stats: tuple[np.ndarray, np.ndarray] | None, scalars: dict) -> None:
        if self._first_step is None:
            self._first_step = step
        if tensor_stats is not None:
            idx, vals = tensor_stats
            self._t_steps.append(np.full(len(idx), step, dtype=np.int32))
            self._t_idx.append(idx)
            self._t_vals.append(vals)
        self._scalars.append({"step": step, **scalars})

    def flush(self) -> None:
        if self._first_step is None:
            return
        start = self._first_step
        end = self._scalars[-1]["step"]
        tag = f"{start:06d}_{end:06d}"
        if self._t_idx:
            idx = np.concatenate(self._t_idx)
            vals = np.concatenate(self._t_vals).astype(np.float32)
            rows = self.tel.rows
            cols = {
                "step": pa.array(np.concatenate(self._t_steps)),
                "idx": pa.array(idx.astype(np.int16) if len(rows) < 32767 else idx),
                "name": pa.array([rows[i].name for i in idx]).dictionary_encode(),
                "kind": pa.array([rows[i].kind for i in idx]).dictionary_encode(),
                "layer": pa.array(np.array([rows[i].layer for i in idx], dtype=np.int16)),
                "module": pa.array([rows[i].module for i in idx]).dictionary_encode(),
            }
            for j, c in enumerate(STAT_COLS):
                cols[c] = pa.array(vals[:, j])
            _write_parquet(pa.table(cols), self.dir / f"tensors_{tag}.parquet")
        keys = sorted({k for s in self._scalars for k in s}, key=lambda k: (k != "step", k))
        table = pa.table({k: pa.array([s.get(k, float("nan")) for s in self._scalars]) for k in keys})
        _write_parquet(table, self.dir / f"scalars_{tag}.parquet")
        self._t_steps, self._t_idx, self._t_vals, self._scalars = [], [], [], []
        self._first_step = None


def _write_parquet(table: pa.Table, path: Path) -> None:
    with atomic_path(path) as tmp:
        pq.write_table(table, tmp, compression="zstd")


def _part_range(p: Path) -> tuple[int, int]:
    a, b = p.stem.split("_")[-2:]
    return int(a), int(b)


def truncate_from(run_dir: str | Path, step: int) -> None:
    """Remove statistics for steps >= `step` (used when resuming from the checkpoint at `step`)."""
    d = Path(run_dir) / "stats"
    if not d.exists():
        return
    for p in sorted(d.glob("*.parquet")):
        start, end = _part_range(p)
        if start >= step:
            p.unlink()
        elif end >= step:
            t = pq.read_table(p)
            mask = pa.compute.less(t["step"], step)
            _write_parquet(t.filter(mask), p)
            p.rename(p.with_name(p.name.replace(f"_{end:06d}.parquet", f"_{step - 1:06d}.parquet")))


def _read_parts(run_dir: str | Path, prefix: str) -> pa.Table | None:
    parts = sorted((Path(run_dir) / "stats").glob(f"{prefix}_*.parquet"), key=_part_range)
    if not parts:
        return None
    tables = [pq.read_table(p) for p in parts]
    # Dictionary columns may have different dictionaries per part; unify before concatenation.
    return pa.concat_tables([t.cast(tables[0].schema) if t.schema != tables[0].schema else t for t in tables],
                            promote_options="permissive").unify_dictionaries().combine_chunks()


def load_tensor_stats(run_dir: str | Path):
    """All tensor statistics of a run as a pandas DataFrame (long format)."""
    t = _read_parts(run_dir, "tensors")
    return None if t is None else t.to_pandas()


def load_scalars(run_dir: str | Path):
    """Per-step scalars of a run as a pandas DataFrame indexed by step."""
    t = _read_parts(run_dir, "scalars")
    return None if t is None else t.to_pandas().set_index("step")
