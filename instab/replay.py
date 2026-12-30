"""
Replay a recorded run from a checkpoint.

Because a run is a deterministic function of (code, config, data), replaying from the
checkpoint at or before step `start` reproduces every tensor of every later step. Uses:

  * verify determinism: replayed losses/grad norms must equal the logged ones exactly, and the
    state at each later checkpoint must match the stored checkpoint bit for bit;
  * compute new features after the fact: pass hooks that look at the model during replay;
  * dense dumps: save full state (params, grads, optimizer) at every step of a window.

Hooks are callables hook(trainer, phase, **kw) with phase one of
  step_start(step) | micro_start(step, micro, x, y) | before_optimizer(step) | after_optimizer(step)
Gradients are available in before_optimizer and after_optimizer (zeroed right after).

Example: capture the input of every MLP at steps 950..999
    acts = {}
    def hook(tr, phase, step=None, **kw):
        if phase == "step_start":
            ...register forward hooks on tr.model..., store into acts[step]
    replay(run_dir, 950, 1000, hooks=[hook])
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from instab.checkpoint import (dense_tensors, diff_fingerprints, fingerprint, list_checkpoints, load_checkpoint,
                               nearest_checkpoint)
from instab.common import atomic_torch_save
from instab.config import config_from_json
from instab.telemetry import STAT_COLS, load_scalars, load_tensor_stats
from instab.trainer import StepOutput, Trainer

VERIFY_SCALARS = ("loss", "loss_max_micro", "grad_norm", "update_norm", "param_norm", "logits_absmax", "z_mean")


@dataclass
class ReplayResult:
    start_checkpoint: int
    steps: list[int] = field(default_factory=list)
    outputs: list[StepOutput] = field(default_factory=list)
    scalar_mismatches: list[dict] = field(default_factory=list)
    tensor_stat_mismatches: int = 0
    tensor_stat_compared: int = 0
    checkpoint_mismatches: dict[int, list[str]] = field(default_factory=dict)
    checkpoints_compared: list[int] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.scalar_mismatches and not self.tensor_stat_mismatches and not any(
            self.checkpoint_mismatches.values())

    def summary(self) -> dict:
        return {
            "ok": self.ok, "start_checkpoint": self.start_checkpoint,
            "steps": [self.steps[0], self.steps[-1]] if self.steps else [],
            "scalar_mismatches": len(self.scalar_mismatches),
            "first_scalar_mismatch": self.scalar_mismatches[0] if self.scalar_mismatches else None,
            "tensor_stats_compared": self.tensor_stat_compared,
            "tensor_stat_mismatches": self.tensor_stat_mismatches,
            "checkpoints_compared": self.checkpoints_compared,
            "checkpoint_mismatches": {k: v[:10] for k, v in self.checkpoint_mismatches.items() if v},
        }


def _same(a: float, b: float) -> bool:
    return a == b or (math.isnan(a) and math.isnan(b))


def make_trainer(run_dir: str | Path, device: str | None = None, telemetry: bool = True) -> Trainer:
    cfg = config_from_json(Path(run_dir) / "config.json")
    if device:
        cfg.runtime.device = device
    cfg.telemetry.enabled = telemetry and cfg.telemetry.enabled
    cfg.checkpoint.ring_size = 0
    return Trainer(cfg, run_dir=None, write=False)


def replay(run_dir: str | Path, start: int, end: int, hooks=(), verify: bool = True, device: str | None = None,
           telemetry: bool = True, keep_outputs: bool = True) -> ReplayResult:
    """Re-run steps [start, end) of a recorded run (from the nearest checkpoint at or before `start`)."""
    run_dir = Path(run_dir)
    tr = make_trainer(run_dir, device, telemetry)
    s0 = nearest_checkpoint(run_dir, start)
    tr.load_checkpoint(s0, run_dir)
    tr.hooks = list(hooks)
    res = ReplayResult(start_checkpoint=s0)
    logged = load_scalars(run_dir) if verify else None
    logged_t = None
    if verify and telemetry:
        lt = load_tensor_stats(run_dir)
        if lt is not None:
            logged_t = {s: g for s, g in lt.groupby("step")}
    ckpts = set(list_checkpoints(run_dir)) if verify else set()
    while tr.step < end:
        out = tr.train_step()
        res.steps.append(out.step)
        if keep_outputs:
            res.outputs.append(out)
        if verify and logged is not None and out.step in logged.index:
            row = logged.loc[out.step]
            for k in VERIFY_SCALARS:
                if k in row and not _same(float(row[k]), float(out.scalars[k])):
                    res.scalar_mismatches.append({"step": out.step, "key": k, "logged": float(row[k]),
                                                  "replayed": float(out.scalars[k])})
        if verify and logged_t is not None and out.tensor_stats is not None and out.step in logged_t:
            n, bad = _compare_tensor_stats(tr, out, logged_t[out.step])
            res.tensor_stat_compared += n
            res.tensor_stat_mismatches += bad
        if verify and tr.step in ckpts:
            res.checkpoints_compared.append(tr.step)
            stored = load_checkpoint(run_dir, tr.step)
            res.checkpoint_mismatches[tr.step] = compare_state(tr.state_dict(), stored)
    return res


def _compare_tensor_stats(tr: Trainer, out: StepOutput, logged) -> tuple[int, int]:
    """(rows compared, rows with any differing stat) between replayed and logged tensor stats of one step."""
    cols = list(STAT_COLS)
    idx, vals = out.tensor_stats
    rows = tr.tel.rows
    live = pd.DataFrame(vals, columns=cols)
    live["name"] = [rows[i].name for i in idx]
    live["kind"] = [rows[i].kind for i in idx]
    lg = logged[["name", "kind", *cols]].astype({"name": str, "kind": str})
    m = live.merge(lg, on=["name", "kind"], suffixes=("", "_log"))
    a = m[cols].to_numpy(np.float32)
    b = m[[c + "_log" for c in cols]].to_numpy(np.float32)
    same = ((a == b) | (np.isnan(a) & np.isnan(b))).all(axis=1)
    return len(m), int((~same).sum())


def compare_state(live: dict, stored: dict) -> list[str]:
    """Keys whose tensors differ bitwise between two trainer state dicts (model + optimizer)."""
    a = fingerprint({"model": live["model"], "optimizer": live["optimizer"]["state"]})
    b = fingerprint({"model": stored["model"], "optimizer": stored["optimizer"]["state"]})
    return diff_fingerprints(a, b)


@torch.no_grad()
def dense_dump_hook(out_dir: str | Path, grads: bool = True, optimizer: bool = True, start: int = 0):
    """Hook that saves params (+grads, +optimizer state) after every optimizer step from `start` on to
    out_dir/dense_XXXXXX.pt. Same layout as the ring-buffer dump written by a failing run. Pass replay's
    `start`: replay begins at the nearest checkpoint, which can be up to checkpoint.keep_every steps earlier."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def hook(tr: Trainer, phase: str, step=None, **kw):
        if phase != "after_optimizer" or step < start:
            return
        t = dense_tensors(tr.model, tr.opt if optimizer else None, tr.param_names, grads)
        atomic_torch_save({"step": step, "tensors": {k: v.cpu().clone() for k, v in t.items()}},
                          out_dir / f"dense_{step:06d}.pt")

    return hook
