"""
Checkpoints, retention, state fingerprints and the pre-failure ring buffer.

Convention: the checkpoint "at step s" holds the state *before* training step s runs
(s optimizer updates have been applied). ckpt_000000.pt is the initial state, so a bf16
twin of any run can start from identical weights.

A checkpoint holds everything replay needs: model state (including FP8 amax histories,
which are module buffers), optimizer state, failure-monitor state and loop state. No RNG
state is needed: batches are a function of the step number (see data.py) and nothing else
draws random numbers.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import torch

from instab.common import atomic_torch_save

CKPT_RE = re.compile(r"ckpt_(\d{6})\.pt$")


def ckpt_dir(run_dir: str | Path) -> Path:
    return Path(run_dir) / "checkpoints"


def ckpt_path(run_dir: str | Path, step: int) -> Path:
    return ckpt_dir(run_dir) / f"ckpt_{step:06d}.pt"


def list_checkpoints(run_dir: str | Path) -> list[int]:
    d = ckpt_dir(run_dir)
    if not d.exists():
        return []
    return sorted(int(m.group(1)) for p in d.iterdir() if (m := CKPT_RE.search(p.name)))


def nearest_checkpoint(run_dir: str | Path, step: int) -> int:
    """Latest checkpoint at or before `step`."""
    cands = [s for s in list_checkpoints(run_dir) if s <= step]
    if not cands:
        raise FileNotFoundError(f"no checkpoint at or before step {step} in {run_dir}")
    return cands[-1]


def save_checkpoint(run_dir: str | Path, step: int, state: dict) -> Path:
    path = ckpt_path(run_dir, step)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_torch_save(state, path)
    return path


def load_checkpoint(run_dir: str | Path, step: int, map_location="cpu") -> dict:
    return torch.load(ckpt_path(run_dir, step), map_location=map_location, weights_only=False)


def apply_retention(run_dir: str | Path, policy: str, keep_every: int, window: int, fail_step: int | None) -> list[int]:
    """Delete checkpoints not needed under the retention policy. Returns the deleted steps."""
    steps = list_checkpoints(run_dir)
    if policy == "all" or not steps:
        return []
    last = steps[-1]
    deleted = []
    for s in steps:
        keep = s == 0 or s == last or (keep_every > 0 and s % keep_every == 0)
        if fail_step is not None and fail_step - window <= s <= fail_step:
            keep = True
        if not keep:
            ckpt_path(run_dir, s).unlink()
            deleted.append(s)
    return deleted


# ----------------------------------------------------------------------------
# Fingerprints (bitwise comparison of states, used by replay verification)

def _tensor_items(obj, prefix=""):
    if isinstance(obj, torch.Tensor):
        yield prefix, obj
    elif isinstance(obj, dict):
        for k in sorted(obj, key=str):
            yield from _tensor_items(obj[k], f"{prefix}/{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            yield from _tensor_items(v, f"{prefix}/{i}")


def tensor_digest(t: torch.Tensor) -> str:
    t = t.detach().cpu().contiguous().reshape(-1)
    h = hashlib.sha256(f"{t.dtype}".encode())
    if t.numel():
        h.update(t.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()[:16]


def fingerprint(state: dict) -> dict[str, str]:
    """Per-tensor digests of a (model / optimizer) state dict."""
    return {k: tensor_digest(v) for k, v in _tensor_items(state)}


def diff_fingerprints(a: dict[str, str], b: dict[str, str]) -> list[str]:
    keys = sorted(set(a) | set(b))
    return [k for k in keys if a.get(k) != b.get(k)]


# ----------------------------------------------------------------------------
# Dense states: full tensors, written to dense_XXXXXX.pt by the ring buffer and by replay

def dense_tensors(model, optimizer=None, param_names=None, grads: bool = True) -> dict[str, torch.Tensor]:
    """{"param/<name>", "grad/<name>", "opt_m/<name>", "opt_v/<name>": tensor}, the layout of dense_*.pt files."""
    out = {}
    for n, p in model.named_parameters():
        out[f"param/{n}"] = p.detach()
        if grads and p.grad is not None:
            out[f"grad/{n}"] = p.grad.detach()
    if optimizer is not None:
        for n, kind, t in optimizer.state_tensors(param_names):
            out[f"{kind}/{n}"] = t.detach()
    return out


class RingBuffer:
    """Keeps the last `size` dense states (params, grads, optimizer state) in pinned CPU memory.

    A snapshot taken after optimizer step t holds the gradients of step t and the parameters and
    optimizer state after applying step t (i.e. the state at the start of step t + 1).
    On CUDA, copies run on a side stream and overlap the next step's compute; call wait() before
    anything modifies the snapshotted tensors in place (the trainer does so before optimizer.step()).
    """

    def __init__(self, size: int, device: torch.device, grads: bool = True, optimizer: bool = True):
        self.size, self.device, self.grads, self.optimizer = size, torch.device(device), grads, optimizer
        self.slots: list[dict] = [{"step": None, "bufs": {}} for _ in range(size)]
        self.pos = 0
        self.cuda = self.device.type == "cuda"
        self.stream = torch.cuda.Stream(self.device) if self.cuda else None
        self.event = torch.cuda.Event() if self.cuda else None

    @torch.no_grad()
    def snapshot(self, step: int, model, optimizer, param_names) -> None:
        if self.size <= 0:
            return
        tensors = dense_tensors(model, optimizer if self.optimizer else None, param_names, self.grads)
        slot = self.slots[self.pos % self.size]
        self.pos += 1
        bufs = slot["bufs"]
        if self.cuda:
            self.stream.wait_stream(torch.cuda.current_stream(self.device))
        for k, t in tensors.items():
            b = bufs.get(k)
            if b is None or b.shape != t.shape or b.dtype != t.dtype:
                b = bufs[k] = torch.empty(t.shape, dtype=t.dtype, device="cpu", pin_memory=self.cuda)
            if self.cuda:
                with torch.cuda.stream(self.stream):
                    b.copy_(t, non_blocking=True)
                t.record_stream(self.stream)
            else:
                b.copy_(t)
        slot["step"] = step
        if self.cuda:
            self.event.record(self.stream)

    def wait(self) -> None:
        if self.cuda and self.size > 0:
            torch.cuda.current_stream(self.device).wait_event(self.event)

    def dump(self, out_dir: str | Path) -> list[Path]:
        if self.cuda:
            self.stream.synchronize()
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        paths = []
        for slot in sorted((s for s in self.slots if s["step"] is not None), key=lambda s: s["step"]):
            p = out_dir / f"dense_{slot['step']:06d}.pt"
            atomic_torch_save({"step": slot["step"], "tensors": slot["bufs"]}, p)
            paths.append(p)
        return paths
