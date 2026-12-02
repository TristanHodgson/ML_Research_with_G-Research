"""
Deterministic, step-indexed training data.

The corpus is tokenised once (scripts/prepare_data.py) into a flat stream of uint16 tokens,
documents separated by BOS. A training row is a window of seq_len + 1 tokens starting at
row_id * seq_len. Rows are visited in a seeded random permutation, reshuffled each epoch.

The batch for (step, micro_step) is a pure function of (data seed, step, micro_step), so:
  * the data position needs no state beyond the step number (checkpoints stay simple);
  * replay from any checkpoint sees exactly the same batches;
  * a bf16 "twin" of an FP8 run sees exactly the same data.

This differs from nanoChat, which tokenises on the fly with BOS-aligned best-fit packing and
resumes only approximately. On-the-fly tokenisation would also bottleneck runs this small.

Data shocks (failure family G) replace some rows of a batch at configured steps; they are
also a pure function of (seed, step, micro_step).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from instab.config import ShockConfig

META = "meta.json"


class TokenFile:
    def __init__(self, data_dir: str | Path, split: str):
        self.dir = Path(data_dir)
        meta_path = self.dir / META
        if not meta_path.exists():
            from instab.common import list_datasets
            have = list_datasets()
            raise FileNotFoundError(
                f"no prepared dataset at {self.dir}. Make one with `python scripts/prepare_data.py "
                f"--dataset {self.dir.name}` or point data.dataset at another one"
                + (f" (prepared: {', '.join(have)})" if have else "") + ".")
        self.meta = json.loads(meta_path.read_text())
        dtype = np.dtype(self.meta.get("dtype", "uint16"))
        self.tokens = np.memmap(self.dir / f"{split}.bin", dtype=dtype, mode="r")
        self.vocab_size = int(self.meta["vocab_size"])

    def num_rows(self, seq_len: int) -> int:
        return (len(self.tokens) - 1) // seq_len

    def rows(self, row_ids: np.ndarray, seq_len: int) -> np.ndarray:
        """[len(row_ids), seq_len + 1] int64 array."""
        starts = row_ids.astype(np.int64) * seq_len
        idx = starts[:, None] + np.arange(seq_len + 1, dtype=np.int64)[None, :]
        return self.tokens[idx].astype(np.int64)


class BatchSource:
    """batch(step, micro) -> (x, y), both [B, T] int64 on device."""

    def __init__(self, data: TokenFile, seq_len: int, batch_size: int, grad_accum: int, seed: int,
                 device: torch.device | str, shocks: ShockConfig | None = None, subset_tokens: int = 0):
        self.data, self.T, self.B, self.grad_accum, self.seed = data, seq_len, batch_size, grad_accum, seed
        self.device = torch.device(device)
        self.N = data.num_rows(seq_len)
        if subset_tokens > 0:  # only the first subset_tokens tokens of the file; the order is still a permutation
            self.N = min(self.N, max(1, (subset_tokens - 1) // seq_len))
        if self.N < batch_size:
            raise ValueError(f"dataset has {self.N} rows of {seq_len} tokens; need at least {batch_size}")
        self.shocks = shocks or ShockConfig()
        self._shock_steps = {s + i for s in self.shocks.steps for i in range(max(1, self.shocks.length))}
        self._perm_cache: dict[int, np.ndarray] = {}
        self._pin = self.device.type == "cuda"

    def _perm(self, epoch: int) -> np.ndarray:
        p = self._perm_cache.get(epoch)
        if p is None:
            if len(self._perm_cache) > 2:
                self._perm_cache.clear()
            rng = np.random.Generator(np.random.PCG64([self.seed, epoch]))
            p = self._perm_cache[epoch] = rng.permutation(self.N)
        return p

    def row_ids(self, step: int, micro: int) -> np.ndarray:
        g0 = (step * self.grad_accum + micro) * self.B
        g = np.arange(g0, g0 + self.B, dtype=np.int64)
        epochs, within = g // self.N, g % self.N
        out = np.empty(self.B, dtype=np.int64)
        for e in np.unique(epochs):
            m = epochs == e
            out[m] = self._perm(int(e))[within[m]]
        return out

    def is_shock(self, step: int) -> bool:
        return step in self._shock_steps

    def _apply_shock(self, rows: np.ndarray, step: int, micro: int) -> np.ndarray:
        sh = self.shocks
        n = int(round(sh.fraction * len(rows)))
        if n == 0:
            return rows
        rng = np.random.Generator(np.random.PCG64([self.seed, step, micro, 0x5EED]))
        V, L = self.data.vocab_size, rows.shape[1]
        rows = rows.copy()
        which = rng.choice(len(rows), size=n, replace=False)
        for r in which:
            if sh.kind == "random":
                rows[r] = rng.integers(0, V, size=L)
            elif sh.kind == "repeat_token":
                rows[r] = rng.integers(0, V)
            else:  # repeat_seq
                pat = rng.integers(0, V, size=16)
                rows[r] = np.resize(pat, L)
        return rows

    def batch(self, step: int, micro: int) -> tuple[torch.Tensor, torch.Tensor]:
        rows = self.data.rows(self.row_ids(step, micro), self.T)
        if self.is_shock(step):
            rows = self._apply_shock(rows, step, micro)
        t = torch.from_numpy(rows)
        if self._pin:
            t = t.pin_memory()
        t = t.to(self.device, non_blocking=self._pin)
        return t[:, :-1], t[:, 1:]


def val_batches(data: TokenFile, seq_len: int, batch_size: int, num_tokens: int, device):
    """Fixed validation batches: the first rows of the val split, in order."""
    n_batches = max(1, num_tokens // (batch_size * seq_len))
    n_batches = min(n_batches, data.num_rows(seq_len) // batch_size)
    for b in range(n_batches):
        rows = data.rows(np.arange(b * batch_size, (b + 1) * batch_size), seq_len)
        t = torch.from_numpy(rows).to(device)
        yield t[:, :-1], t[:, 1:]


# ----------------------------------------------------------------------------
# Synthetic data (tests and smoke runs; no download needed)

def write_token_dir(out_dir: str | Path, train: np.ndarray, val: np.ndarray, vocab_size: int, bos_id: int,
                    extra_meta: dict | None = None) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    dtype = np.uint16 if vocab_size <= 65536 else np.uint32
    train.astype(dtype).tofile(out / "train.bin")
    val.astype(dtype).tofile(out / "val.bin")
    meta = {"vocab_size": int(vocab_size), "bos_id": int(bos_id), "dtype": np.dtype(dtype).name,
            "train_tokens": int(len(train)), "val_tokens": int(len(val))}
    meta.update(extra_meta or {})
    (out / META).write_text(json.dumps(meta, indent=2))
    return out


def make_synthetic(out_dir: str | Path, vocab_size: int = 512, train_tokens: int = 200_000,
                   val_tokens: int = 20_000, seed: int = 0) -> Path:
    """A learnable synthetic corpus: a sparse random Markov chain over the vocabulary."""
    rng = np.random.default_rng(seed)
    k = 4  # each token has 4 likely successors
    succ = rng.integers(1, vocab_size, size=(vocab_size, k))

    def gen(n):
        out = np.empty(n, dtype=np.int64)
        tok = 0
        choices = rng.integers(0, k, size=n)
        noise = rng.random(n) < 0.05
        rand = rng.integers(1, vocab_size, size=n)
        for i in range(n):
            out[i] = tok
            tok = rand[i] if noise[i] else succ[tok, choices[i]]
            if i % 256 == 255:
                tok = 0  # "documents" separated by BOS = 0
        return out

    return write_token_dir(out_dir, gen(train_tokens), gen(val_tokens), vocab_size, bos_id=0,
                           extra_meta={"source": "synthetic-markov", "seed": seed})
