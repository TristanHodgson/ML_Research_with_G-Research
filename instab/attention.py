"""
Causal attention for training, with an explicit backend choice.

Adapted from nanoChat's nanochat/flash_attention.py (training path only; no KV cache).

Backends (RuntimeConfig.attn_backend):
  auto        FA3 if available (Hopper/Ada via the `kernels` hub, bf16), else SDPA
  fa3         Flash Attention 3; deterministic backward when determinism is on
  sdpa        PyTorch SDPA, PyTorch picks the kernel
  sdpa_flash  SDPA restricted to the flash kernel
  sdpa_math   SDPA restricted to the reference math kernel (slow, always deterministic)

Whether a backend's backward is bitwise deterministic on a given GPU is checked
empirically by scripts/check_determinism.py, not assumed.
"""

from __future__ import annotations

import contextlib
import functools
import os

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


@functools.cache
def _load_fa3():
    """The FA3 interface from the `kernels` hub, or None if this machine can't use it."""
    if not torch.cuda.is_available():
        return None
    try:
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        from kernels import get_kernel, has_kernel
        if torch.cuda.get_device_capability()[0] == 9:
            return get_kernel("varunneal/flash-attention-3").flash_attn_interface
        if has_kernel("kernels-community/flash-attn3"):
            return get_kernel("kernels-community/flash-attn3").flash_attn_interface
    except Exception:
        pass
    return None


def resolve_backend(name: str, dtype: torch.dtype, device: str) -> str:
    if name == "auto":
        if device == "cuda" and dtype == torch.bfloat16 and _load_fa3() is not None:
            return "fa3"
        return "sdpa"
    if name == "fa3" and _load_fa3() is None:
        raise RuntimeError("attn_backend=fa3 requested but Flash Attention 3 is not available")
    return name


_SDPA_KERNELS = {"sdpa_flash": [SDPBackend.FLASH_ATTENTION], "sdpa_math": [SDPBackend.MATH]}


def _causal_mask(T: int, window: int, device) -> torch.Tensor:
    """[T, T] bool: query i may attend to key j iff 0 <= i - j <= window."""
    idx = torch.arange(T, device=device)
    d = idx[:, None] - idx[None, :]
    return (d >= 0) & (d <= window)


def causal_attention(q, k, v, window: int, backend: str, deterministic: bool):
    """q: (B, T, H, D), k/v: (B, T, Hkv, D). window = number of previous tokens visible (>= T means full)."""
    T = q.size(1)
    if backend == "fa3":
        fa3, ws = _load_fa3(), (window if window < T else -1, 0)
        try:
            return fa3.flash_attn_func(q, k, v, causal=True, window_size=ws, deterministic=deterministic)
        except TypeError:  # older FA3 builds without the deterministic flag
            return fa3.flash_attn_func(q, k, v, causal=True, window_size=ws)
    q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    kw = dict(is_causal=True) if window >= T else dict(attn_mask=_causal_mask(T, window, q.device))
    kernels = sdpa_kernel(_SDPA_KERNELS[backend]) if backend in _SDPA_KERNELS else contextlib.nullcontext()
    with kernels:
        y = F.scaled_dot_product_attention(q, k, v, enable_gqa=q.size(1) != k.size(1), **kw)
    return y.transpose(1, 2)


@torch.no_grad()
def attention_logit_stats(q, k, window: int, rows: int) -> dict[str, torch.Tensor]:
    """Max pre-softmax attention logit and mean attention entropy on the first `rows` sequences.

    Computed explicitly (FA3/SDPA never materialise logits). Cost is O(rows * H * T^2), small for rows=1.
    """
    q = q[:rows].float().transpose(1, 2)  # (r, H, T, D)
    k = k[:rows].float().transpose(1, 2)
    if k.size(1) != q.size(1):
        k = k.repeat_interleave(q.size(1) // k.size(1), dim=1)
    logits = (q @ k.transpose(-1, -2)) * q.size(-1) ** -0.5
    mask = _causal_mask(q.size(2), window, q.device)
    masked = logits.masked_fill(~mask, float("-inf"))
    p = masked.softmax(dim=-1)
    ent = -(p * torch.log(p.clamp_min(1e-30))).sum(-1)  # (r, H, T)
    valid = logits.masked_select(mask)
    return {
        "absmax": masked.amax(),               # max logit (signed: the max over visible keys)
        "rms": valid.pow(2).mean().sqrt(),
        "mean": valid.mean(),
        "entropy": ent.mean(),
        "nonfinite": (~torch.isfinite(valid)).sum().float(),
    }
