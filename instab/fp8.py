"""
FP8 linear layers with configurable scaling recipes and built-in telemetry.

Derived from nanoChat's nanochat/fp8.py (tensorwise dynamic scaling only), extended with
the recipes needed for failure family B:

  scaling      current (scale from this tensor's amax) | delayed (scale from an amax history, TE-style)
  granularity  tensor | row | block (block_size elements along the contraction dim, MX-style)
  formats      E4M3 / E5M2, separately for the forward (activations, weights) and backward (gradients)
  pow2_scales  round scales down to powers of two
  margin       extra headroom: scale = fp8_max / (amax * 2**margin)

Backends
--------
emulated (default): values are really rounded to FP8 (round-to-nearest-even onto the FP8 grid,
with saturation and subnormals, bitwise equal to a torch.float8_* cast), then dequantised and multiplied with a bf16 GEMM (pow2 scales) or fp32/TF32 GEMM (other
scales), both accumulating in fp32. Dequantised FP8 values are exactly representable in
bf16/TF32, so this matches a hardware FP8 GEMM with fp32 accumulation up to summation
order. It supports every recipe and runs on any device, including CPU for tests.

scaled_mm: torch._scaled_mm on FP8 hardware (Ada/Hopper/Blackwell), tensor or row scaling.
Use it to cross-check the emulation on the target GPU (tests/test_fp8.py::test_scaled_mm_matches_emulated).

Every quantisation of a forward input, weight or backward gradient can record a stat
vector (see telemetry.STAT_COLS) computed in the same fused pass: amax, scale, the
fraction saturating at the FP8 max, the fraction underflowing to zero, the relative
quantisation error, RMS, kurtosis and channel outlier ratio.

GEMM layout used throughout: mm_nt(A, B) = A @ B.T with both operands quantised along
their last (contraction) dimension:
  forward      Y  = mm_nt(X,   W)       X [M,K], W [N,K]
  grad input   dX = mm_nt(G,   W.T)     G [M,N], W.T [K,N]
  grad weight  dW = mm_nt(G.T, X.T)     G.T [N,M], X.T [K,M]
"""

from __future__ import annotations

import fnmatch
import math
from contextlib import contextmanager
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from instab.config import FP8Config
from instab.telemetry import STAT_COLS

FP8_DTYPES = {"e4m3": torch.float8_e4m3fn, "e5m2": torch.float8_e5m2}
_MANTISSA_BITS = {torch.float8_e4m3fn: 3, torch.float8_e5m2: 2}


def saturation_threshold(fp8_dtype: torch.dtype) -> float:
    """Scaled magnitudes above this are clipped by saturation; below it they would round to <= fp8_max anyway.
    (fp8_max plus half an ulp at the top binade: 464 for E4M3, 61440 for E5M2.)"""
    fmax = torch.finfo(fp8_dtype).max
    ulp = 2.0 ** (math.floor(math.log2(fmax)) - _MANTISSA_BITS[fp8_dtype])
    return fmax + ulp / 2
EPS = 1e-12  # floor on amax, avoids division by zero for all-zero tensors (e.g. zero-initialised projections)
ROLE_KIND = {"input": "act_in", "weight": "w_q", "grad": "grad_out"}

_COMPILE = False
_compiled_cache: dict = {}


def set_compile(enabled: bool) -> None:
    """Compile the quantiser with torch.compile (fuses ~30 elementwise/reduction ops into a few kernels)."""
    global _COMPILE
    _COMPILE = enabled


def round_to_fp8_grid(x: torch.Tensor, fp8_dtype: torch.dtype) -> torch.Tensor:
    """Round fp32 values in [-fp8_max, fp8_max] to the nearest FP8 value (ties to even, with subnormals), in fp32.

    Bitwise equal to x.to(fp8_dtype).float() (tests/test_fp8.py checks this), but uses only fp32/int32 ops.
    Triton can only emit FP8 casts on sm_89+, so this keeps the compiled quantiser working on Ampere
    (A100, A10G). Every step is exact: the ulp is a power of two read from the exponent bits, and
    x * (1/ulp) and round(.) * ulp are exact in fp32.
    """
    m = _MANTISSA_BITS[fp8_dtype]
    emin = math.frexp(torch.finfo(fp8_dtype).smallest_normal)[1] - 1  # -6 for E4M3, -14 for E5M2
    e = ((x.view(torch.int32) >> 23) & 0xFF) - 127                     # unbiased exponent of x
    e = e.clamp_min(emin)                                              # subnormals share the lowest binade's ulp
    ulp = ((e - m + 127) << 23).view(torch.float32)
    inv_ulp = ((127 - (e - m)) << 23).view(torch.float32)
    return torch.round(x * inv_ulp) * ulp                              # torch.round rounds half to even


def fp8_cast_in_graph(device: torch.device) -> bool:
    """Whether compiled code may cast to FP8 dtypes on this device (Triton needs sm_89+ for E4M3)."""
    return device.type != "cuda" or torch.cuda.get_device_capability(device) >= (8, 9)


def _quantize_impl(x: torch.Tensor, fp8_dtype: torch.dtype, granularity: str, block: int, pow2: bool, margin: int,
                   hist: torch.Tensor | None, seen: torch.Tensor | None, amax_mode: str, mm_dtype: torch.dtype,
                   want_stats: bool, cast_q: bool = True):
    """Quantise a 2D tensor along its last dim. Returns (q_fp8, inv_scale, deq, stats_vec | None).

    With cast_q=False, q is returned as bf16 values on the FP8 grid (exact) and the caller casts it to
    fp8_dtype outside the compiled graph.

    inv_scale has shape [] (tensor), [R, 1] (row) or [R, C//block, 1] (block); deq has x's shape in mm_dtype.
    If `hist` is given (delayed scaling, tensor granularity), the scale comes from the amax history,
    and the current amax is pushed into the history in place.
    """
    fp8_max = torch.finfo(fp8_dtype).max
    R, C = x.shape
    xf = x.float()
    if granularity == "block":
        xb = xf.reshape(R, C // block, block)
        cur_amax = xb.abs().amax(dim=-1, keepdim=True)
    elif granularity == "row":
        xb = xf
        cur_amax = xf.abs().amax(dim=-1, keepdim=True)
    else:
        xb = xf
        cur_amax = xf.abs().amax()

    if hist is not None:
        hist_amax = hist.amax() if amax_mode == "max" else hist[0]
        amax_used = torch.where(seen > 0, hist_amax, cur_amax)  # first call bootstraps from the current amax
        hist.copy_(torch.cat([cur_amax.reshape(1), hist[:-1]]))
        seen.add_(1)
    else:
        amax_used = cur_amax

    scale = fp8_max / (amax_used * (2.0 ** margin)).clamp_min(EPS)
    if pow2:
        # Round down to a power of two by keeping only the exponent bits: exact, and independent of how
        # torch.compile fuses the kernel (no log2/exp2), so numerics never depend on the telemetry setting.
        p2 = (scale.view(torch.int32) & 0x7F800000).view(torch.float32)
        scale = torch.where(torch.isnan(scale), scale, p2)
    inv_scale = scale.reciprocal()
    xs = xb * scale
    qf = round_to_fp8_grid(xs.clamp(-fp8_max, fp8_max), fp8_dtype)
    q = qf.to(fp8_dtype) if cast_q else qf.to(torch.bfloat16)  # bf16 holds every FP8 value exactly
    deq = (qf * inv_scale).reshape(R, C)

    stats = None
    if want_stats:
        nan = torch.full((), float("nan"), device=x.device)
        sq = xf * xf
        ms = sq.mean()
        chan_ms = sq.mean(dim=0)
        nonzero = xf != 0
        err = deq - xf
        x_norm2 = sq.sum()
        s = {
            "rms": ms.sqrt(),
            "absmax": cur_amax.amax(),
            "mean": xf.mean(),
            "kurt": (sq * sq).mean() / (ms * ms),
            "nonfinite": (~torch.isfinite(xf)).sum().float(),
            "chan_ratio": (chan_ms.amax() / chan_ms.mean()).sqrt(),
            "scale": torch.exp2(torch.log2(scale).mean()),  # geometric mean over rows/blocks
            "amax_used": amax_used.amax(),
            "sat_frac": (xs.abs() >= saturation_threshold(fp8_dtype)).float().mean(),
            "underflow_frac": (nonzero & (deq == 0)).sum().float() / nonzero.sum().clamp_min(1).float(),
            "qerr": torch.where(x_norm2 > 0, ((err * err).sum() / x_norm2).sqrt(), torch.zeros_like(x_norm2)),
        }
        stats = torch.stack([s[c].float() if c in s else nan for c in STAT_COLS])
    return q, inv_scale, deq.to(mm_dtype), stats


def quantize(x, fp8_dtype, granularity="tensor", block=32, pow2=True, margin=0, hist=None, seen=None,
             amax_mode="max", mm_dtype=torch.bfloat16, want_stats=False):
    fn = _quantize_impl
    cast_q = True
    if _COMPILE and x.is_cuda:
        fn = _compiled_cache.get("q")
        if fn is None:
            fn = _compiled_cache["q"] = torch.compile(_quantize_impl, dynamic=False, fullgraph=True)
        cast_q = fp8_cast_in_graph(x.device)
    q, inv, deq, stats = fn(x.contiguous(), fp8_dtype, granularity, block, pow2, margin, hist, seen, amax_mode,
                            mm_dtype, want_stats, cast_q)
    if not cast_q:
        q = q.to(fp8_dtype)  # eager cast: exact, and works on any GPU
    return q, inv, deq, stats


@dataclass
class QTensor:
    q: torch.Tensor          # fp8 data
    inv: torch.Tensor        # inverse scale(s)
    deq: torch.Tensor        # dequantised values in the GEMM dtype


class _FP8LinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, mod: "FP8Linear"):
        qx = mod.quant(x, "input")
        qw = mod.quant(w, "weight")
        out = mod.mm_nt(qx, qw, out_dtype=x.dtype)
        ctx.mod = mod
        if mod.cfg.granularity == "tensor":
            # Tensor scales do not depend on the axis, so the forward quantisation is reused (as nanoChat does).
            ctx.save_for_backward(qx.q, qx.inv, qw.q, qw.inv)
        else:
            ctx.save_for_backward(x, w)
        ctx.w_dtype = w.dtype
        return out

    @staticmethod
    def backward(ctx, g):
        mod: FP8Linear = ctx.mod
        g = g.contiguous()
        qg = mod.quant(g, "grad")
        if mod.cfg.granularity == "tensor":
            xq, xinv, wq, winv = ctx.saved_tensors
            mm_dtype = mod.mm_dtype
            qx = QTensor(xq, xinv, (xq.to(torch.float32) * xinv).to(mm_dtype))
            qw = QTensor(wq, winv, (wq.to(torch.float32) * winv).to(mm_dtype))
            qwt = QTensor(wq.t().contiguous(), winv, qw.deq.t())
            qgt = QTensor(qg.q.t().contiguous(), qg.inv, qg.deq.t())
            qxt = QTensor(xq.t().contiguous(), xinv, qx.deq.t())
        else:
            x, w = ctx.saved_tensors
            qwt = mod.quant(w.t(), "weight", record=False)
            qgt = mod.quant(g.t(), "grad", record=False)
            qxt = mod.quant(x.t(), "input", record=False)
        grad_x = mod.mm_nt(qg, qwt, out_dtype=g.dtype)
        grad_w = mod.mm_nt(qgt, qxt, out_dtype=g.dtype)
        return grad_x, grad_w, None


class FP8Linear(nn.Linear):
    """nn.Linear whose three GEMMs run in (emulated or hardware) FP8. Shares weights with the module it replaces."""

    def __init__(self, in_features: int, out_features: int, cfg: FP8Config, name: str = "", device=None):
        super().__init__(in_features, out_features, bias=False, device="meta")
        self.cfg = cfg
        self.fp8_name = name
        self.fp8_active = True
        self.telemetry = None
        self.fmt = {"input": FP8_DTYPES[cfg.fwd_format], "weight": FP8_DTYPES[cfg.fwd_format],
                    "grad": FP8_DTYPES[cfg.bwd_format]}
        self.mm_dtype = torch.bfloat16 if cfg.pow2_scales else torch.float32
        if cfg.scaling == "delayed":
            for role in ("input", "weight", "grad"):
                self.register_buffer(f"amax_hist_{role}", torch.zeros(cfg.amax_history_len, device=device))
                self.register_buffer(f"amax_seen_{role}", torch.zeros((), device=device))

    @classmethod
    def from_linear(cls, lin: nn.Linear, cfg: FP8Config, name: str) -> "FP8Linear":
        assert lin.bias is None, "nanoChat linears have no bias"
        new = cls(lin.in_features, lin.out_features, cfg, name, device=lin.weight.device)
        new.weight = lin.weight
        return new

    def quant(self, x: torch.Tensor, role: str, record: bool = True) -> QTensor:
        cfg = self.cfg
        tel = self.telemetry
        want = record and tel is not None and tel.wants("activations")
        delayed = cfg.scaling == "delayed" and record
        hist = getattr(self, f"amax_hist_{role}") if delayed else None
        seen = getattr(self, f"amax_seen_{role}") if delayed else None
        q, inv, deq, stats = quantize(x, self.fmt[role], cfg.granularity, cfg.block_size, cfg.pow2_scales, cfg.margin,
                                      hist, seen, cfg.amax_compute, self.mm_dtype, want)
        if want:
            tel.record(self.fp8_name, ROLE_KIND[role], stats)
        return QTensor(q, inv, deq)

    def mm_nt(self, a: QTensor, b: QTensor, out_dtype: torch.dtype) -> torch.Tensor:
        """a @ b.T for operands quantised along their last dim."""
        if self.cfg.backend == "scaled_mm":
            sa = a.inv if a.inv.ndim == 0 else a.inv.reshape(-1, 1)
            sb = b.inv if b.inv.ndim == 0 else b.inv.reshape(1, -1)
            return torch._scaled_mm(a.q, b.q.t(), scale_a=sa, scale_b=sb, out_dtype=out_dtype,
                                    use_fast_accum=self.cfg.fast_accum)
        return (a.deq @ b.deq.t()).to(out_dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.fp8_active:
            return F.linear(x, self.weight.to(x.dtype))
        shape = x.shape
        out = _FP8LinearFn.apply(x.reshape(-1, shape[-1]), self.weight, self)
        return out.reshape(*shape[:-1], out.shape[-1])

    def extra_repr(self) -> str:
        c = self.cfg
        return (f"{self.in_features}, {self.out_features}, {c.backend}, {c.fwd_format}/{c.bwd_format}, "
                f"{c.scaling}, {c.granularity}")


def convert_to_fp8(model: nn.Module, cfg: FP8Config) -> list[str]:
    """Swap matching nn.Linear modules for FP8Linear in place. Returns the converted module names."""
    converted = []
    for name, mod in list(model.named_modules()):
        if not isinstance(mod, nn.Linear) or isinstance(mod, FP8Linear):
            continue
        if not any(fnmatch.fnmatchcase(name, p) for p in cfg.include):
            continue
        if any(fnmatch.fnmatchcase(name, p) for p in cfg.exclude):
            continue
        if mod.in_features % 16 or mod.out_features % 16:
            raise ValueError(f"{name}: FP8 GEMMs need dims divisible by 16, got {mod.in_features}x{mod.out_features}")
        if cfg.granularity == "block":
            for d in (mod.in_features, mod.out_features):
                if d % cfg.block_size:
                    raise ValueError(f"{name}: dim {d} not divisible by fp8.block_size={cfg.block_size}")
        parent_name, _, attr = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, attr, FP8Linear.from_linear(mod, cfg, name))
        converted.append(name)
    return converted


def fp8_modules(model: nn.Module) -> list[FP8Linear]:
    return [m for m in model.modules() if isinstance(m, FP8Linear)]


@contextmanager
def fp8_disabled(model: nn.Module):
    """Run FP8 layers as plain bf16 linears (used for evaluation, so that eval never touches amax histories)."""
    mods = fp8_modules(model)
    prev = [m.fp8_active for m in mods]
    for m in mods:
        m.fp8_active = False
    try:
        yield
    finally:
        for m, p in zip(mods, prev):
            m.fp8_active = p
