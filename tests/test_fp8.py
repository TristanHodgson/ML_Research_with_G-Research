import pytest
import torch

from instab.config import FP8Config
from instab.fp8 import FP8_DTYPES, FP8Linear, _quantize_impl, quantize, round_to_fp8_grid
from instab.telemetry import COL

E4M3 = FP8_DTYPES["e4m3"]
E5M2 = FP8_DTYPES["e5m2"]


def _x(shape=(64, 128), seed=0, scale=1.0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(shape, generator=g) * scale


@pytest.mark.parametrize("fmt", ["e4m3", "e5m2"])
def test_round_to_fp8_grid_matches_torch_cast(fmt):
    """The arithmetic rounding used inside the compiled quantiser (Ampere has no FP8 casts in Triton)
    must be bitwise equal to torch's cast: every FP8 value, every midpoint (ties), their fp32 neighbours,
    and random values across all binades, including subnormals, zeros and fp32 denormals."""
    dt = FP8_DTYPES[fmt]
    fmax = torch.finfo(dt).max
    grid = torch.arange(256, dtype=torch.uint8).view(dt).float()
    grid = grid[torch.isfinite(grid)].unique()                     # includes -0 and 0
    mids = (grid[1:] + grid[:-1]) / 2
    near = torch.cat([mids.nextafter(torch.tensor(float("inf"))), mids.nextafter(torch.tensor(float("-inf")))])
    g = torch.Generator().manual_seed(0)
    rand = torch.randn(200_000, generator=g) * torch.exp2(torch.randint(-30, 12, (200_000,), generator=g).float())
    x = torch.cat([grid, mids, near, rand, torch.tensor([0.0, -0.0, 1e-40, -1e-40, fmax, -fmax])]).clamp(-fmax, fmax)
    got = round_to_fp8_grid(x, dt)
    ref = x.to(dt).float()
    assert torch.equal(got.view(torch.int32), ref.view(torch.int32))  # bitwise, so -0 keeps its sign


@pytest.mark.parametrize("gran", ["tensor", "block"])
def test_quantize_without_in_graph_cast_is_identical(gran):
    """The Ampere path (q returned on the FP8 grid in bf16, cast outside the graph) gives the same result."""
    x = _x(scale=3.0)
    a = _quantize_impl(x, E4M3, gran, 32, True, 0, None, None, "max", torch.bfloat16, True, True)
    b = _quantize_impl(x, E4M3, gran, 32, True, 0, None, None, "max", torch.bfloat16, True, False)
    assert torch.equal(a[0].view(torch.uint8), b[0].to(E4M3).view(torch.uint8))
    for u, v in zip(a[1:], b[1:]):
        assert torch.equal(u, v) or torch.allclose(u, v, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize("gran", ["tensor", "row", "block"])
@pytest.mark.parametrize("pow2", [True, False])
def test_dequant_values_are_fp8_grid_times_scale(gran, pow2):
    x = _x()
    q, inv, deq, stats = quantize(x, E4M3, gran, 32, pow2, 0, None, None, "max", torch.float32, True)
    assert q.dtype == E4M3
    # deq is exactly q * inv_scale, and close to x
    if gran == "block":
        ref = (q.float().reshape(64, 4, 32) * inv).reshape(64, 128)
    else:
        ref = q.float() * inv
    assert torch.equal(deq, ref)
    rel = (deq - x).norm() / x.norm()
    assert rel < 0.05
    assert stats[COL["sat_frac"]] == 0  # current scaling never saturates
    assert abs(stats[COL["qerr"]].item() - rel.item()) < 1e-6
    if pow2:
        s = torch.log2(1 / inv)
        assert torch.equal(s, torch.round(s))


def test_amax_maps_to_fp8_max_without_pow2():
    x = _x()
    q, inv, deq, _ = quantize(x, E4M3, "tensor", 32, False, 0, None, None, "max", torch.float32, False)
    assert q.float().abs().max().item() == 448.0


def test_negative_margin_saturates():
    x = _x()
    _, _, _, st = quantize(x, E4M3, "tensor", 32, True, -3, None, None, "max", torch.float32, True)
    assert st[COL["sat_frac"]] > 0


def test_underflow_counted():
    x = _x()
    x[0, :10] = 1e-9  # far below the smallest subnormal after scaling
    _, _, deq, st = quantize(x, E4M3, "tensor", 32, True, 0, None, None, "max", torch.float32, True)
    assert (deq[0, :10] == 0).all()
    assert st[COL["underflow_frac"]].item() == pytest.approx(10 / x.numel(), rel=0.5)


def test_bf16_dequant_exact_with_pow2_scales():
    x = _x(scale=37.0)
    _, _, d32, _ = quantize(x, E5M2, "row", 32, True, 0, None, None, "max", torch.float32, False)
    _, _, d16, _ = quantize(x, E5M2, "row", 32, True, 0, None, None, "max", torch.bfloat16, False)
    assert torch.equal(d16.float(), d32)


def test_delayed_scaling_history():
    hist = torch.zeros(4)
    seen = torch.zeros(())
    x1 = _x(scale=1.0)
    x2 = _x(seed=1, scale=10.0)  # range jumps 10x: stale scale saturates
    _, _, _, s1 = quantize(x1, E4M3, "tensor", 32, True, 0, hist, seen, "max", torch.float32, True)
    assert seen.item() == 1 and hist[0] == x1.abs().max()
    assert s1[COL["amax_used"]] == x1.abs().max()  # bootstrap from the current amax
    _, _, _, s2 = quantize(x2, E4M3, "tensor", 32, True, 0, hist, seen, "max", torch.float32, True)
    assert s2[COL["amax_used"]] == x1.abs().max()  # scale from history, not from x2
    assert s2[COL["sat_frac"]] > 0
    assert hist[0] == x2.abs().max() and hist[1] == x1.abs().max()


def test_nonfinite_input_propagates_and_is_counted():
    x = _x()
    x[3, 4] = float("inf")
    _, _, deq, st = quantize(x, E4M3, "tensor", 32, True, 0, None, None, "max", torch.float32, True)
    assert st[COL["nonfinite"]] == 1
    assert not torch.isfinite(deq).all()


def _ref_linear(x, w, cfg):
    """float64 reference: quantise like FP8Linear, multiply exactly."""
    fmt = FP8_DTYPES[cfg.fwd_format]
    _, _, xq, _ = quantize(x, fmt, cfg.granularity, cfg.block_size, cfg.pow2_scales, 0, None, None, "max",
                           torch.float32, False)
    _, _, wq, _ = quantize(w, fmt, cfg.granularity, cfg.block_size, cfg.pow2_scales, 0, None, None, "max",
                           torch.float32, False)
    return xq.double() @ wq.double().t()


@pytest.mark.parametrize("gran,pow2", [("tensor", True), ("tensor", False), ("row", True), ("block", True)])
def test_fp8_linear_forward_matches_reference(gran, pow2):
    cfg = FP8Config(granularity=gran, pow2_scales=pow2)
    lin = torch.nn.Linear(128, 64, bias=False)
    m = FP8Linear.from_linear(lin, cfg, "test")
    x = _x((32, 128)).bfloat16()
    y = m(x)
    ref = _ref_linear(x.float(), lin.weight.detach(), cfg)
    # only the final rounding to bf16 (and fp32 accumulation order) separates them
    assert ((y.double() - ref).abs() <= ref.abs() * 2 ** -7 + 1e-3).all()


def test_fp8_linear_gradients_close_to_bf16():
    torch.manual_seed(0)
    lin = torch.nn.Linear(128, 64, bias=False)
    m = FP8Linear.from_linear(lin, FP8Config(), "test")
    x = _x((32, 128)).bfloat16().requires_grad_()
    m(x).float().square().sum().backward()
    gx, gw = x.grad.clone(), lin.weight.grad.clone()
    x.grad = None
    lin.weight.grad = None
    torch.nn.functional.linear(x, lin.weight.bfloat16()).float().square().sum().backward()
    for a, b in ((gx, x.grad), (gw, lin.weight.grad)):
        assert ((a.float() - b.float()).norm() / b.float().norm()) < 0.1


def test_fp8_disabled_is_plain_linear():
    lin = torch.nn.Linear(128, 64, bias=False)
    m = FP8Linear.from_linear(lin, FP8Config(), "test")
    m.fp8_active = False
    x = _x((8, 128)).bfloat16()
    assert torch.equal(m(x), torch.nn.functional.linear(x, lin.weight.bfloat16()))


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9),
                    reason="needs an FP8-capable GPU (Ada/Hopper/Blackwell)")
@pytest.mark.parametrize("pow2", [True, False])
def test_scaled_mm_matches_emulated(pow2):
    """On the target GPU: hardware FP8 GEMM vs emulation, forward and backward."""
    torch.manual_seed(0)
    outs = {}
    for backend in ("emulated", "scaled_mm"):
        lin = torch.nn.Linear(512, 256, bias=False, device="cuda")
        torch.manual_seed(1)
        torch.nn.init.normal_(lin.weight)
        m = FP8Linear.from_linear(lin, FP8Config(backend=backend, pow2_scales=pow2), "t")
        x = torch.randn(1024, 512, device="cuda", generator=torch.Generator("cuda").manual_seed(2)).bfloat16()
        x.requires_grad_()
        y = m(x)
        y.float().sum().backward()
        outs[backend] = (y.detach().float(), x.grad.float(), lin.weight.grad.float())
    for a, b in zip(outs["emulated"], outs["scaled_mm"]):
        rel = ((a - b).norm() / b.norm()).item()
        assert rel < 1e-2, rel
