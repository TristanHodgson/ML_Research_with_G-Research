"""End-to-end on CPU: training, bitwise replay from checkpoints, resume == uninterrupted, failure handling."""

import json

import numpy as np
import pytest
import torch

from instab.checkpoint import list_checkpoints, load_checkpoint
from analysis.labels import LabelConfig, label_run
from instab.replay import compare_state, dense_dump_hook, replay
from instab.telemetry import load_scalars, load_tensor_stats
from instab.trainer import Trainer, new_run_dir

DET_COLS = ["loss", "grad_norm", "update_norm", "param_norm", "z_mean", "logits_absmax"]


def _train(cfg):
    rd = new_run_dir(cfg)
    out = Trainer(cfg, rd).run()
    return rd, out


def test_run_produces_dataset_files(tiny):
    rd, out = _train(tiny())
    assert out["state"] == "completed"
    for f in ("config.json", "env.json", "status.json", "events.jsonl", "train.log"):
        assert (rd / f).exists(), f
    s = load_scalars(rd)
    assert list(s.index) == list(range(30))
    assert s["loss"].iloc[-1] < s["loss"].iloc[0]
    assert np.isfinite(s.loc[[0, 10, 20], "val_loss"]).all()
    t = load_tensor_stats(rd)
    kinds = set(t["kind"].astype(str))
    assert {"act_in", "w_q", "grad_out", "resid", "attn", "weight", "grad", "update", "opt_m", "opt_v"} <= kinds
    assert list_checkpoints(rd) == [0, 10, 20, 30]


@pytest.mark.parametrize("extra", [
    [],
    ["fp8.scaling='delayed'", "fp8.amax_history_len=4"],
    ["fp8.granularity='block'", "fp8.pow2_scales=false", "model.mlp='swiglu'", "model.qk_norm=false",
     "optim.z_loss=1e-4", "optim.grad_clip=0.5"],
    ["fp8.enabled=false", "optim.matrix_optimizer='adamw'", "data.shocks.steps=[13]"],
])
def test_replay_is_bitwise_identical(tiny, extra):
    rd, _ = _train(tiny(*extra))
    res = replay(rd, 10, 30)
    assert res.ok, res.summary()
    assert res.checkpoints_compared == [20, 30]
    assert res.tensor_stat_compared > 0


def test_rotary_tables_are_computed_on_cpu_whatever_the_weight_device(tiny, monkeypatch):
    """Init computes the rotary tables on CPU; after a checkpoint load the weights are already on the GPU, and
    CUDA's cos/sin differ from CPU's in the last bit. Recomputing there broke replay on an L4 (DECISIONS D17)."""
    from instab.model import GPT
    tr = Trainer(tiny(), run_dir=None, write=False)
    devices, orig = [], GPT._rotary

    def spy(self, *a, device=None, **k):
        devices.append(torch.device(device))
        return orig(self, *a, device=device, **k)
    monkeypatch.setattr(GPT, "_rotary", spy)
    before = tr.model.cos.clone(), tr.model.sin.clone()
    tr.model.to("meta")  # stands in for "not CPU"
    tr.model.restore_buffers()
    assert devices == [torch.device("cpu")]
    assert tr.model.cos.device.type == "meta"
    tr.model.to_empty(device="cpu")
    tr.model.restore_buffers()
    assert torch.equal(tr.model.cos, before[0]) and torch.equal(tr.model.sin, before[1])


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_rotary_tables_survive_a_checkpoint_load_on_gpu(tiny):
    tr = Trainer(tiny("runtime.device='cuda'"), run_dir=None, write=False)
    before = tr.model.cos.clone(), tr.model.sin.clone()
    tr.load_state_dict(tr.state_dict())
    assert torch.equal(tr.model.cos, before[0]) and torch.equal(tr.model.sin, before[1])


def test_dense_dump_covers_only_the_requested_window(tiny, tmp_path):
    rd, _ = _train(tiny(steps=20))
    out = tmp_path / "dense"
    res = replay(rd, 13, 16, hooks=[dense_dump_hook(out, start=13)], keep_outputs=False)
    assert res.ok and res.start_checkpoint == 10                   # replays 10..15, dumps only 13..15
    assert sorted(p.name for p in out.iterdir()) == ["dense_000013.pt", "dense_000014.pt", "dense_000015.pt"]


def test_resume_equals_uninterrupted(tiny):
    full, _ = _train(tiny(run_id="full", steps=40))
    part_cfg = tiny("runtime.max_steps=20", run_id="part", steps=40)
    part, out = _train(part_cfg)
    assert out["state"] == "paused"
    out2 = Trainer.from_run_dir(part, **{"runtime.max_steps": 0}).run()
    assert out2["state"] == "completed"
    a, b = load_scalars(full), load_scalars(part)
    assert list(a.index) == list(b.index) == list(range(40))
    for c in DET_COLS:
        assert np.array_equal(a[c].to_numpy(), b[c].to_numpy()), c
    assert compare_state(load_checkpoint(full, 40), load_checkpoint(part, 40)) == []


@pytest.mark.parametrize("extra", [(), ("fp8.scaling='delayed'",), ("fp8.granularity='row'", "fp8.pow2_scales=false")])
def test_telemetry_does_not_change_numerics(tiny, extra):
    on, _ = _train(tiny(*extra, run_id="tel_on", steps=20))
    off, _ = _train(tiny(*extra, "telemetry.enabled=false", run_id="tel_off", steps=20))
    a, b = load_scalars(on), load_scalars(off)
    for c in DET_COLS[:4]:
        assert np.array_equal(a[c].to_numpy(), b[c].to_numpy()), c
    assert compare_state(load_checkpoint(on, 20), load_checkpoint(off, 20)) == []


def test_retention_waits_until_the_run_ends(tiny):
    cfg = tiny("runtime.max_steps=20", "checkpoint.retention='failure_window'", "checkpoint.keep_every=0",
               run_id="ret", steps=40)
    rd, out = _train(cfg)
    assert out["state"] == "paused" and list_checkpoints(rd) == [0, 10, 20]   # nothing deleted on pause
    Trainer.from_run_dir(rd, **{"runtime.max_steps": 0}).run()
    assert list_checkpoints(rd) == [0, 40]                                    # healthy: step 0 and the last


def test_resume_after_crash_drops_stats_past_checkpoint(tiny):
    cfg = tiny(run_id="crash", steps=30)
    rd = new_run_dir(cfg)
    tr = Trainer(cfg, rd)

    def boom(t, phase, step=None, **kw):
        if phase == "step_start" and step == 25:
            raise RuntimeError("simulated preemption")
    tr.hooks.append(boom)
    with pytest.raises(RuntimeError):
        tr.run()
    assert json.loads((rd / "status.json").read_text())["state"] == "crashed"
    out = Trainer.from_run_dir(rd).run()
    assert out["state"] == "completed"
    s = load_scalars(rd)
    assert list(s.index) == list(range(30))  # no duplicated steps 20..24
    ref, _ = _train(tiny(run_id="ref", steps=30))
    assert np.array_equal(load_scalars(ref)["loss"].to_numpy(), s["loss"].to_numpy())


def test_nan_is_localised_and_dumped(tiny):
    cfg = tiny(run_id="nan", steps=60)
    rd = new_run_dir(cfg)
    tr = Trainer(cfg, rd)

    def inject(t, phase, step=None, **kw):
        if phase == "step_start" and step == 33:
            with torch.no_grad():
                t.model.transformer.h[1].attn.c_v.weight[0, 0] = float("inf")
    tr.hooks.append(inject)
    out = tr.run()
    assert out["state"] == "stopped" and out["stop_reason"] == "nonfinite" and out["stop_step"] == 33
    assert sorted(p.name for p in (rd / "dense").iterdir()) == ["dense_000032.pt", "dense_000033.pt"]
    lab = label_run(rd, LabelConfig(warmup_ignore=5, spike_window=10))
    assert lab.outcome == "nan_inf" and lab.t_nan == 33 and lab.failure_mode == "sudden_nan"
    ft = lab.nan["first_tensor"]
    assert (ft["name"], ft["kind"], ft["phase"]) == ("transformer.h.1.attn.c_v", "w_q", "forward")


def test_divergence_stops_run(tiny):
    rd, out = _train(tiny("optim.lr_scale=40", "model.qk_norm=false", "model.logit_softcap=0", run_id="div"))
    assert out["state"] == "stopped" and out["stop_reason"] in ("divergence", "loss_ceiling")
    lab = label_run(rd, LabelConfig(warmup_ignore=0))
    assert lab.failed and lab.outcome in ("diverged", "nan_inf")
