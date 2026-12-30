import numpy as np
import torch

from instab.telemetry import (COL, STAT_COLS, StatsWriter, Telemetry, foreach_stats, load_scalars,
                              load_tensor_stats, module_of, parse_layer, truncate_from)


def test_names():
    assert parse_layer("transformer.h.3.attn.c_q.weight") == 3
    assert parse_layer("resid.7") == 7 and parse_layer("value_embeds.5") == 5 and parse_layer("lm_head.weight") == -1
    assert module_of("transformer.h.3.attn.c_q.weight") == "attn.c_q"
    assert module_of("transformer.h.3.mlp.c_fc") == "mlp.c_fc"
    assert module_of("value_embeds.5.weight") == "value_embeds"
    assert module_of("resid.2") == "resid"


def test_micro_step_reduction():
    tel = Telemetry("cpu")
    tel.begin_step(0)
    for m in range(3):
        tel.begin_micro()
        tel.record("a", "act_in", {"absmax": torch.tensor(float(m)), "rms": torch.tensor(1.0 + m),
                                   "nonfinite": torch.tensor(1.0)})
        tel.end_micro()
    tel.record("w", "weight", {"rms": torch.tensor(5.0)})
    idx, vals = tel.end_step()
    vals = vals.numpy()                      # end_step leaves the values on the device; the trainer copies them
    assert list(idx) == [0, 1]
    assert vals[0, COL["absmax"]] == 2.0      # max over micro-steps
    assert vals[0, COL["rms"]] == 2.0         # mean
    assert vals[0, COL["nonfinite"]] == 3.0   # sum
    assert np.isnan(vals[0, COL["sat_frac"]])
    assert vals[1, COL["rms"]] == 5.0


def test_foreach_stats():
    a = torch.randn(1000)
    b = torch.zeros(10)
    b[0] = float("nan")
    s = foreach_stats([a, b.bfloat16()])
    assert torch.allclose(s[0, COL["rms"]], a.pow(2).mean().sqrt())
    assert torch.allclose(s[0, COL["absmax"]], a.abs().max())
    k = a.pow(4).mean() / a.pow(2).mean() ** 2
    assert torch.allclose(s[0, COL["kurt"]], k, rtol=1e-4)
    assert s[1, COL["nonfinite"]] == 1


def test_writer_and_truncate(tmp_path):
    tel = Telemetry("cpu")
    w = StatsWriter(tmp_path, tel)
    for step in range(25):
        tel.begin_step(step)
        tel.record("x", "resid", {"rms": torch.tensor(float(step))})
        idx, vals = tel.end_step()
        w.add(step, (idx, vals.numpy()), {"loss": float(step)})
        if step % 10 == 9:
            w.flush()
    w.flush()
    s = load_scalars(tmp_path)
    t = load_tensor_stats(tmp_path)
    assert list(s.index) == list(range(25)) and len(t) == 25
    assert list(t.columns[:6]) == ["step", "idx", "name", "kind", "layer", "module"]
    assert set(STAT_COLS) <= set(t.columns)
    truncate_from(tmp_path, 15)  # straddles the 10..19 part
    assert list(load_scalars(tmp_path).index) == list(range(15))
    assert load_tensor_stats(tmp_path)["step"].max() == 14
