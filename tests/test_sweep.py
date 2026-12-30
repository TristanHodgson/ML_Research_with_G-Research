import json
import textwrap

import pandas as pd
import pytest

from analysis.dataset import build_dataset
from instab.sweep import expand, read_manifest, run_queue, status_table, write_sweep


@pytest.fixture
def spec(tmp_path, synth_dir):
    p = tmp_path / "spec.toml"
    p.write_text(textwrap.dedent(f"""
        name = "unit"
        seeds = [0, 1]
        [overrides]
        runs_dir = "{tmp_path / 'runs' / 'unit'}"
        "data.dataset" = "{synth_dir}"
        "model.depth" = 1
        "model.head_dim" = 64
        "model.seq_len" = 32
        "data.device_batch_size" = 4
        "data.total_batch_size" = 128
        "schedule.num_steps" = 12
        "runtime.device" = "cpu"
        "runtime.eval_every" = -1
        "checkpoint.every" = 5
        [[group]]
        id = "A"
        grid = {{ "optim.lr_scale" = [1, 2] }}
        [[group]]
        id = "B-bf16"
        family = ["B"]
        overrides = {{ "fp8.enabled" = false }}
    """))
    return p


def test_expand(spec):
    name, runs = expand(spec)
    ids = [r.run_id for r in runs]
    assert ids == ["A-1-s0", "A-1-s1", "A-2-s0", "A-2-s1", "B-bf16-s0", "B-bf16-s1"]
    a2 = runs[2]
    assert a2.optim.lr_scale == 2 and a2.seed == 0 and a2.experiment.family == ["A"]
    assert a2.experiment.severity == {"optim.lr_scale": 2} and a2.experiment.sweep == "unit"
    assert runs[4].fp8.enabled is False and runs[4].experiment.family == ["B"]


@pytest.mark.slow
def test_run_queue_and_dataset(spec, tmp_path):
    d = write_sweep(spec)
    assert len(read_manifest(d)) == 6
    run_queue(d, ["cpu"], per_gpu=3, poll_s=0.2, filter_re="^A-1")
    st = status_table(d)
    assert st.get("completed") == 2 and st.get("pending") == 4
    runs = build_dataset([d], tmp_path / "ds")
    assert set(runs["run_id"]) == {"A-1-s0", "A-1-s1"}
    assert (runs["outcome"] == "incomplete").all() or (runs["outcome"] == "healthy").all()
    assert "cfg.optim.lr_scale" in runs and "family" in runs
    assert json.loads(runs["severity"].iloc[0]) == {"optim.lr_scale": 1}
    assert pd.read_parquet(tmp_path / "ds" / "events.parquet").shape[0] == 0
