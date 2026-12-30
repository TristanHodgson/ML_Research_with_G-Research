"""The analysis tools: full snapshots, update coherence, and the plotting scripts end to end on a tiny run."""

import pytest
import torch

from analysis.snapshots import (ALL, Snapshot, find_snapshots, interval_edges, load_params, snapshot_step,
                                update_coherence)
from instab.replay import dense_dump_hook, replay
from instab.trainer import Trainer, new_run_dir


@pytest.fixture
def run_with_snapshots(tiny):
    """20 steps, checkpoints every 10, plus a replayed dense window (weights only) for steps 7..11."""
    cfg = tiny(steps=20, run_id="snap")
    rd = new_run_dir(cfg)
    Trainer(cfg, rd).run()
    replay(rd, 7, 12, hooks=[dense_dump_hook(rd / "dense" / "replay", grads=False, optimizer=False, start=7)],
           verify=False, keep_outputs=False)
    return rd


def test_snapshot_steps_and_interval_edges():
    assert snapshot_step("checkpoints/ckpt_001000.pt") == (1000, "checkpoint")
    assert snapshot_step("dense/dense_001833.pt") == (1834, "dense")          # the state after step 1833
    assert snapshot_step("dense/replay/dense_000041.pt") == (42, "dense")
    assert snapshot_step("stats/scalars_000000_000099.parquet") is None
    assert interval_edges([0, 1000, 2000, 3000], 10) == [0, 1000, 2000, 3000]
    assert interval_edges([0, 8, 9, 10, 11, 12, 20], 5) == [0, 8, 20]
    assert interval_edges([0, 100, 1831, 1834], 10) == [0, 100, 1834]       # the last snapshot is kept
    assert interval_edges([0, 3], 10) == [0, 3]


def test_dense_dumps_line_up_with_checkpoints(run_with_snapshots):
    rd = run_with_snapshots
    snaps = find_snapshots(rd)
    assert [(s.step, s.kind) for s in snaps] == [(0, "checkpoint"), (8, "dense"), (9, "dense"), (10, "checkpoint"),
                                                 (11, "dense"), (12, "dense"), (20, "checkpoint")]
    dense9 = load_params(Snapshot(10, rd / "dense" / "replay" / "dense_000009.pt", "dense"))   # hidden by ckpt 10
    ckpt10 = load_params(snaps[3])
    assert dense9.keys() == ckpt10.keys()
    assert all(torch.equal(dense9[k], ckpt10[k]) for k in ckpt10)            # same state, two kinds of file


def test_update_coherence(run_with_snapshots):
    df = update_coherence(run_with_snapshots, min_steps=1)
    assert sorted(set(zip(df["start"], df["end"]))) == [(0, 8), (8, 9), (9, 10), (10, 11), (11, 12), (12, 20)]
    assert df["coherence"].notna().all() and (df["coherence"] <= 1 + 1e-4).all()
    one_step = df[df["steps"] == 1]
    assert ((one_step["coherence"] - 1).abs() < 1e-4).all()                  # one update: displacement == its size
    assert (df["random_walk"] == 1 / df["steps"] ** 0.5).all()
    assert set(df.loc[df["name"] == ALL, "module"]) == {"all"}
    assert {"attn.c_q", "mlp.c_proj", "wte", "lm_head"} <= set(df["module"])


def test_plot_scripts_write_their_figures(run_with_snapshots, tmp_path):
    pytest.importorskip("matplotlib")
    from analysis import plot_run, plot_updates
    out = tmp_path / "plots"
    assert plot_run.main([str(run_with_snapshots), "--out-dir", str(out)]) == 0
    assert plot_updates.main([str(run_with_snapshots), "--out-dir", str(out)]) == 0
    written = {p.name for p in (out / "snap").iterdir()}
    assert {"overview.png", "signals.csv", "update_coherence.png", "update_coherence.csv"} <= written


def test_snapshot_download_selects_the_files_in_the_step_range(monkeypatch, tmp_path):
    """resolve_run(snapshots=True) lists the run in S3 and syncs only the snapshots inside --steps (AWS faked)."""
    from analysis import common
    objects = [("status.json", 1), ("stats/scalars_000000_000099.parquet", 1), ("checkpoints/ckpt_000000.pt", 3),
               ("checkpoints/ckpt_001000.pt", 3), ("checkpoints/ckpt_002000.pt", 3), ("dense/dense_001833.pt", 7),
               ("dense/replay/dense_001499.pt", 2)]
    calls = []

    def fake_aws(s, *args):
        calls.append(args)
        if args[:2] == ("s3", "sync"):
            (tmp_path / "cache" / "b" / "runs" / "x" / "stats").mkdir(parents=True, exist_ok=True)
        return "\n".join(f"2026-12-30 12:00:00 {n} runs/x/{k}" for k, n in objects) if args[:2] == ("s3", "ls") else ""
    monkeypatch.setattr(common, "aws", fake_aws)
    args = common.parser("").parse_args(["x", "--bucket", "b", "--cache-dir", str(tmp_path / "cache"),
                                         "--steps", "1000", "1900"])
    run_dir, name = common.resolve_run(common.load_settings(args), snapshots=True)
    sync = calls[-1]
    assert sync[:4] == ("s3", "sync", "s3://b/runs/x", str(run_dir)) and name == "x"
    includes = [sync[i + 1] for i, a in enumerate(sync) if a == "--include"]
    assert includes == ["checkpoints/ckpt_001000.pt", "dense/dense_001833.pt", "dense/replay/dense_001499.pt"]
