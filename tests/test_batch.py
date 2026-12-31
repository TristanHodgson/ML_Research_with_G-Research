import dataclasses
import json
import os
import subprocess
import textwrap
import time
import tomllib
from pathlib import Path

import pytest

from instab import batch as B


# ----------------------------------------------------------------------------- the batch files

def test_shipped_batch_files_load_and_expand():
    files = sorted(Path("configs/batches").glob("*.toml"))
    assert files
    for p in files:
        spec = B.load_batch(p)
        assert B.candidates_for(spec), p


def test_pilot_batch_lists_every_setting():
    """configs/batches/pilot.toml is the documented reference: it must mention every setting."""
    keys = set(tomllib.loads(Path("configs/batches/pilot.toml").read_text()))
    assert keys == {f.name for f in dataclasses.fields(B.BatchSpec)}


def test_overrides_and_strict_settings():
    spec = B.load_batch("configs/batches/pilot.toml", ["runs_per_machine=3", "only=^A-"])
    assert spec.runs_per_machine == 3 and spec.only == "^A-" and spec.name == "pilot"
    assert all(Path(p).is_absolute() and Path(p).is_file() for p in spec.sweeps)
    assert {c.run_id[:2] for c in B.candidates_for(spec)} == {"A-"}
    with pytest.raises(KeyError, match="runs_per_machin"):
        B.load_batch("configs/batches/pilot.toml", ["runs_per_machin=3"])
    with pytest.raises(ValueError, match="runs_per_gpu"):
        B.load_batch("configs/batches/pilot.toml", ["runs_per_gpu=0"])
    with pytest.raises(ValueError, match="only"):
        B.load_batch("configs/batches/pilot.toml", ["only='('"])


def test_plan_offline_mentions_cost_and_command():
    spec = B.load_batch("configs/batches/pilot.toml")
    text = B.plan(spec, "configs/batches/pilot.toml")
    assert "72" in text and "£" in text and "scripts/aws_batch.sh configs/batches/pilot.toml" in text


def test_aws_batch_script_is_valid_bash():
    assert os.access("scripts/aws_batch.sh", os.X_OK)
    subprocess.run(["bash", "-n", "scripts/aws_batch.sh"], check=True)


# ----------------------------------------------------------------------------- storage

def test_local_store(tmp_path):
    st = B.LocalStore(tmp_path / "store")
    assert st.put_text("a/x.json", "1", if_absent=True)
    assert not st.put_text("a/x.json", "2", if_absent=True)  # conditional write: the first one wins
    assert st.get_text("a/x.json") == "1" and st.get_text("a/missing") is None
    assert set(st.list("a/")) == {"a/x.json"} and st.list("nothing/") == {}

    src = tmp_path / "run"
    (src / "checkpoints").mkdir(parents=True)
    (src / "status.json").write_text("{}")
    (src / "checkpoints" / "ckpt_000000.pt").write_text("w")
    (src / "x.tmp").write_text("partial")
    st.upload_dir(src, "s/r", exclude=["checkpoints/*", "*.tmp"])
    assert set(st.list("s/r/")) == {"s/r/status.json"}
    st.put_text("s/r/stale.json", "from an earlier attempt")
    st.upload_dir(src, "s/r", exclude=["*.tmp"], delete=True)
    assert set(st.list("s/r/")) == {"s/r/status.json", "s/r/checkpoints/ckpt_000000.pt"}


def _fake_aws(monkeypatch, responder):
    calls = []

    def run(cmd, capture_output=True, text=True):
        calls.append(cmd)
        rc, out, err = responder(cmd)
        return subprocess.CompletedProcess(cmd, rc, out, err)
    monkeypatch.setattr(B.subprocess, "run", run)
    return calls


def test_s3_store_talks_to_the_aws_cli(monkeypatch):
    listing = {"Contents": [{"Key": "runs/sw/_claims/r1/attempt-1.json", "LastModified": "2026-12-31T10:00:00+00:00"},
                            {"Key": "runs/sw/_claims/r2/result-crashed.json", "LastModified": "2026-12-31T10:00:00.000Z"}]}

    def responder(cmd):
        if "list-objects-v2" in cmd:
            return 0, json.dumps(listing), ""
        if "put-object" in cmd and "--if-none-match" in cmd:
            return 254, "", "An error occurred (PreconditionFailed) when calling the PutObject operation"
        if cmd[1:3] == ["s3", "cp"] and cmd[-3] == "-":
            return 1, "", "download failed: An error occurred (404) when calling the HeadObject operation: Not Found"
        return 0, "", ""
    calls = _fake_aws(monkeypatch, responder)
    st = B.S3Store("s3://bucket/runs/", "eu-west-2")
    assert st.url == "s3://bucket/runs"
    claims = B.read_claims(st, "sw")
    assert claims["r1"].attempts == 1 and claims["r1"].last_beat == pytest.approx(1798711200.0)
    assert claims["r2"].results == {"crashed"}
    assert calls[0][:2] == ["aws", "s3api"] and calls[0][-2:] == ["--region", "eu-west-2"]
    assert "runs/sw/_claims/" in calls[0]
    assert st.put_text("sw/_claims/r1/attempt-2.json", "{}", if_absent=True) is False
    assert st.get_text("missing.json") is None
    assert st.put_text("x.json", "{}") is True


def test_s3_store_reports_an_old_cli(monkeypatch):
    _fake_aws(monkeypatch, lambda cmd: (252, "", "usage: aws ...\nUnknown options: --if-none-match, *"))
    with pytest.raises(B.AwsCliMissing):
        B.S3Store("s3://bucket/runs").put_text("k", "{}", if_absent=True)


# ----------------------------------------------------------------------------- claims

def _cands(*ids, sweep="sw"):
    return [B.Candidate(sweep, Path("/nonexistent"), {"run_id": r}) for r in ids]


def test_machines_share_runs_and_take_over_dead_machines(tmp_path):
    st = B.LocalStore(tmp_path)
    cands = _cands("r1", "r2", "r3")
    one = B.claim_next(st, cands, {"machine": "m1"}, timeout_s=3600)
    two = B.claim_next(st, cands, {"machine": "m2"}, timeout_s=3600)
    assert (one[0].run_id, one[1]) == ("r1", 1) and (two[0].run_id, two[1]) == ("r2", 1)
    st.put_text(B.result_key("sw", "r3", "completed"), "{}")
    assert B.claim_next(st, cands, {"machine": "m3"}, timeout_s=3600) is None   # all taken or done

    # m1 dies: its claim is not refreshed, and after the timeout another machine takes r1 over
    old = time.time() - 7200
    os.utime(tmp_path / B.claim_key("sw", "r1", 1), (old, old))
    claims = B.read_claims(st, "sw")
    assert claims["r1"].state(time.time(), 3600) == "stale" and claims["r2"].state(time.time(), 3600) == "running"
    assert claims["r3"].state(time.time(), 3600) == "completed"
    took = B.claim_next(st, cands, {"machine": "m3"}, timeout_s=3600)
    assert (took[0].run_id, took[1]) == ("r1", 2)
    assert json.loads(st.get_text(B.claim_key("sw", "r1", 2)))["machine"] == "m3"


def test_a_lost_race_moves_on_to_the_next_run(tmp_path, monkeypatch):
    st = B.LocalStore(tmp_path)
    stale_view = B.read_claims(st, "sw")             # we list: nothing is claimed yet
    st.put_text(B.claim_key("sw", "r1", 1), "{}")    # then another machine claims r1 before our write
    monkeypatch.setattr(B, "read_claims", lambda store, sweep: stale_view)
    got = B.claim_next(st, _cands("r1", "r2"), {"machine": "me"}, timeout_s=3600)
    assert got[0].run_id == "r2"


def test_release_crashed_runs(tmp_path):
    st = B.LocalStore(tmp_path)
    cands = _cands("r1", "r2")
    for c in cands:
        B.claim_next(st, cands, {"machine": "m"}, timeout_s=3600)
    st.put_text(B.result_key("sw", "r1", "crashed"), "{}")
    st.put_text(B.result_key("sw", "r2", "completed"), "{}")
    assert B.release(st, ["sw"], [], crashed=True) == ["sw/r1"]
    got = B.claim_next(st, cands, {"machine": "m2"}, timeout_s=3600)
    assert got[0].run_id == "r1" and got[1] == 1
    assert B.release(st, ["sw"], ["sw/r2"], crashed=False) == ["sw/r2"]
    assert B.release(st, ["sw"], ["r1"], crashed=False) == []   # being trained: left alone


# ----------------------------------------------------------------------------- a whole batch, on CPU

@pytest.fixture
def batch_file(tmp_path, synth_dir):
    sweep = tmp_path / "sweep.toml"
    sweep.write_text(textwrap.dedent(f"""
        name = "unit"
        seeds = [0]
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
        grid = {{ "optim.lr_scale" = [1, 2, 4] }}
    """))
    b = tmp_path / "unit.toml"
    b.write_text(textwrap.dedent(f"""
        sweeps = ["sweep.toml"]
        runs_per_machine = 2
        upload_to = "{tmp_path / 'store'}"
        sync_every_minutes = 0
        determinism_check_steps = 0
        shutdown = false
    """))
    return b


@pytest.mark.slow
def test_two_machines_train_the_batch(batch_file, tmp_path, monkeypatch):
    spec = B.load_batch(batch_file)
    store = B.open_store(spec.upload_to)
    reasons = []
    for m in ("m1", "m2"):
        monkeypatch.setenv("INSTAB_MACHINE", m)
        summary = B.BatchRunner(spec, store, gpus=["cpu"], poll_s=0.1).run()
        assert summary["state"] == "finished"
        reasons.append(summary["reason"])
    assert reasons == ["trained runs_per_machine = 2 runs", "no runs left to claim"]
    monkeypatch.setenv("INSTAB_MACHINE", "m3")   # a spare machine stops before any setup
    summary = B.BatchRunner(spec, store, gpus=["cpu"], poll_s=0.1).run()
    assert summary["state"] == "finished" and "no runs left" in summary["reason"] and not summary["runs"]

    claims = B.read_claims(store, "unit")
    assert {r: c.state(time.time(), 3600) for r, c in claims.items()} == {
        "A-1-s0": "completed", "A-2-s0": "completed", "A-4-s0": "completed"}
    for r in claims:  # the store has the whole run directory; the machine kept only the small files
        up = tmp_path / "store" / "unit" / r
        assert json.loads((up / "status.json").read_text())["state"] == "completed"
        assert list((up / "checkpoints").glob("ckpt_*.pt")) and list((up / "stats").glob("*.parquet"))
        assert not (tmp_path / "runs" / "unit" / r / "checkpoints").exists()
    assert (tmp_path / "store" / "unit" / "manifest.jsonl").is_file()
    sm = json.loads(store.get_text("_batches/unit/m2/summary.json"))
    assert [r["run"] for r in sm["runs"]] == ["unit/A-4-s0"] and sm["runs"][0]["uploaded"]
    assert "completed" in B.status(spec, store)


@pytest.mark.slow
def test_one_command_detaches_from_outside_the_repo(tmp_path):
    """As on a fresh machine: `instab/scripts/aws_batch.sh <batch>` typed in the parent directory. The
    background stage must start (it relaunches the script by its path) and finish the batch on its own."""
    repo = Path.cwd()
    env = dict(os.environ, HOME=str(tmp_path), INSTAB_RUNS_DIR=str(tmp_path / "runs"),
               INSTAB_DATA_DIR=str(tmp_path / "data"))
    r = subprocess.run([f"{repo.name}/scripts/aws_batch.sh", "configs/batches/tiny_cpu.toml", "only='^A-1-'",
                        f"upload_to='{tmp_path / 'store'}'"], cwd=repo.parent, env=env,
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "started in the background" in r.stdout
    log = tmp_path / "instab-batch.log"
    for _ in range(240):
        if "batch ended" in log.read_text():
            break
        time.sleep(0.5)
    text = log.read_text()
    assert "batch ended (exit code 0)" in text, text
    assert json.loads((tmp_path / "store" / "tiny_cpu" / "A-1-s0" / "status.json").read_text())["state"] == "completed"
