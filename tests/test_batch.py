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


def test_dataset_batch_lists_every_setting():
    """configs/batches/dataset.toml is the documented reference: it must mention every setting."""
    keys = set(tomllib.loads(Path("configs/batches/dataset.toml").read_text()))
    assert keys == {f.name for f in dataclasses.fields(B.BatchSpec)}


def test_dataset_batch_plan():
    spec = B.load_batch("configs/batches/dataset.toml")
    cands = B.candidates_for(spec)
    assert len(cands) > 250 and {c.sweep for c in cands} == {"dataset", "transfer_d10"}
    # waves: every seed-0 run of the dataset sweep comes before any seed-1 run; transfer_d10 comes last
    seeds = [c.entry["seed"] for c in cands if c.sweep == "dataset"]
    assert seeds == sorted(seeds) and cands[-1].sweep == "transfer_d10"
    # every family, combined runs and healthy controls are there, and bf16 runs are tagged
    fams = {tuple(c.entry["_cfg"].experiment.family) for c in cands}
    assert {(f,) for f in "ABCDEFG"} <= fams and () in fams and any(len(f) == 2 for f in fams)
    assert all("bf16" in c.entry["_cfg"].experiment.tags for c in cands if not c.entry["_cfg"].fp8.enabled)
    # every run fits in a machine's day on the measured A10G step time, the longest with room to spare
    assert max(B.run_hours(c.entry["_cfg"], spec.seconds_per_step) for c in cands) < spec.deadline_hours / 2
    text = B.plan(spec, "configs/batches/dataset.toml")
    assert "23 h of booting" in text and "£800" in text and "WARNING" not in text


def test_by_seed_order_is_waves_shuffled_inside(tmp_path):
    spec = B.load_batch("configs/batches/pilot.toml", ["order=by_seed"])
    listed = B.candidates_for(B.load_batch("configs/batches/pilot.toml"))
    waved = B.candidates_for(spec)
    assert sorted(c.key for c in waved) == sorted(c.key for c in listed)
    assert [c.key for c in waved] != [c.key for c in listed]
    assert [c.key for c in waved] == [c.key for c in B.candidates_for(spec)]   # the shuffle is fixed
    with pytest.raises(ValueError, match="order"):
        B.load_batch("configs/batches/pilot.toml", ["order=random"])


def test_relative_step_cost_follows_the_model_flops():
    import torch
    from instab.config import RunConfig, apply_overrides, from_dict, to_dict
    from instab.model import GPT

    base = RunConfig()
    assert B.relative_step_cost(base) == 1.0
    for ov in (["model.depth=10"], ["model.mlp='swiglu'", "model.mlp_hidden_mult=2.6667"]):
        cfg = from_dict(RunConfig, apply_overrides(to_dict(base), ov))
        with torch.device("meta"):
            ratio = GPT(cfg.model, 8192).flops_per_token() / GPT(base.model, 8192).flops_per_token()
        assert B.relative_step_cost(cfg) == pytest.approx(ratio, rel=1e-3)
    d10 = from_dict(RunConfig, apply_overrides(to_dict(base), ["model.depth=10"]))
    assert 1.6 < B.relative_step_cost(d10) < 2.0
    assert B.run_hours(base, 2.94) == pytest.approx(3000 * 2.94 * B.SAFETY / 3600 + B.RUN_OVERHEAD_H)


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


def test_claim_skips_runs_that_do_not_fit(tmp_path):
    st = B.LocalStore(tmp_path)
    cands = _cands("long", "short")
    got = B.claim_next(st, cands, {"machine": "m"}, timeout_s=3600, fits=lambda c: c.run_id == "short")
    assert got[0].run_id == "short"
    assert B.claim_next(st, cands, {"machine": "m"}, timeout_s=3600, fits=lambda c: c.run_id == "short") is None
    B.unclaim(st, "sw", "short", 1)    # given back: claimable again at once
    assert B.claim_next(st, cands, {"machine": "m2"}, timeout_s=3600, fits=lambda c: True)[0].run_id == "long"
    assert B.claim_next(st, cands, {"machine": "m2"}, timeout_s=3600)[0].run_id == "short"


def _summary(st, machine, hours, itype, batch="unit"):
    t1 = time.time()
    st.put_text(f"_batches/{batch}/{machine}/summary.json", json.dumps({
        "machine": machine, "instance_type": itype, "machine_started": B._iso(t1 - hours * 3600),
        "started": B._iso(t1 - hours * 3600 + 600), "updated": B._iso(t1), "runs": []}))


def test_spend_adds_up_every_machine_at_its_price(tmp_path):
    st = B.LocalStore(tmp_path)
    spec = B.BatchSpec(name="unit", sweeps=["x"], upload_to=str(tmp_path), gbp_per_hour=2.0,
                       instance_prices={"g6.xlarge": 0.5}, budget_gbp=100)
    _summary(st, "m1", 10, "g6.xlarge")
    _summary(st, "m2", 4, "p9.huge")          # not listed: gbp_per_hour
    gbp, hours = B.batch_spend(spec, st)
    assert gbp == pytest.approx(10 * 0.5 + 4 * 2.0, rel=1e-3)
    assert hours == {"g6.xlarge": pytest.approx(10, rel=1e-3), "p9.huge": pytest.approx(4, rel=1e-3)}
    assert "£13" in B._spend_line(spec, gbp, hours) and "budget £100" in B._spend_line(spec, gbp, hours)


def test_preflight_refuses_a_machine_near_its_deadline(tmp_path, monkeypatch):
    spec = B.BatchSpec(name="unit", sweeps=["x"], upload_to=str(tmp_path), deadline_hours=23)
    monkeypatch.setenv("INSTAB_MACHINE_START", str(time.time() - 3600))
    assert any("deadline" in line for line in B.preflight(spec))
    monkeypatch.setenv("INSTAB_MACHINE_START", str(time.time() - 22 * 3600))
    with pytest.raises(B.StoreError, match="fresh machine"):
        B.preflight(spec)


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


def test_no_run_is_started_that_cannot_finish_before_the_deadline(batch_file, tmp_path, monkeypatch):
    spec = B.load_batch(batch_file, ["deadline_hours=23", "runs_per_machine=0"])
    # 6 minutes left: less than any run needs (compile, evals and upload alone are planned as 9)
    monkeypatch.setenv("INSTAB_MACHINE_START", str(time.time() - 23 * 3600 + 360))
    summary = B.BatchRunner(spec, B.open_store(spec.upload_to), gpus=["cpu"], poll_s=0.1).run()
    assert summary["state"] == "finished" and summary["reason"].startswith("deadline: none of the 3 runs")
    assert not summary["runs"] and summary["deadline"]


def test_budget_stops_claiming(batch_file, tmp_path, monkeypatch):
    spec = B.load_batch(batch_file, ["budget_gbp=5", "gbp_per_hour=1"])
    store = B.open_store(spec.upload_to)
    _summary(store, "earlier-machine", 6, "g5.xlarge")       # £6 already spent
    summary = B.BatchRunner(spec, store, gpus=["cpu"], poll_s=0.1).run()
    assert summary["reason"].startswith("budget:") and not summary["runs"]
    assert "Spent so far: about £6" in B.status(spec, store)


def test_a_run_still_training_at_the_deadline_is_given_back(batch_file, tmp_path, monkeypatch):
    spec = B.load_batch(batch_file, ["deadline_hours=1", "runs_per_machine=1"])
    runner = B.BatchRunner(spec, B.open_store(spec.upload_to), gpus=["cpu"], poll_s=0.1)

    def slower_than_estimated(sweep_dir, entry, gpu):   # the run takes longer than the time left
        runner.deadline = time.time() + 1
        return subprocess.Popen(["sleep", "60"]), False
    monkeypatch.setattr("instab.sweep.start_run", slower_than_estimated)
    summary = runner.run()
    assert "deadline_hours = 1 reached: stopped and gave back 1 unfinished runs" in summary["reason"]
    assert summary["runs"][0]["state"] == "given back"
    claims = B.read_claims(B.open_store(spec.upload_to), "unit")
    assert all(c.state(time.time(), 3600) == "todo" for c in claims.values())  # free for the next machine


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
