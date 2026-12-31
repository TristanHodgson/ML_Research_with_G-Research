"""
Batches: what one rented machine does, from a blank box to results in S3.

A batch file (configs/batches/*.toml) names sweep specs (which runs exist) and how many of them one
machine trains (`runs_per_machine`). `scripts/aws_batch.sh` sets the machine up and then calls
`BatchRunner.run`, which:

1. fetches the prepared datasets the runs need from `data_from` (and prepares and uploads one that is missing),
2. checks bitwise determinism on this GPU type, once per GPU type and code commit (`determinism_check_steps`),
3. claims runs one at a time and trains them, `runs_per_gpu` at once on each GPU, uploading each run
   directory to `upload_to` as soon as the run ends (its telemetry also every `sync_every_minutes` during it),
4. keeps a summary of the machine in the store, which `scripts/batch.py status` shows from anywhere.

Machines may be cut off after a fixed time (24 h on our AWS account). With `deadline_hours`, a machine only
claims a run it expects to finish and upload before that many hours after boot: the estimate is the run's
steps x the base config's measured seconds per step on this GPU (determinism check, then the runs it has
trained) x relative_step_cost(cfg) x SAFETY. A run still training at the deadline is stopped and given back.
With `budget_gbp`, machines stop claiming once the batch's machines (from their summaries) have cost that much.

Any number of machines can run the same batch at once. They share the work through claim files in
the store, created with a conditional write (S3 `If-None-Match: *`), so no run is trained twice:

    <upload_to>/<sweep>/<run_id>/...                           the run directory, exactly as on the machine
    <upload_to>/<sweep>/_claims/<run_id>/attempt-<k>.json      a machine's claim, rewritten every few minutes
    <upload_to>/<sweep>/_claims/<run_id>/result-<state>.json   the run ended and is uploaded
    <upload_to>/_batches/<batch>/<machine>/                    batch.log and summary.json of each machine
    <upload_to>/_determinism/<gpu>/<commit>.json               determinism reports

A claim its machine has not refreshed for `claim_timeout_minutes` is taken over (that machine died),
and the run starts again from step 0. Runs are deterministic, so the result is the same.
Folders starting with "_" are not runs: analysis/dataset.py skips them.

Only the standard library and instab.config (also standard library only) are imported at the top,
because scripts/aws_batch.sh runs the preflight with the system Python before the venv and torch
exist. Imports that need torch are made inside the functions that use them.
"""

from __future__ import annotations

import dataclasses
import fnmatch
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import tomllib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from instab.config import apply_overrides, from_dict

REPO_ROOT = Path(__file__).resolve().parent.parent  # == instab.common.REPO_ROOT, which imports torch

HEARTBEAT_MINUTES = 5          # how often a machine refreshes its claims and summary
ENDED = {"completed", "stopped", "paused"}   # a run in one of these states is not retried on the same machine


# ----------------------------------------------------------------------------
# The batch file

@dataclass
class BatchSpec:
    """Every setting of a batch file. configs/batches/dataset.toml explains each one."""
    name: str = ""                     # "" = the file name without .toml
    sweeps: list[str] = field(default_factory=list)
    only: str = ""
    runs_per_machine: int = 5
    runs_per_gpu: int = 1
    max_hours: float = 0.0
    upload_to: str = ""
    data_from: str = ""
    region: str = ""
    upload_snapshots: bool = True
    sync_every_minutes: float = 15.0
    determinism_check_steps: int = 120
    shutdown: bool = True
    claim_timeout_minutes: float = 60.0
    seconds_per_step: float = 2.94
    gbp_per_hour: float = 0.8
    order: str = "listed"              # listed | by_seed (all seed-0 runs of a sweep first, then seed 1, ...)
    deadline_hours: float = 0.0        # every run finished and uploaded by then (hours after boot); 0 = none
    budget_gbp: float = 0.0            # stop claiming once the batch's machines have cost this much; 0 = none
    instance_prices: dict[str, float] = field(default_factory=dict)   # £/h by EC2 instance type

    def price(self, instance_type: str) -> float:
        """£ per hour of a machine of this type (gbp_per_hour if the type is not listed)."""
        return self.instance_prices.get(instance_type, self.gbp_per_hour)


ORDERS = ("listed", "by_seed")
SAFETY = 1.2           # run-time estimates are multiplied by this before checking them against the deadline
RUN_OVERHEAD_H = 0.15  # per run on top of its steps: compile, evaluations, upload


def load_batch(path: str | Path, overrides: list[str] | None = None) -> BatchSpec:
    """Read and check a batch file. Overrides look like `runs_per_machine=3`. Sweep paths are resolved
    relative to the batch file. Raises ValueError (bad values) or KeyError (unknown settings)."""
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"no batch file at {path}")
    d = apply_overrides(tomllib.loads(path.read_text()), overrides or [])
    spec = from_dict(BatchSpec, d)
    spec.name = spec.name or path.stem
    spec.sweeps = [str((path.parent / p).resolve()) for p in spec.sweeps]
    validate_batch(spec)
    return spec


def validate_batch(s: BatchSpec) -> None:
    errors = []
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", s.name):
        errors.append(f"name = {s.name!r}: use letters, digits, '_', '.', '-'")
    if not s.sweeps:
        errors.append("sweeps: list at least one sweep spec, e.g. [\"../sweeps/pilot_lr.toml\"]")
    names = []
    for p in s.sweeps:
        if not Path(p).is_file():
            errors.append(f"sweeps: no file {p}")
            continue
        try:
            names.append(tomllib.loads(Path(p).read_text())["name"])
        except (tomllib.TOMLDecodeError, KeyError) as e:
            errors.append(f"sweeps: {p} is not a sweep spec ({type(e).__name__}: {e})")
    if len(set(names)) != len(names):
        errors.append(f"sweeps: two specs have the same name ({names})")
    try:
        re.compile(s.only)
    except re.error as e:
        errors.append(f"only = {s.only!r}: not a regular expression ({e})")
    if s.runs_per_machine < 0:
        errors.append("runs_per_machine: must be >= 0 (0 = no limit)")
    if s.runs_per_gpu < 1:
        errors.append("runs_per_gpu: must be >= 1")
    if s.max_hours < 0:
        errors.append("max_hours: must be >= 0 (0 = no limit)")
    if not s.upload_to:
        errors.append("upload_to: say where results go, e.g. \"s3://<bucket>/runs\"")
    for key in ("upload_to", "data_from"):
        v = getattr(s, key)
        if v.startswith("s3://") and not v[5:].split("/")[0]:
            errors.append(f"{key} = {v!r}: no bucket name")
    if s.sync_every_minutes < 0:
        errors.append("sync_every_minutes: must be >= 0 (0 = only when a run ends)")
    if s.determinism_check_steps != 0 and s.determinism_check_steps < 30:
        errors.append("determinism_check_steps: 0 (skip) or at least 30")
    if s.claim_timeout_minutes < 3 * HEARTBEAT_MINUTES:
        errors.append(f"claim_timeout_minutes: at least {3 * HEARTBEAT_MINUTES} (machines refresh claims every "
                      f"{HEARTBEAT_MINUTES} min)")
    if s.seconds_per_step <= 0 or s.gbp_per_hour < 0:
        errors.append("seconds_per_step must be > 0 and gbp_per_hour >= 0")
    if s.order not in ORDERS:
        errors.append(f"order = {s.order!r}: one of {' | '.join(ORDERS)}")
    if s.deadline_hours < 0 or 0 < s.deadline_hours < 1:
        errors.append("deadline_hours: 0 (no deadline) or at least 1")
    if s.budget_gbp < 0:
        errors.append("budget_gbp: must be >= 0 (0 = no limit)")
    if any(v < 0 for v in s.instance_prices.values()):
        errors.append("instance_prices: prices must be >= 0")
    if errors:
        raise ValueError("invalid batch settings:\n  " + "\n  ".join(errors))


def sweep_name(spec_path: str | Path) -> str:
    return tomllib.loads(Path(spec_path).read_text())["name"]


# ----------------------------------------------------------------------------
# Storage: an S3 prefix (through the AWS CLI) or a local folder (rehearsals and tests)

class StoreError(RuntimeError):
    pass


class AwsCliMissing(StoreError):
    """The AWS CLI is not installed, or too old for conditional writes. aws_batch.sh installs one then."""


def open_store(url: str, region: str = ""):
    if url.startswith("s3://"):
        return S3Store(url, region)
    p = Path(url).expanduser()
    return LocalStore(p if p.is_absolute() else REPO_ROOT / p)


def _matches(rel: str, patterns) -> bool:
    return any(fnmatch.fnmatch(rel, p) for p in patterns)


class LocalStore:
    """A folder that behaves like the S3 prefix: for rehearsing a batch on a laptop, and for tests."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.url = str(self.root)

    def _p(self, key: str) -> Path:
        return self.root / key

    def list(self, prefix: str) -> dict[str, float]:
        """{key: last-modified time} of every file whose key starts with `prefix`."""
        base = self._p(prefix.rsplit("/", 1)[0]) if "/" in prefix else self.root
        if not base.is_dir():
            return {}
        out = {}
        for f in base.rglob("*"):
            if f.is_file():
                k = f.relative_to(self.root).as_posix()
                if k.startswith(prefix):
                    out[k] = f.stat().st_mtime
        return out

    def put_text(self, key: str, text: str, if_absent: bool = False) -> bool:
        """Write `text` at `key`. With if_absent, only if nothing is there yet: returns False otherwise."""
        p = self._p(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        if if_absent:
            try:
                with open(p, "x") as f:
                    f.write(text)
            except FileExistsError:
                return False
            return True
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(text)
        os.replace(tmp, p)
        return True

    def put_file(self, key: str, local: Path) -> bool:
        p = self._p(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(local, p)
        return True

    def get_text(self, key: str) -> str | None:
        p = self._p(key)
        return p.read_text() if p.is_file() else None

    def delete(self, key: str) -> None:
        self._p(key).unlink(missing_ok=True)

    def upload_dir(self, local: Path, key: str, exclude=(), delete: bool = False) -> bool:
        _mirror(Path(local), self._p(key), exclude, delete)
        return True

    def download_dir(self, key: str, local: Path) -> bool:
        _mirror(self._p(key), Path(local), (), False)
        return True


def _mirror(src: Path, dst: Path, exclude, delete: bool) -> None:
    """What `aws s3 sync src dst [--delete] --exclude ...` does, between two folders."""
    keep = set()
    for f in sorted(src.rglob("*")):
        rel = f.relative_to(src).as_posix()
        if not f.is_file() or _matches(rel, exclude):
            continue
        keep.add(rel)
        t = dst / rel
        if t.is_file() and t.stat().st_size == f.stat().st_size and t.stat().st_mtime >= f.stat().st_mtime:
            continue
        t.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, t)
    if delete and dst.is_dir():
        for f in list(dst.rglob("*")):
            rel = f.relative_to(dst).as_posix()
            if f.is_file() and rel not in keep and not _matches(rel, exclude):
                f.unlink()


class S3Store:
    """An S3 prefix, used through the AWS CLI (the same tool the README and analysis/ use).
    Credentials come from the machine's IAM role, or from AWS_PROFILE on a laptop."""

    def __init__(self, url: str, region: str = ""):
        bucket, _, prefix = url[len("s3://"):].partition("/")
        self.bucket, self.prefix, self.region = bucket, prefix.strip("/"), region
        self.url = f"s3://{bucket}" + (f"/{self.prefix}" if self.prefix else "")
        self.aws = os.environ.get("INSTAB_AWS") or "aws"

    def _key(self, key: str) -> str:
        return f"{self.prefix}/{key}" if self.prefix else key

    def _uri(self, key: str) -> str:
        return f"s3://{self.bucket}/{self._key(key)}"

    def _run(self, *args: str, check: bool = True) -> subprocess.CompletedProcess:
        cmd = [self.aws, *args] + (["--region", self.region] if self.region else [])
        try:
            r = subprocess.run(cmd, capture_output=True, text=True)
        except FileNotFoundError:
            raise AwsCliMissing("the AWS CLI (`aws`) is not installed") from None
        if check and r.returncode != 0:
            err = r.stderr.strip()
            if "Unknown options" in err and "--if-none-match" in err:
                raise AwsCliMissing("this AWS CLI is too old for conditional writes (--if-none-match)")
            hint = ""
            if "credentials" in err.lower() or "expired" in err.lower() or "token" in err.lower():
                hint = ("\n(no valid AWS credentials: on EC2, attach an IAM role with access to the bucket; "
                        "on a laptop, `aws login --profile <profile>` and pass --profile)")
            elif "AccessDenied" in err or "Forbidden" in err:
                hint = f"\n(access denied to {self.bucket}: check the bucket name and the IAM role / profile)"
            raise StoreError(f"`{' '.join(cmd)}` failed:\n{err}{hint}")
        return r

    def list(self, prefix: str) -> dict[str, float]:
        r = self._run("s3api", "list-objects-v2", "--bucket", self.bucket, "--prefix", self._key(prefix),
                      "--output", "json")
        data = json.loads(r.stdout) if r.stdout.strip() else {}
        n = len(self._key(""))
        return {o["Key"][n:]: datetime.fromisoformat(o["LastModified"]).timestamp()
                for o in data.get("Contents") or []}

    def put_text(self, key: str, text: str, if_absent: bool = False) -> bool:
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            f.write(text)
        try:
            args = ["s3api", "put-object", "--bucket", self.bucket, "--key", self._key(key), "--body", f.name]
            if not if_absent:
                self._run(*args)
                return True
            r = self._run(*args, "--if-none-match", "*", check=False)
            if r.returncode == 0:
                return True
            if "PreconditionFailed" in r.stderr or "ConditionalRequestConflict" in r.stderr:
                return False  # someone else wrote it first
            self._run(*args, "--if-none-match", "*")  # raises with the right message
            return True
        finally:
            os.unlink(f.name)

    def put_file(self, key: str, local: Path) -> bool:
        return self._run("s3", "cp", str(local), self._uri(key), "--only-show-errors", check=False).returncode == 0

    def get_text(self, key: str) -> str | None:
        r = self._run("s3", "cp", self._uri(key), "-", check=False)
        if r.returncode == 0:
            return r.stdout
        if any(w in r.stderr for w in ("404", "Not Found", "NoSuchKey", "does not exist")):
            return None
        self._run("s3", "cp", self._uri(key), "-")  # raises with the right message
        return None

    def delete(self, key: str) -> None:
        self._run("s3", "rm", self._uri(key), "--only-show-errors")

    def _sync(self, src: str, dst: str, extra: list[str], tries: int = 4) -> bool:
        for i in range(tries):
            r = self._run("s3", "sync", src, dst, "--only-show-errors", *extra, check=False)
            if r.returncode == 0:
                return True
            log(f"  sync {src} -> {dst} failed (try {i + 1}/{tries}): {r.stderr.strip()[-500:]}")
            time.sleep(min(300, 15 * 3 ** i))
        return False

    def upload_dir(self, local: Path, key: str, exclude=(), delete: bool = False) -> bool:
        extra = [x for p in exclude for x in ("--exclude", p)] + (["--delete"] if delete else [])
        return self._sync(str(local), self._uri(key), extra)

    def download_dir(self, key: str, local: Path) -> bool:
        return self._sync(self._uri(key), str(local), [])


# ----------------------------------------------------------------------------
# Claims: which machine trains which run

def claim_key(sweep: str, run_id: str, attempt: int) -> str:
    return f"{sweep}/_claims/{run_id}/attempt-{attempt}.json"


def result_key(sweep: str, run_id: str, state: str) -> str:
    return f"{sweep}/_claims/{run_id}/result-{state}.json"


@dataclass
class Claim:
    attempts: int = 0          # highest attempt number claimed so far
    last_beat: float = 0.0     # when the latest attempt's machine last refreshed it
    results: set = field(default_factory=set)

    def state(self, now: float, timeout_s: float) -> str:
        """The run's state in the store: completed / stopped / paused / crashed (it ended and is uploaded),
        running (a machine has it), stale (its machine stopped refreshing it), or todo."""
        for s in ("completed", "stopped", "paused", "crashed"):
            if s in self.results:
                return s
        if self.results:
            return sorted(self.results)[0]
        if not self.attempts:
            return "todo"
        return "running" if now - self.last_beat < timeout_s else "stale"


def read_claims(store, sweep: str) -> dict[str, Claim]:
    """All claims of a sweep, from one listing."""
    pre = f"{sweep}/_claims/"
    out: dict[str, Claim] = {}
    for key, mtime in store.list(pre).items():
        run_id, _, fname = key[len(pre):].partition("/")
        c = out.setdefault(run_id, Claim())
        if m := re.fullmatch(r"attempt-(\d+)\.json", fname):
            if int(m.group(1)) > c.attempts:
                c.attempts, c.last_beat = int(m.group(1)), mtime
        elif m := re.fullmatch(r"result-(\w+)\.json", fname):
            c.results.add(m.group(1))
    return out


@dataclass
class Candidate:
    """A run of the batch: one manifest entry of one sweep."""
    sweep: str
    sweep_dir: Path
    entry: dict

    @property
    def run_id(self) -> str:
        return self.entry["run_id"]

    @property
    def key(self) -> str:
        return f"{self.sweep}/{self.run_id}"


def claim_next(store, candidates: list[Candidate], record: dict, timeout_s: float, skip=(),
               now: float | None = None, fits=None) -> tuple[Candidate, int] | None:
    """Claim the first run, in batch order, that nobody has finished or is training, and for which
    `fits(candidate)` (if given) is true. Returns (run, attempt), or None when there is nothing left.
    Safe against other machines claiming at the same moment."""
    now = time.time() if now is None else now
    claims = {s: read_claims(store, s) for s in dict.fromkeys(c.sweep for c in candidates)}
    for c in candidates:
        if c.key in skip:
            continue
        cl = claims[c.sweep].get(c.run_id, Claim())
        if cl.state(now, timeout_s) not in ("todo", "stale"):
            continue
        if fits is not None and not fits(c):
            continue
        k = cl.attempts + 1
        body = json.dumps({**record, "run": c.key, "attempt": k, "claimed": _iso(now)}, indent=1)
        if store.put_text(claim_key(c.sweep, c.run_id, k), body, if_absent=True):
            return c, k
    return None


def unclaim(store, sweep: str, run_id: str, attempt: int) -> None:
    """Give back a run this machine claimed but will not finish (deadline): the next machine that asks
    takes it at once instead of waiting for the claim to time out, and trains it from step 0."""
    store.delete(claim_key(sweep, run_id, attempt))


def release(store, sweeps: list[str], run_ids: list[str], crashed: bool) -> list[str]:
    """Forget that runs ended, so a machine trains them again: the named runs ("run_id" or "sweep/run_id")
    and/or every crashed run. Runs a machine is training are left alone. Returns the released runs."""
    out = []
    for sweep in sweeps:
        for run_id, c in read_claims(store, sweep).items():
            named = run_id in run_ids or f"{sweep}/{run_id}" in run_ids
            if not (named or (crashed and "crashed" in c.results)):
                continue
            if not c.results:
                continue  # running or stale: nothing to release (a stale claim frees itself)
            for k in store.list(f"{sweep}/_claims/{run_id}/"):
                store.delete(k)
            out.append(f"{sweep}/{run_id}")
    return out


# ----------------------------------------------------------------------------
# Plan and status (run on a laptop)

def candidates_for(spec: BatchSpec, write: bool = False) -> list[Candidate]:
    """The batch's runs in order. With `write`, also writes each sweep's manifest and configs locally
    (runs/<sweep>/), which the machine needs to train them."""
    from instab.sweep import expand, read_manifest, write_sweep
    out = []
    pat = re.compile(spec.only) if spec.only else None
    for path in spec.sweeps:
        name = sweep_name(path)
        if write:
            d = write_sweep(path)
            entries = read_manifest(d)
        else:
            _, runs = expand(path)
            d = Path(runs[0].runs_dir)
            entries = [{"run_id": r.run_id, "config": None, "seed": r.seed, "_cfg": r} for r in runs]
        if spec.order == "by_seed":
            import hashlib  # here, not at the top: some system Pythons log errors importing it (no blake2)
            # Waves: every seed-0 run of the sweep before any seed-1 run, and so on. Inside a wave the order
            # is a fixed shuffle, so neither the family nor the GPU type a run lands on follows the file order.
            entries = sorted(entries, key=lambda e: (e["seed"], hashlib.sha256(e["run_id"].encode()).hexdigest()))
        out += [Candidate(name, d, e) for e in entries if not pat or pat.search(e["run_id"])]
    return out


def _steps(cfg) -> int:
    n = cfg.schedule.num_steps
    return min(n, cfg.runtime.max_steps) if cfg.runtime.max_steps > 0 else n


def _flops_per_step(cfg) -> float:
    """6 x matmul parameters + attention, times tokens per step: Model.flops_per_token from the config alone
    (this module cannot import torch). Assumes the 8k vocab when model.vocab_size = 0."""
    m = cfg.model
    width = -(-m.depth * m.aspect_ratio // m.head_dim) * m.head_dim
    heads = width // m.head_dim
    kv = m.n_kv_head or heads
    hidden = int(round(m.mlp_hidden_mult * width / 64)) * 64
    per_block = (width * heads * m.head_dim + 2 * width * kv * m.head_dim + width * width
                 + width * hidden * (3 if m.mlp == "swiglu" else 2))
    vocab = -(-(m.vocab_size or 8192) // 64) * 64
    attn = 12 * m.depth * heads * m.head_dim * m.seq_len
    return (6 * (m.depth * per_block + width * vocab) + attn) * cfg.data.total_batch_size


def relative_step_cost(cfg) -> float:
    """Time of one training step of `cfg` relative to configs/base.toml's, estimated from FLOPs
    (a depth-10 model is about 1.8x). Step times are measured for the base config and scaled by this."""
    from instab.config import RunConfig
    return _flops_per_step(cfg) / _flops_per_step(RunConfig())


def run_hours(cfg, base_step_s: float) -> float:
    """Upper bound on the hours a run takes, if it trains to its last step: steps x the base config's
    seconds per step on this GPU x relative cost, with a safety margin, plus compile, evals and upload."""
    return _steps(cfg) * base_step_s * relative_step_cost(cfg) * SAFETY / 3600 + RUN_OVERHEAD_H


def batch_spend(spec: BatchSpec, store) -> tuple[float, dict[str, float]]:
    """What the batch's machines have cost so far: (£, {instance type: machine-hours}), from the summaries
    the machines keep in the store (a running machine's is at most a heartbeat old). Machine time counts
    from boot when the machine recorded it, else from when the batch started on it."""
    gbp, hours = 0.0, {}
    for k in sorted(store.list(f"_batches/{spec.name}/")):
        if not k.endswith("/summary.json"):
            continue
        try:
            sm = json.loads(store.get_text(k) or "{}")
            t1 = datetime.fromisoformat(sm["updated"]).timestamp()
            t0 = datetime.fromisoformat(sm.get("machine_started") or sm["started"]).timestamp()
        except (json.JSONDecodeError, KeyError, ValueError):
            continue
        h = max(0.0, t1 - t0) / 3600
        itype = sm.get("instance_type") or ""
        hours[itype or "unknown"] = hours.get(itype or "unknown", 0.0) + h
        gbp += h * spec.price(itype)
    return gbp, hours


def _spend_line(spec: BatchSpec, gbp: float, hours: dict[str, float]) -> str:
    by_type = ", ".join(f"{t} {h:.0f} h" for t, h in sorted(hours.items()))
    return (f"Spent so far: about £{gbp:.0f} on {sum(hours.values()):.0f} machine-hours"
            + (f" ({by_type})" if by_type else "")
            + (f"; budget £{spec.budget_gbp:.0f}, machines stop claiming runs at that point" if spec.budget_gbp else ""))


def plan(spec: BatchSpec, batch_file: str, store=None) -> str:
    """What the batch will do and roughly what it costs. With a store, also what is already done."""
    cands = candidates_for(spec)
    if not cands:
        return f"Batch '{spec.name}': no runs (does `only = {spec.only!r}` match any run id?)"
    steps = {c.key: _steps(c.entry["_cfg"]) for c in cands}
    states = {}
    store_note = ""
    if store is not None:
        try:
            now = time.time()
            for s in dict.fromkeys(c.sweep for c in cands):
                cl = read_claims(store, s)
                states.update({f"{s}/{r}": c.state(now, spec.claim_timeout_minutes * 60) for r, c in cl.items()})
        except StoreError as e:
            store_note = f"  (could not read {store.url}: {str(e).splitlines()[0]})"
    todo = [c for c in cands if states.get(c.key, "todo") in ("todo", "stale")]
    sps, gbp = spec.seconds_per_step, spec.gbp_per_hour
    # + ~3 min compile, evals, upload; a depth-10 run costs ~1.8x per step (relative_step_cost)
    run_h = {c.key: steps[c.key] * sps * relative_step_cost(c.entry["_cfg"]) / 3600 + 0.05 for c in cands}
    todo_h = sum(run_h[c.key] for c in todo)
    per = spec.runs_per_machine or len(todo) or 1
    machines = math.ceil(len(todo) / per) if todo else 0
    usable_h = spec.deadline_hours - 1.0  # setup, determinism check, and the tail no run fits into
    if spec.deadline_hours and todo:
        machines = max(machines if spec.runs_per_machine else 0, math.ceil(todo_h / usable_h))
    too_long = [c.key for c in todo if spec.deadline_hours and run_hours(c.entry["_cfg"], sps) > usable_h]
    by_sweep = {}
    for c in cands:
        by_sweep[c.sweep] = by_sweep.get(c.sweep, 0) + 1
    lines = [f"Batch '{spec.name}' ({batch_file})",
             f"  runs:        {len(cands)}  from " + ", ".join(f"{s} ({n})" for s, n in by_sweep.items())
             + (f", only run ids matching {spec.only!r}" if spec.only else ""),
             f"  steps:       {sum(steps.values()):,} in total, {min(steps.values()):,} to {max(steps.values()):,} per run"]
    if store is not None and not store_note:
        counts: dict[str, int] = {}
        for c in cands:
            st = states.get(c.key, "todo")
            counts[st] = counts.get(st, 0) + 1
        lines.append("  in store:    " + ", ".join(f"{n} {s}" for s, n in sorted(counts.items())))
    elif store_note:
        lines.append(store_note)
    if store is not None and not store_note:
        lines.append("  " + _spend_line(spec, *batch_spend(spec, store)))
    lines += [
        f"  to do:       {len(todo)} runs, at most about {todo_h:.0f} GPU-hours, at most about £{todo_h * gbp:.0f}"
        f"  (if every run trained to its last step; failing runs stop early. {sps} s/step, £{gbp}/h)",
        "  order:       " + ("as listed in the sweep files" if spec.order == "listed" else
                             "in waves: every seed-0 run of a sweep, then seed 1, ... (shuffled inside a wave)"),
        "  per machine: " + (f"up to {spec.runs_per_machine} runs" if spec.runs_per_machine else "runs until none are left")
        + f", {spec.runs_per_gpu} at a time per GPU"
        + (f", stops starting runs after {spec.max_hours} h" if spec.max_hours else "")
        + (f"; only starts a run it can finish and upload within {spec.deadline_hours:g} h of booting"
           if spec.deadline_hours else ""),
    ]
    if spec.budget_gbp:
        lines.append(f"  budget:      £{spec.budget_gbp:.0f} for the whole batch: machines stop claiming runs once "
                     "their recorded cost reaches it")
    if todo:
        lines.append(f"  machines:    about {machines} machines cover it, about {todo_h / machines:.1f} h each, "
                     "+ about 0.3 h of setup each"
                     + ("; + about 0.5 h for the determinism check on the first machine per GPU type and commit"
                        if spec.determinism_check_steps else ""))
    if too_long:
        lines.append(f"  WARNING:     {len(too_long)} runs may never fit in deadline_hours = {spec.deadline_hours:g} "
                     f"at {sps} s/step: " + ", ".join(too_long[:5]) + (" ..." if len(too_long) > 5 else ""))
    lines += [
        f"  results:     {spec.upload_to.rstrip('/')}/<sweep>/<run_id>/"
        + ("  (telemetry, checkpoints and dense dumps)" if spec.upload_snapshots else "  (telemetry only)"),
        f"  data from:   {spec.data_from or '(the machine must already have it)'}",
        f"  at the end:  " + ("upload, then shut the machine down" if spec.shutdown else "upload, then leave the machine on"),
    ]
    if todo:
        first = todo[:spec.runs_per_machine or len(todo)]
        lines.append(f"  next machine would train: " + ", ".join(f"{c.key} ({steps[c.key]} steps)" for c in first[:8])
                     + (" ..." if len(first) > 8 else ""))
    lines += ["", f"Start a machine (repeat on as many as you like; each takes the next runs):",
              f"  scripts/aws_batch.sh {batch_file}"]
    return "\n".join(lines)


def status(spec: BatchSpec, store) -> str:
    """Progress of the batch from the store: per sweep, per machine, and the runs that crashed."""
    now = time.time()
    cands = candidates_for(spec)
    if not cands:
        return f"Batch '{spec.name}': no runs (does `only = {spec.only!r}` match any run id?)"
    timeout = spec.claim_timeout_minutes * 60
    order = ["completed", "stopped", "crashed", "paused", "running", "stale", "todo"]
    rows, crashed, stale = [], [], []
    for s in dict.fromkeys(c.sweep for c in cands):
        cl = read_claims(store, s)
        counts = dict.fromkeys(order, 0)
        for c in cands:
            if c.sweep != s:
                continue
            st = cl.get(c.run_id, Claim()).state(now, timeout)
            counts[st] = counts.get(st, 0) + 1
            if st == "crashed":
                crashed.append(c.key)
            elif st == "stale":
                stale.append(c.key)
        rows.append((s, sum(counts.values()), counts))
    w = max(len(r[0]) for r in rows)
    lines = [f"Batch '{spec.name}' in {store.url}", "",
             "  " + "sweep".ljust(w) + "  total  " + "  ".join(f"{o:>9}" for o in order)]
    for s, total, counts in rows:
        lines.append("  " + s.ljust(w) + f"  {total:5d}  " + "  ".join(f"{counts.get(o, 0):9d}" for o in order))
    lines += ["", _spend_line(spec, *batch_spend(spec, store)), ""]
    summaries = sorted(k for k in store.list(f"_batches/{spec.name}/") if k.endswith("/summary.json"))
    if summaries:
        lines.append("Machines:")
    for k in summaries:
        try:
            sm = json.loads(store.get_text(k) or "{}")
        except json.JSONDecodeError:
            continue
        runs = sm.get("runs", [])
        now_running = [f"{r['run']} (step {r.get('step', '?')}/{r.get('num_steps', '?')})" for r in runs
                       if r.get("state") == "training"]
        ended = sum(r.get("state") not in ("training",) for r in runs)
        age = (now - datetime.fromisoformat(sm["updated"]).timestamp()) / 60 if sm.get("updated") else float("nan")
        lines.append(f"  {sm.get('machine', k.split('/')[-2])}  {sm.get('instance_type') or ''}  {sm.get('state', '?')}"
                     + (f" ({sm['reason']})" if sm.get("reason") else "")
                     + f"  {ended} runs done" + (f", training {', '.join(now_running)}" if now_running else "")
                     + f"  [updated {age:.0f} min ago, commit {str(sm.get('commit', ''))[:8]}]")
    if crashed:
        lines += ["", f"Crashed ({len(crashed)}): " + ", ".join(crashed),
                  "  logs: <run>/train.log and stdout.log in the store. To train them again:",
                  "  python scripts/batch.py release <batch file> --crashed"]
    if stale:
        lines += ["", f"Stale ({len(stale)}, their machine stopped; the next machine takes them over): "
                  + ", ".join(stale)]
    return "\n".join(lines)


# ----------------------------------------------------------------------------
# Running a batch on a machine

class BatchStop(Exception):
    """The batch cannot go on (data missing, determinism check failed): stop cleanly, no traceback."""


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _iso(t: float | None = None) -> str:
    return datetime.fromtimestamp(time.time() if t is None else t, timezone.utc).isoformat(timespec="seconds")


def machine_id() -> str:
    """Set by aws_batch.sh (EC2 instance id + start time); otherwise host name + time."""
    import socket
    return os.environ.get("INSTAB_MACHINE") or f"{socket.gethostname()}-{time.strftime('%Y%m%d-%H%M%S')}"


@dataclass
class Active:
    cand: Candidate
    attempt: int
    proc: Any
    started: float
    record: dict
    tries: int = 1


class BatchRunner:
    """Trains this machine's share of a batch. See the module docstring."""

    def __init__(self, spec: BatchSpec, store, *, gpus: list[str] | None = None, poll_s: float = 5.0,
                 heartbeat_s: float = HEARTBEAT_MINUTES * 60, log_path: str | Path | None = None):
        self.spec, self.store = spec, store
        self.gpus, self.poll_s, self.heartbeat_s = gpus, poll_s, heartbeat_s
        self.log_path = Path(log_path) if log_path else None
        self.machine = machine_id()
        self.timeout_s = spec.claim_timeout_minutes * 60
        self.t0 = time.time()
        self.summary: dict = {}
        self.failed_uploads: list[Active] = []
        # When the machine started (aws_batch.sh passes the boot time on EC2), and so when it must be done.
        start = os.environ.get("INSTAB_MACHINE_START", "")
        self.machine_start = float(start) if start else self.t0
        self.deadline = self.machine_start + spec.deadline_hours * 3600 if spec.deadline_hours else None
        self.price = spec.price(os.environ.get("INSTAB_INSTANCE_TYPE", ""))
        # Seconds per step of the base config on this GPU: from the determinism check if it runs, then from
        # the runs this machine trains (normalised by relative_step_cost). Used to decide what still fits.
        self.base_step_s = spec.seconds_per_step
        self.observed_step_s: list[float] = []
        self._cfgs: dict[str, Any] = {}

    # --------------------------------------------------------------- time and money
    def step_s(self) -> float:
        """Base-config seconds per step to plan with: the measured value, or what runs here took if slower."""
        obs = sorted(self.observed_step_s)
        return max(self.base_step_s, obs[len(obs) // 2]) if obs else self.base_step_s

    def _cfg(self, cand: Candidate):
        if cand.key not in self._cfgs:
            from instab.config import config_from_json
            self._cfgs[cand.key] = cand.entry.get("_cfg") or config_from_json(cand.entry["config"])
        return self._cfgs[cand.key]

    def est_hours(self, cand: Candidate) -> float:
        return run_hours(self._cfg(cand), self.step_s())

    def hours_left(self) -> float:
        return (self.deadline - time.time()) / 3600 if self.deadline else math.inf

    def _fits(self, spent: float):
        """Predicate for claim_next: the run can finish before the deadline, and within the budget."""
        def fits(c: Candidate) -> bool:
            h = self.est_hours(c)
            return h <= self.hours_left() and not (self.spec.budget_gbp and spent + h * self.price > self.spec.budget_gbp)
        return fits

    def _why_nothing_claimed(self, skip, spent: float) -> str:
        now = time.time()
        claims = {s: read_claims(self.store, s) for s in dict.fromkeys(c.sweep for c in self.cands)}
        left = [c for c in self.cands if c.key not in skip
                and claims[c.sweep].get(c.run_id, Claim()).state(now, self.timeout_s) in ("todo", "stale")]
        if not left:
            return "no runs left to claim"
        if self.spec.budget_gbp and any(self.est_hours(c) <= self.hours_left() for c in left):
            return (f"budget: the batch's machines have cost about £{spent:.0f} of budget_gbp = "
                    f"£{self.spec.budget_gbp:g}; {len(left)} runs left untrained")
        if not self.deadline:
            return "no runs left to claim"
        return (f"deadline: none of the {len(left)} runs left fits in the {self.hours_left():.1f} h before "
                f"deadline_hours = {self.spec.deadline_hours:g} (shortest needs about "
                f"{min(self.est_hours(c) for c in left):.1f} h at {self.step_s():.2f} s/step)")

    def _spent(self) -> float:
        """The batch's cost so far, for budget_gbp. A store error keeps the last value rather than stopping."""
        if not self.spec.budget_gbp:
            return 0.0
        try:
            self._last_spent = batch_spend(self.spec, self.store)[0]
        except StoreError as e:
            log(f"warning: could not read the batch's spend, using the last value: {e}")
        return getattr(self, "_last_spent", 0.0)

    # --------------------------------------------------------------- bookkeeping
    def _mkey(self, name: str) -> str:
        return f"_batches/{self.spec.name}/{self.machine}/{name}"

    def publish(self) -> None:
        """Summary (and log) to the store. Never fatal: the next heartbeat tries again."""
        self.summary["updated"] = _iso()
        try:
            self.store.put_text(self._mkey("summary.json"), json.dumps(self.summary, indent=1))
            if self.log_path and self.log_path.is_file():
                self.store.put_file(self._mkey("batch.log"), self.log_path)
        except StoreError as e:
            log(f"warning: could not update the machine summary: {e}")

    def _run_record(self, a: Active) -> dict:
        for r in self.summary["runs"]:
            if r["run"] == a.cand.key and r["attempt"] == a.attempt:
                return r
        r = {"run": a.cand.key, "attempt": a.attempt}
        self.summary["runs"].append(r)
        return r

    # --------------------------------------------------------------- the stages
    def run(self) -> dict:
        from instab.common import git_info
        spec = self.spec
        gpu_name = ""
        try:
            import torch
            if torch.cuda.is_available():
                gpu_name = torch.cuda.get_device_name(0)
                self.gpus = self.gpus or [str(i) for i in range(torch.cuda.device_count())]
        except ImportError:
            pass
        self.gpus = self.gpus or ["cpu"]
        self.gpu_name = gpu_name or "cpu"
        self.commit = git_info()["commit"]
        self.record = {"machine": self.machine, "instance_type": os.environ.get("INSTAB_INSTANCE_TYPE", ""),
                       "gpu": self.gpu_name, "commit": self.commit, "batch": spec.name}
        self.summary = {**self.record, "started": _iso(self.t0), "machine_started": _iso(self.machine_start),
                        "deadline": _iso(self.deadline) if self.deadline else None, "gbp_per_hour": self.price,
                        "state": "setting up", "reason": "", "settings": dataclasses.asdict(spec), "runs": []}
        hw = "CPU only" if self.gpus == ["cpu"] else f"{len(self.gpus)} x {self.gpu_name}"
        log(f"batch '{spec.name}' on machine {self.machine} ({hw}), "
            f"commit {self.commit[:12]}; results go to {self.store.url}")
        if self.deadline:
            log(f"deadline: every run is finished and uploaded by {_iso(self.deadline)} "
                f"({self.hours_left():.1f} h from now; deadline_hours = {spec.deadline_hours:g} after the machine started)")
        self.publish()
        try:
            self.cands = candidates_for(spec, write=True)
            for sweep, d in dict((c.sweep, c.sweep_dir) for c in self.cands).items():
                for f in ("manifest.jsonl", "spec.toml"):  # so the store says what each sweep contains
                    self.store.put_file(f"{sweep}/{f}", d / f)
            log(f"{len(self.cands)} runs in the batch")
            left = self.claimable()
            log(f"{left} of them are free to claim")
            if left:
                self.fetch_data()
                self.check_determinism()
                self.summary["state"] = "running"
                self.publish()
                self.summary["reason"] = self.train()
            else:  # a spare machine: stop before the slow setup steps
                self.summary["reason"] = "no runs left to claim: every run is done or being trained"
            self.summary["state"] = "finished"
        except BatchStop as e:
            log(f"stopping: {e}")
            self.summary.update(state="stopped", reason=str(e))
        except BaseException as e:
            self.summary.update(state="failed", reason=f"{type(e).__name__}: {e}")
            raise
        finally:
            self.publish()
        log(f"batch finished on this machine: {self.summary['reason']}")
        return self.summary

    def claimable(self) -> int:
        """How many runs no machine has finished or is training (checked before the slow setup steps,
        so a spare machine stops at once)."""
        now = time.time()
        claims = {s: read_claims(self.store, s) for s in dict.fromkeys(c.sweep for c in self.cands)}
        return sum(claims[c.sweep].get(c.run_id, Claim()).state(now, self.timeout_s) in ("todo", "stale")
                   for c in self.cands)

    def fetch_data(self) -> None:
        """Make sure every dataset the runs use is on this machine."""
        from instab.common import data_root, resolve_dataset
        from instab.config import config_from_json
        names = sorted({config_from_json(c.entry["config"]).data.dataset for c in self.cands})
        for ds in names:
            local = resolve_dataset(ds)
            if (local / "meta.json").is_file():
                log(f"data: {ds} is here ({local})")
                continue
            if "/" in ds or ds.startswith(("~", ".")):
                raise BatchStop(f"data.dataset = {ds!r}: no prepared dataset at {local}")
            if ds == "synthetic":
                log("data: making the synthetic test dataset")
                subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "make_synthetic_data.py")], check=True)
                continue
            if not self.spec.data_from:
                raise BatchStop(f"dataset {ds!r} is not on this machine and data_from is empty")
            dstore = open_store(self.spec.data_from, self.spec.region)
            if dstore.get_text(f"{ds}/meta.json") is None:
                self._prepare_dataset(dstore, ds, local, data_root())
            else:
                log(f"data: downloading {dstore.url}/{ds} -> {local}")
                if not dstore.download_dir(ds, local) or not (local / "meta.json").is_file():
                    raise BatchStop(f"could not download dataset {ds} from {dstore.url}/{ds}")

    def _prepare_dataset(self, dstore, ds: str, local: Path, root: Path) -> None:
        """No machine has prepared `ds` yet: prepare it here and upload it, or wait for the machine that is."""
        lock = f"{ds}/_preparing.json"
        if dstore.put_text(lock, json.dumps(self.record), if_absent=True):
            try:
                log(f"data: {ds} is not in {dstore.url}; preparing it here (15-30+ min), then uploading it")
                self.summary["state"] = f"preparing dataset {ds}"
                self.publish()
                subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "prepare_data.py"), "--dataset", ds],
                               check=True)
                # meta.json last: other machines take its presence to mean the upload is complete
                if not (dstore.upload_dir(local, ds, exclude=["meta.json"])
                        and dstore.put_file(f"{ds}/meta.json", local / "meta.json")):
                    raise BatchStop(f"could not upload the prepared dataset to {dstore.url}/{ds}")
                shutil.rmtree(root / "raw", ignore_errors=True)  # downloaded shards; training needs only {ds}/
            finally:
                dstore.delete(lock)
            return
        log(f"data: another machine is preparing {ds}; waiting for it (up to 4 h)")
        for _ in range(4 * 60):
            time.sleep(60)
            if dstore.get_text(f"{ds}/meta.json") is not None:
                log(f"data: downloading {dstore.url}/{ds} -> {local}")
                if dstore.download_dir(ds, local) and (local / "meta.json").is_file():
                    return
                raise BatchStop(f"could not download dataset {ds}")
        raise BatchStop(f"{ds} did not appear in {dstore.url} within 4 h. If no machine is preparing it, "
                        f"delete {dstore.url}/{lock} and start again")

    def check_determinism(self) -> None:
        """scripts/check_determinism.py once per GPU type and commit; a failure stops every machine."""
        n = self.spec.determinism_check_steps
        if n == 0:
            log("determinism check: off (determinism_check_steps = 0)")
            return
        if self.gpus == ["cpu"]:
            log("determinism check: skipped (no GPU)")
            return
        slug = re.sub(r"[^A-Za-z0-9]+", "-", self.gpu_name).strip("-")
        key = f"_determinism/{slug}/{self.commit[:12] or 'unknown'}.json"
        prev = self.store.get_text(key)
        if prev is not None:
            ok = json.loads(prev).get("ok")
            if ok:
                self._use_measured_step_time(json.loads(prev))
                log(f"determinism check: already passed on {self.gpu_name} at this commit ({self.store.url}/{key})")
                return
            raise BatchStop(f"the determinism check failed on {self.gpu_name} at this commit "
                            f"({self.store.url}/{key}); see docs/RUNBOOK.md section 4")
        log(f"determinism check: {n} steps twice, then a replay (docs/RUNBOOK.md section 4)")
        self.summary["state"] = "checking determinism"
        self.publish()
        from instab.common import runs_root
        from instab.config import config_from_json
        dataset = config_from_json(self.cands[0].entry["config"]).data.dataset  # one the batch uses (fetched)
        before = set(runs_root().glob("determinism_*.json"))
        rc = subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "check_determinism.py"),
                             "--steps", str(n), "--ckpt-every", str(max(10, n // 3)),
                             "--price-per-hour", str(self.spec.gbp_per_hour), f"data.dataset='{dataset}'"],
                            cwd=REPO_ROOT).returncode
        reports = sorted(set(runs_root().glob("determinism_*.json")) - before)
        if not reports:
            raise BatchStop(f"scripts/check_determinism.py crashed (exit {rc}); see the log above")
        report = json.loads(reports[-1].read_text())
        report.update(machine=self.machine, gpu=self.gpu_name, commit=self.commit)
        text = json.dumps(report, indent=1)
        self.store.put_text(key, text)
        self.store.put_text(self._mkey("determinism.json"), text)
        if not report.get("ok"):
            raise BatchStop(f"determinism check FAILED on {self.gpu_name}: report at {self.store.url}/{key}; "
                            "fix it before training the dataset (docs/RUNBOOK.md section 4)")
        log(f"determinism check: passed; {report.get('timing', {}).get('median_step_s')} s/step")
        self._use_measured_step_time(report)

    def _use_measured_step_time(self, report: dict) -> None:
        """The determinism check trains the base config on this GPU type: its step time is what run-time
        estimates start from (until this machine has trained runs of its own)."""
        s = (report.get("timing") or {}).get("median_step_s")
        if isinstance(s, (int, float)) and s > 0:
            self.base_step_s = float(s)
            self.summary["base_step_s"] = self.base_step_s
            log(f"run-time estimates: {s:.2f} s/step for the base config on {self.gpu_name}, "
                f"so a 3000-step base run is planned as {3000 * s * SAFETY / 3600 + RUN_OVERHEAD_H:.1f} h")

    def train(self) -> str:
        """Claim and train runs until the limit, the time budget or the batch runs out. Returns why it stopped."""
        from instab.sweep import run_state, start_run
        spec = self.spec
        limit = spec.runs_per_machine
        slots = [f"{g}#{i}" for g in self.gpus for i in range(spec.runs_per_gpu)]
        running: dict[str, Active] = {}
        done_here: set[str] = set()
        started, reason = 0, ""
        last_beat = last_sync = time.time()
        try:
            while True:
                for slot, a in list(running.items()):
                    if a.proc.poll() is None:
                        continue
                    state = run_state(a.cand.sweep_dir, a.cand.run_id)
                    if state not in ENDED and a.tries < 2:
                        log(f"{a.cand.key}: {state} (exit {a.proc.returncode}); resuming from its last checkpoint")
                        a.proc, _ = start_run(a.cand.sweep_dir, a.cand.entry, slot.split("#")[0])
                        a.tries += 1
                        continue
                    del running[slot]
                    self.finish_run(a, state)
                if self.deadline and running and time.time() >= self.deadline:
                    reason = self._stop_at_deadline(running, reason)
                    break
                if not reason and limit and started >= limit:
                    reason = f"trained runs_per_machine = {limit} runs"
                if not reason and spec.max_hours and (time.time() - self.t0) / 3600 >= spec.max_hours:
                    reason = f"max_hours = {spec.max_hours} reached"
                free = [s for s in slots if s not in running]
                while free and not reason and not (limit and started >= limit):
                    spent = self._spent()
                    got = claim_next(self.store, self.cands, self.record, self.timeout_s, skip=done_here,
                                     fits=self._fits(spent))
                    if got is None:
                        reason = self._why_nothing_claimed(done_here, spent)
                        break
                    cand, attempt = got
                    slot = free.pop(0)
                    proc, resuming = start_run(cand.sweep_dir, cand.entry, slot.split("#")[0])
                    a = Active(cand, attempt, proc, time.time(), {})
                    running[slot] = a
                    done_here.add(cand.key)
                    started += 1
                    a.record = self._run_record(a)
                    a.record.update(state="training", started=_iso(), slot=slot)
                    log(f"start {cand.key} (attempt {attempt}) on {slot}" + (" (resuming)" if resuming else "")
                        + f"  [run {started}{'/' + str(limit) if limit else ''} on this machine; "
                        + f"at most about {self.est_hours(cand):.1f} h"
                        + (f", {self.hours_left():.1f} h left before the deadline]" if self.deadline else "]"))
                    self.publish()
                if not running:
                    break
                now = time.time()
                if now - last_beat >= self.heartbeat_s:
                    last_beat = now
                    self._heartbeat(running)
                if spec.sync_every_minutes and now - last_sync >= spec.sync_every_minutes * 60:
                    last_sync = now
                    for a in running.values():  # telemetry only: lets analysis/plot_run.py follow a running job
                        self.store.upload_dir(a.cand.sweep_dir / a.cand.run_id, a.cand.key,
                                              exclude=["checkpoints/*", "dense/*", "*.tmp"])
                time.sleep(self.poll_s)
        except BaseException:
            for a in running.values():  # don't leave training processes behind
                a.proc.terminate()
            raise
        for a in list(self.failed_uploads):  # one more try before the machine goes away
            log(f"{a.cand.key}: retrying the upload")
            self.failed_uploads.remove(a)
            self.finish_run(a, run_state(a.cand.sweep_dir, a.cand.run_id), retry=True)
        if self.failed_uploads:
            reason += "; UPLOAD FAILED for " + ", ".join(a.cand.key for a in self.failed_uploads)
        return reason

    def _heartbeat(self, running: dict[str, Active]) -> None:
        for a in running.values():
            st = _read_json(a.cand.sweep_dir / a.cand.run_id / "status.json")
            a.record.update(step=st.get("step"), num_steps=st.get("num_steps"))
            try:
                body = json.dumps({**self.record, "run": a.cand.key, "attempt": a.attempt, "beat": _iso()}, indent=1)
                self.store.put_text(claim_key(a.cand.sweep, a.cand.run_id, a.attempt), body)
            except StoreError as e:
                log(f"warning: could not refresh the claim of {a.cand.key}: {e}")
        self.publish()

    def _stop_at_deadline(self, running: dict[str, Active], reason: str) -> str:
        """The deadline came while runs were training (they were slower than estimated): stop them and give
        them back, so another machine trains them from step 0, rather than lose them when the machine is cut off."""
        n = len(running)
        for a in running.values():
            a.proc.terminate()
        for slot, a in list(running.items()):
            try:
                a.proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                a.proc.kill()
            try:
                unclaim(self.store, a.cand.sweep, a.cand.run_id, a.attempt)
            except StoreError as e:  # the claim then times out after claim_timeout_minutes instead
                log(f"warning: could not give back {a.cand.key}: {e}")
            a.record.update(state="given back", ended=_iso(), hours=round((time.time() - a.started) / 3600, 3))
            log(f"{a.cand.key}: stopped at the deadline and given back for another machine")
            del running[slot]
        self.publish()
        note = f"deadline_hours = {self.spec.deadline_hours:g} reached: stopped and gave back {n} unfinished runs"
        return f"{reason}; {note}" if reason else note

    def finish_run(self, a: Active, state: str, retry: bool = False) -> None:
        """Upload a run that ended, mark it done in the store, and free its local disk space."""
        run_dir = a.cand.sweep_dir / a.cand.run_id
        st = _read_json(run_dir / "status.json")
        final = state if state in ENDED or state == "crashed" else "crashed"
        hours = (time.time() - a.started) / 3600
        steps = st.get("step") or 0
        if not retry and state in ENDED and a.tries == 1 and steps >= 1000:  # learn this GPU's real speed
            self.observed_step_s.append(hours * 3600 / (steps * relative_step_cost(self._cfg(a.cand))))
            self.summary["observed_step_s"] = [round(x, 3) for x in self.observed_step_s]
        log(f"{a.cand.key}: {state}" + (f" ({st.get('stop_reason')} at step {st.get('stop_step')})"
                                        if st.get("stop_reason") else "")
            + (f" after {hours:.1f} h" if hours >= 1 else f" after {hours * 60:.0f} min") + "; uploading")
        exclude = ["*.tmp"] + ([] if self.spec.upload_snapshots else ["checkpoints/*", "dense/*"])
        ok = self.store.upload_dir(run_dir, a.cand.key, exclude=exclude, delete=True)
        a.record.update(state=final, stop_reason=st.get("stop_reason"), stop_step=st.get("stop_step"),
                        step=st.get("step"), num_steps=st.get("num_steps"), ended=_iso(), hours=round(hours, 3),
                        uploaded=ok)
        if ok:
            self.store.put_text(result_key(a.cand.sweep, a.cand.run_id, final),
                                json.dumps({**self.record, **a.record}, indent=1))
            if self.spec.upload_snapshots:  # they are in the store now; free the disk for the next runs
                for sub in ("checkpoints", "dense"):
                    shutil.rmtree(run_dir / sub, ignore_errors=True)
            log(f"{a.cand.key}: uploaded to {self.store.url}/{a.cand.key}")
        else:
            log(f"{a.cand.key}: UPLOAD FAILED; it stays on this machine at {run_dir}")
            if not retry:
                self.failed_uploads.append(a)
        self.publish()


def _read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


# ----------------------------------------------------------------------------
# Used by scripts/aws_batch.sh before the venv exists (standard library only)

def preflight(spec: BatchSpec) -> list[str]:
    """Check that this machine can write to `upload_to` (with conditional writes) and read `data_from`.
    Raises StoreError (AwsCliMissing if the AWS CLI must be installed first)."""
    store = open_store(spec.upload_to, spec.region)
    key = f"_batches/{spec.name}/_preflight/{machine_id()}.json"
    if not store.put_text(key, json.dumps({"time": _iso()}), if_absent=True):
        raise StoreError(f"conditional write test failed at {store.url}/{key}")
    store.delete(key)
    lines = [f"can write to {store.url}"]
    if spec.data_from:
        dstore = open_store(spec.data_from, spec.region)
        have = sorted({k.split("/")[0] for k in dstore.list("") if k.endswith("/meta.json")})
        lines.append(f"prepared datasets in {dstore.url}: {', '.join(have) or 'none yet (a machine will prepare it)'}")
    if spec.deadline_hours:
        start = float(os.environ.get("INSTAB_MACHINE_START") or time.time())
        up, left = (time.time() - start) / 3600, spec.deadline_hours - (time.time() - start) / 3600
        if left < 2:
            raise StoreError(f"this machine started {up:.1f} h ago, so only {left:.1f} h are left before "
                             f"deadline_hours = {spec.deadline_hours:g}: not enough for a run. Use a fresh machine.")
        lines.append(f"deadline: this machine started {up:.1f} h ago; every run will be finished and uploaded by "
                     f"{_iso(start + spec.deadline_hours * 3600)} (deadline_hours = {spec.deadline_hours:g})")
    if spec.budget_gbp:
        gbp, hours = batch_spend(spec, store)
        if gbp >= spec.budget_gbp:
            raise StoreError(f"the batch has already cost about £{gbp:.0f} of budget_gbp = £{spec.budget_gbp:g}")
        lines.append(f"budget: about £{gbp:.0f} of £{spec.budget_gbp:g} spent so far")
    return lines


def publish_final(spec: BatchSpec, log_path: Path, exit_code: int) -> None:
    """Upload the machine's log at the very end, and mark the machine failed if the batch never got to."""
    store = open_store(spec.upload_to, spec.region)
    base = f"_batches/{spec.name}/{machine_id()}"
    text = store.get_text(f"{base}/summary.json")
    sm = json.loads(text) if text else {"machine": machine_id(), "batch": spec.name, "runs": [],
                                        "instance_type": os.environ.get("INSTAB_INSTANCE_TYPE", "")}
    if sm.get("state") not in ("finished", "stopped", "failed"):
        sm.update(state="failed" if exit_code else "finished",
                  reason=sm.get("reason") or f"exited with code {exit_code} before the batch ended; see batch.log")
    sm["updated"] = _iso()
    store.put_text(f"{base}/summary.json", json.dumps(sm, indent=1))
    if log_path.is_file():
        store.put_file(f"{base}/batch.log", log_path)
