"""
Sweeps: expand a spec of failure families x severities x seeds into run configs, and run them.

Spec (TOML), e.g. configs/sweeps/pilot_lr.toml:

    name = "pilot_lr"
    base = "../base.toml"                 # relative to this file
    seeds = [0, 1]
    [overrides]                           # applied to every run
    "runtime.max_steps" = 1500

    [[group]]
    id = "A"                              # used in run ids
    family = ["A"]                        # experiment.family (metadata only)
    overrides = { }                       # fixed for this group
    grid = { "optim.lr_scale" = [1, 2, 4, 8, 16] }   # cartesian product; becomes experiment.severity

Each (group, grid point, seed) becomes runs/<sweep>/<id>-<grid slug>-s<seed>/ with a fully resolved
config.json. `manifest.jsonl` in the sweep directory lists them all.

The runner (run_queue) executes pending runs as subprocesses, several per GPU, skipping finished runs
and resuming interrupted ones, so it can simply be restarted after a preemption.
"""

from __future__ import annotations

import itertools
import json
import os
import re
import subprocess
import sys
import time
import tomllib
from collections import Counter
from pathlib import Path

from instab.common import REPO_ROOT, runs_root
from instab.config import apply_overrides, deep_merge, from_dict, load_config_dict, RunConfig, save_config, validate

FINISHED = {"completed", "stopped"}


def _slug(v) -> str:
    s = str(v).replace(".", "p").replace("-", "m")
    return re.sub(r"[^A-Za-z0-9p]+", "", s)[:24]


def expand(spec_path: str | Path) -> tuple[str, list[RunConfig]]:
    spec_path = Path(spec_path)
    spec = tomllib.loads(spec_path.read_text())
    name = spec["name"]
    base = load_config_dict(spec_path.parent / spec["base"]) if "base" in spec else {}
    base = deep_merge(base, _nest(spec.get("overrides", {})))
    seeds = spec.get("seeds", [0])
    runs = []
    for g in spec["group"]:
        gid = g["id"]
        grid = g.get("grid", {})
        keys = list(grid)
        for values in itertools.product(*(grid[k] for k in keys)) if keys else [()]:
            point = dict(zip(keys, values))
            for seed in g.get("seeds", seeds):
                d = deep_merge(base, _nest(g.get("overrides", {})))
                d = deep_merge(d, _nest(point))
                slug = "-".join(_slug(v) for v in values)
                rid = "-".join(x for x in (gid, slug, f"s{seed}") if x)
                d = apply_overrides(d, [f"seed={seed}", f"run_id='{rid}'"])
                d["experiment"] = deep_merge(d.get("experiment", {}), {
                    "family": g.get("family", [gid]), "severity": dict(point), "sweep": name})
                cfg = from_dict(RunConfig, d)
                if not cfg.runs_dir:
                    cfg.runs_dir = str(runs_root() / name)
                validate(cfg)
                runs.append(cfg)
    ids = [r.run_id for r in runs]
    dup = {i for i in ids if ids.count(i) > 1}
    if dup:
        raise ValueError(f"duplicate run ids in sweep: {sorted(dup)[:5]}")
    return name, runs


def _nest(flat: dict) -> dict:
    """{"a.b": 1} -> {"a": {"b": 1}} (TOML keys may be quoted dotted strings)."""
    out: dict = {}
    for k, v in flat.items():
        node = out
        parts = k.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = _nest(v) if isinstance(v, dict) else v
    return out


def write_sweep(spec_path: str | Path) -> Path:
    name, runs = expand(spec_path)
    sweep_dir = Path(runs[0].runs_dir)
    sweep_dir.mkdir(parents=True, exist_ok=True)
    cfg_dir = sweep_dir / "_configs"
    cfg_dir.mkdir(exist_ok=True)
    with open(sweep_dir / "manifest.jsonl", "w") as f:
        for r in runs:
            p = cfg_dir / f"{r.run_id}.json"
            save_config(r, p)
            f.write(json.dumps({"run_id": r.run_id, "config": str(p), "family": r.experiment.family,
                                "severity": r.experiment.severity, "seed": r.seed}) + "\n")
    (sweep_dir / "spec.toml").write_text(Path(spec_path).read_text())
    return sweep_dir


def read_manifest(sweep_dir: str | Path) -> list[dict]:
    return [json.loads(line) for line in (Path(sweep_dir) / "manifest.jsonl").read_text().splitlines()]


def run_state(sweep_dir: Path, run_id: str) -> str:
    st = sweep_dir / run_id / "status.json"
    if not st.exists():
        return "pending"
    try:
        return json.loads(st.read_text()).get("state", "unknown")
    except json.JSONDecodeError:
        return "unknown"


def status_table(sweep_dir: str | Path) -> dict[str, int]:
    sweep_dir = Path(sweep_dir)
    return dict(Counter(run_state(sweep_dir, e["run_id"]) for e in read_manifest(sweep_dir)))


def start_run(sweep_dir: Path, entry: dict, gpu: str) -> tuple[subprocess.Popen, bool]:
    """Start one manifest entry as a `scripts/train.py` subprocess on `gpu` (an id, or "cpu").
    A run directory that already has a config.json resumes from its checkpoints. Returns (process, resuming)."""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu) if gpu != "cpu" else dict(os.environ)
    run_dir = sweep_dir / entry["run_id"]
    run_dir.mkdir(parents=True, exist_ok=True)
    resuming = (run_dir / "config.json").exists()
    cmd = [sys.executable, str(REPO_ROOT / "scripts" / "train.py")] + (
        ["--resume", str(run_dir)] if resuming else ["--config-json", entry["config"]])
    with open(run_dir / "stdout.log", "a") as log:  # the child keeps its own copy of the handle
        proc = subprocess.Popen(cmd, cwd=REPO_ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    return proc, resuming


def run_queue(sweep_dir: str | Path, gpus: list[str], per_gpu: int = 1, max_hours: float = 0.0,
              retry_crashed: int = 1, poll_s: float = 5.0, filter_re: str | None = None) -> None:
    """Run all unfinished runs of a sweep. Restart-safe: finished runs are skipped, others resume."""
    sweep_dir = Path(sweep_dir)
    todo = [e for e in read_manifest(sweep_dir) if run_state(sweep_dir, e["run_id"]) not in FINISHED]
    if filter_re:
        todo = [e for e in todo if re.search(filter_re, e["run_id"])]
    slots = [g for g in gpus for _ in range(per_gpu)]
    running: dict[str, tuple[subprocess.Popen, dict]] = {}
    attempts: dict[str, int] = {}
    t0 = time.time()
    print(f"{len(todo)} runs to do on {len(slots)} slots", flush=True)
    while todo or running:
        for slot, (proc, e) in list(running.items()):
            if proc.poll() is not None:
                del running[slot]
                state = run_state(sweep_dir, e["run_id"])
                print(f"[{time.strftime('%H:%M:%S')}] {e['run_id']}: {state} (exit {proc.returncode})", flush=True)
                if state not in FINISHED and attempts[e["run_id"]] <= retry_crashed:
                    todo.append(e)  # crashed (OOM, preemption, ...): retry, resuming from its checkpoints
        out_of_time = max_hours > 0 and (time.time() - t0) / 3600 > max_hours
        free = [f"{s}#{i}" for i, s in enumerate(slots) if f"{s}#{i}" not in running] if not out_of_time else []
        while free and todo:
            slot = free.pop(0)
            e = todo.pop(0)
            attempts[e["run_id"]] = attempts.get(e["run_id"], 0) + 1
            proc, resuming = start_run(sweep_dir, e, slot.split("#")[0])
            running[slot] = (proc, e)
            print(f"[{time.strftime('%H:%M:%S')}] start {e['run_id']} on {slot}" + (" (resume)" if resuming else ""),
                  flush=True)
        if out_of_time and not running:
            print(f"time budget of {max_hours}h reached; {len(todo)} runs not started", flush=True)
            break
        time.sleep(poll_s)
    print(json.dumps(status_table(sweep_dir)), flush=True)
