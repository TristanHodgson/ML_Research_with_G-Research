"""
Pilot check: is training bitwise deterministic on this machine, and what does a run cost?

    python scripts/check_determinism.py --config configs/base.toml --steps 300 --price-per-hour 2.0

1. Trains run A for --steps steps (checkpoint every --ckpt-every, all kept).
2. Trains run B with the identical config in a fresh directory (run-to-run determinism).
3. Replays A from its second checkpoint to the end, comparing per-step scalars, tensor statistics
   and the state at every later checkpoint bit for bit (checkpoint replay determinism).
4. Reports step time and projects time and cost of a full run of the config.

Writes a JSON report to <runs_dir>/determinism_<timestamp>.json. Exit code 1 on any mismatch.
If this fails on GPU, try runtime.attn_backend=sdpa_math, then runtime.compile=false, to find the
non-deterministic component (see docs/RUNBOOK.md).
"""

import argparse
import json
import shutil
import sys
import time

import numpy as np

from instab.checkpoint import list_checkpoints, load_checkpoint
from instab.common import REPO_ROOT, runs_root, setup_logging
from instab.config import load_config
from instab.replay import compare_state, replay
from instab.telemetry import load_scalars
from instab.trainer import Trainer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "base.toml"))
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--ckpt-every", type=int, default=100)
    ap.add_argument("--price-per-hour", type=float, default=0.0, help="GPU price, for the cost projection")
    ap.add_argument("--keep", action="store_true", help="keep the two run directories")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    setup_logging()

    base = load_config(args.config, args.overrides)
    full_steps = base.schedule.num_steps
    stamp = time.strftime("%Y%m%d-%H%M%S")
    root = runs_root(base.runs_dir) / f"_determinism_{stamp}"
    dirs, times = {}, {}
    for name in ("A", "B"):
        cfg = load_config(args.config, args.overrides + [
            f"runtime.max_steps={args.steps}", f"checkpoint.every={args.ckpt_every}", "checkpoint.retention='all'",
            "checkpoint.ring_size=0", f"run_id='{name}'", f"runs_dir='{root}'"])
        dirs[name] = root / name
        t0 = time.time()
        Trainer(cfg, dirs[name]).run()
        times[name] = time.time() - t0

    report = {"config": args.config, "overrides": args.overrides, "steps": args.steps}
    sa, sb = load_scalars(dirs["A"]), load_scalars(dirs["B"])
    a, b = (s[["loss", "grad_norm", "update_norm", "param_norm"]].to_numpy() for s in (sa, sb))
    diff = ~((a == b) | (np.isnan(a) & np.isnan(b))).all(axis=1)
    ckpts = list_checkpoints(dirs["A"])
    state_diff = compare_state(load_checkpoint(dirs["A"], ckpts[-1]), load_checkpoint(dirs["B"], ckpts[-1]))
    report["run_to_run"] = {"scalars_identical": not diff.any(),
                            "first_differing_step": int(sa.index[np.argmax(diff)]) if diff.any() else None,
                            "final_state_mismatches": state_diff[:20], "ok": not diff.any() and not state_diff}

    start = ckpts[1] if len(ckpts) > 2 else ckpts[0]
    t0 = time.time()
    res = replay(dirs["A"], start, args.steps, keep_outputs=False)
    report["replay"] = res.summary()
    report["replay_seconds"] = round(time.time() - t0, 1)

    dt = sa["dt"].to_numpy()[10:]
    step_s = float(np.median(dt)) if len(dt) else float("nan")
    hours = step_s * full_steps / 3600
    report["timing"] = {"median_step_s": round(step_s, 4), "tokens_per_s": round(base.data.total_batch_size / step_s),
                        "projected_full_run_hours": round(hours, 3), "full_run_steps": full_steps,
                        "projected_full_run_cost": round(hours * args.price_per_hour, 3) if args.price_per_hour else None,
                        "wall_s": times}
    report["ok"] = report["run_to_run"]["ok"] and res.ok
    out = runs_root(base.runs_dir) / f"determinism_{stamp}.json"
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"\n{'PASS' if report['ok'] else 'FAIL'}: report written to {out}")
    if not args.keep:
        shutil.rmtree(root, ignore_errors=True)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
