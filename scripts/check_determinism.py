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

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

from instab.checkpoint import list_checkpoints, load_checkpoint  # noqa: E402
from instab.common import REPO_ROOT, runs_root, setup_logging  # noqa: E402
from instab.config import load_config  # noqa: E402
from instab.replay import compare_state, replay  # noqa: E402
from instab.telemetry import load_scalars  # noqa: E402
from instab.trainer import Trainer  # noqa: E402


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
    dirs = {}
    times = {}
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
    cols = ["loss", "grad_norm", "update_norm", "param_norm"]
    same = all(np.array_equal(sa[c].to_numpy(), sb[c].to_numpy(), equal_nan=True) for c in cols)
    first_diff = None
    if not same:
        diff = np.zeros(len(sa), dtype=bool)
        for c in cols:
            diff |= ~((sa[c].to_numpy() == sb[c].to_numpy()) | (np.isnan(sa[c]) & np.isnan(sb[c])).to_numpy())
        first_diff = int(sa.index[np.argmax(diff)])
    last = list_checkpoints(dirs["A"])[-1]
    state_diff = compare_state(load_checkpoint(dirs["A"], last), load_checkpoint(dirs["B"], last))
    report["run_to_run"] = {"scalars_identical": same, "first_differing_step": first_diff,
                            "final_state_mismatches": state_diff[:20], "ok": same and not state_diff}

    ckpts = list_checkpoints(dirs["A"])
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
