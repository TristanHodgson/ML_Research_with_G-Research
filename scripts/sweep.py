"""
Create and run sweeps of failure families.

    python scripts/sweep.py make configs/sweeps/pilot_lr.toml          # writes runs/<name>/manifest.jsonl
    python scripts/sweep.py run runs/pilot_lr --gpus 0 --per-gpu 2 --max-hours 3
    python scripts/sweep.py status runs/pilot_lr
    python scripts/sweep.py list configs/sweeps/pilot_lr.toml          # print run ids without writing

`run` is restart-safe: kill it and start it again, finished runs are skipped and interrupted runs
resume from their latest checkpoint. --max-hours stops launching new runs once the budget is spent.
"""

import argparse
import json
import sys

from instab.sweep import expand, run_queue, status_table, write_sweep


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("spec")
    li = sub.add_parser("list")
    li.add_argument("spec")
    r = sub.add_parser("run")
    r.add_argument("sweep_dir")
    r.add_argument("--gpus", default="0", help="comma-separated GPU ids, or 'cpu'")
    r.add_argument("--per-gpu", type=int, default=1, help="concurrent runs per GPU (small models underuse a GPU)")
    r.add_argument("--max-hours", type=float, default=0.0, help="stop launching new runs after this many hours")
    r.add_argument("--retry", type=int, default=1, help="retries for crashed runs")
    r.add_argument("--only", default=None, help="regex on run ids")
    s = sub.add_parser("status")
    s.add_argument("sweep_dir")
    args = ap.parse_args()

    if args.cmd == "make":
        d = write_sweep(args.spec)
        print(f"wrote {sum(1 for _ in open(d / 'manifest.jsonl'))} run configs to {d}")
    elif args.cmd == "list":
        name, runs = expand(args.spec)
        for r in runs:
            print(r.run_id, json.dumps(r.experiment.severity))
        print(f"{len(runs)} runs in sweep {name}")
    elif args.cmd == "run":
        run_queue(args.sweep_dir, args.gpus.split(","), args.per_gpu, args.max_hours, args.retry, filter_re=args.only)
    elif args.cmd == "status":
        print(json.dumps(status_table(args.sweep_dir), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
