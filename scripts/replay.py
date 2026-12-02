"""
Replay part of a recorded run from its checkpoints.

    python scripts/replay.py runs/NAME --start 1200 --end 1300            # verify determinism on a window
    python scripts/replay.py runs/NAME --start 1200 --end 1300 --dump-dense out/   # full state at every step

Exit code 1 if verification finds any mismatch.
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402

from instab.common import setup_logging  # noqa: E402
from instab.replay import dense_dump_hook, replay  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--start", type=int, required=True)
    ap.add_argument("--end", type=int, required=True)
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--dump-dense", type=str, default=None)
    ap.add_argument("--device", type=str, default=None)
    args = ap.parse_args()
    setup_logging()
    hooks = [dense_dump_hook(args.dump_dense)] if args.dump_dense else []
    res = replay(args.run_dir, args.start, args.end, hooks=hooks, verify=not args.no_verify, device=args.device,
                 keep_outputs=False)
    print(json.dumps(res.summary(), indent=2))
    return 0 if (res.ok or args.no_verify) else 1


if __name__ == "__main__":
    sys.exit(main())
