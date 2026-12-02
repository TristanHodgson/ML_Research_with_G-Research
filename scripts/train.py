"""
Train one model.

Every setting lives in a TOML config; configs/base.toml lists ALL of them with explanations.
Change any of them on the command line with section.key=value:

    python scripts/train.py --run-id my-run                                      # base settings
    python scripts/train.py --run-id lr4 optim.lr_scale=4                        # 4x learning rates
    python scripts/train.py --run-id adamw optim.matrix_optimizer=adamw
    python scripts/train.py --run-id short schedule.train_tokens=100M            # train on 100M tokens
    python scripts/train.py --run-id fw data.dataset=fineweb-edu                 # another prepared dataset
    python scripts/train.py --run-id bf16 fp8.enabled=false                      # bf16 baseline
    python scripts/train.py --config configs/example.toml --run-id mine          # your own config file

    python scripts/train.py optim.lr_scale=4 --dry-run       # print the run plan and exit (no training)
    python scripts/train.py --show-config                    # every setting, its value and allowed values

    python scripts/train.py --resume runs/my-run             # continue an interrupted run
    python scripts/train.py --config-json runs/x/config.json # repeat a run exactly (the sweep runner uses this)

Output goes to runs/<run-id>/ (or $INSTAB_RUNS_DIR). If that directory already has checkpoints, the
run resumes from the latest one, bitwise identical to an uninterrupted run. Exit code 0 for
completed and stopped (failed) runs, since a training failure is a valid outcome here; non-zero
only if the process crashed.
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # before torch initialises cuBLAS

import argparse  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

from instab.common import setup_logging  # noqa: E402
from instab.config import ALLOWED, config_from_json, flatten, load_config, to_dict, validate  # noqa: E402
from instab.trainer import Trainer, new_run_dir  # noqa: E402

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "configs" / "base.toml"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("overrides", nargs="*", metavar="section.key=value",
                    help="change a setting, e.g. optim.lr_scale=4 (see configs/base.toml for all settings)")
    ap.add_argument("--config", type=str, default=str(DEFAULT_CONFIG),
                    help="TOML config file (default: configs/base.toml)")
    ap.add_argument("--run-id", type=str, default=None, help="name of the run directory (default: timestamp)")
    ap.add_argument("--dry-run", action="store_true", help="build the model and data, print the plan, don't train")
    ap.add_argument("--show-config", action="store_true", help="print every setting, its value and its allowed values, then exit")
    ap.add_argument("--resume", type=str, default=None, help="run directory to continue")
    ap.add_argument("--config-json", type=str, default=None, help="fully resolved config.json of an earlier run")
    args = ap.parse_args()
    setup_logging()

    try:  # mistakes in the config or data: a one-line message instead of a traceback
        if args.resume:
            run_dir = Path(args.resume)
            tr = Trainer(config_from_json(run_dir / "config.json"), run_dir)
        else:
            if args.config_json:
                cfg = config_from_json(args.config_json)
                if args.overrides:
                    raise SystemExit("overrides are not allowed with --config-json")
            else:
                cfg = load_config(args.config, args.overrides)
            if args.run_id:
                cfg.run_id = args.run_id
            validate(cfg)
            if args.show_config:
                for k, v in flatten(to_dict(cfg)).items():
                    rule = ALLOWED.get(k)
                    print(f"{k} = {v!r}".ljust(48) + (f"  # allowed: {rule.text}" if rule else ""))
                return 0
            if args.dry_run:
                tr = Trainer(cfg, None, write=False)
                print(tr.plan())
                return 0
            run_dir = new_run_dir(cfg)
            tr = Trainer(cfg, run_dir)
    except (FileNotFoundError, KeyError, ValueError, AssertionError) as e:
        if os.environ.get("INSTAB_DEBUG"):
            raise
        raise SystemExit(f"error: {e}  (set INSTAB_DEBUG=1 for the traceback)") from None
    result = tr.run()
    print(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
