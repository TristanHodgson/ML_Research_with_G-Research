"""
Batches: train a sweep's runs on rented machines, a few per machine, with results uploaded to S3.

A batch file (configs/batches/*.toml) says which runs (sweep specs), how many per machine and where the
results go. On a fresh AWS GPU machine, one command does everything and then shuts the machine down:

    scripts/aws_batch.sh configs/batches/dataset.toml          # see the README, "Generate the dataset on AWS"

From a laptop (with the venv and AWS access, e.g. --profile research-edge):

    python scripts/batch.py plan    configs/batches/dataset.toml             # runs, hours, £, what is done already
    python scripts/batch.py plan    configs/batches/dataset.toml runs_per_machine=3   # any setting, on the fly
    python scripts/batch.py status  configs/batches/dataset.toml             # progress of every sweep and machine
    python scripts/batch.py release configs/batches/dataset.toml --crashed   # let crashed runs be trained again
    python scripts/batch.py release configs/batches/dataset.toml dataset/A-8-s0   # retrain one run

Used by scripts/aws_batch.sh on the machine:

    python scripts/batch.py preflight   BATCH [key=value ...]     # checks, with the system Python (no venv yet)
    python scripts/batch.py run         BATCH [key=value ...]     # the batch itself
    python scripts/batch.py publish-log BATCH [key=value ...] --log FILE --exit-code N
"""

import argparse
import os
import sys
from pathlib import Path

from instab.batch import (AwsCliMissing, BatchRunner, BatchStop, StoreError, load_batch, open_store, plan,
                          preflight, publish_final, release, status, sweep_name)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["plan", "status", "release", "run", "preflight", "publish-log"])
    ap.add_argument("batch", help="batch file, e.g. configs/batches/dataset.toml")
    ap.add_argument("args", nargs="*", metavar="key=value | RUN",
                    help="change a batch setting (plan, status, run); runs to release (release)")
    ap.add_argument("--profile", help="AWS CLI profile (laptops; on EC2 the machine's IAM role is used)")
    ap.add_argument("--offline", action="store_true", help="plan: don't look in the store")
    ap.add_argument("--crashed", action="store_true", help="release: every run that crashed")
    ap.add_argument("--log", help="publish-log: the log file")
    ap.add_argument("--exit-code", type=int, default=0, help="publish-log: how the batch ended")
    ap.add_argument("--env-out", help="preflight: write shell variables for aws_batch.sh to this file")
    a = ap.parse_args()
    if a.profile:
        os.environ["AWS_PROFILE"] = a.profile

    overrides = [] if a.command == "release" else a.args
    try:
        spec = load_batch(a.batch, overrides)
    except (ValueError, KeyError) as e:
        raise SystemExit(f"error in {a.batch}: {e}") from None
    batch_file = a.batch

    try:
        if a.command == "plan":
            store = None if a.offline else open_store(spec.upload_to, spec.region)
            print(plan(spec, batch_file, store))
        elif a.command == "status":
            print(status(spec, open_store(spec.upload_to, spec.region)))
        elif a.command == "release":
            if not a.args and not a.crashed:
                raise SystemExit("release: name runs (sweep/run_id or run_id) or pass --crashed")
            done = release(open_store(spec.upload_to, spec.region), [sweep_name(p) for p in spec.sweeps],
                           a.args, a.crashed)
            print(f"released {len(done)} runs" + (": " + ", ".join(done) if done else
                                                  " (only runs that ended can be released)"))
        elif a.command == "preflight":
            for line in preflight(spec):
                print(f"  {line}")
            if a.env_out:
                Path(a.env_out).write_text(f"BATCH_NAME={spec.name}\nSHUTDOWN={int(spec.shutdown)}\n"
                                           f"UPLOAD_TO={spec.upload_to}\n")
        elif a.command == "run":
            try:
                summary = BatchRunner(spec, open_store(spec.upload_to, spec.region),
                                      log_path=os.environ.get("INSTAB_BATCH_LOG")).run()
            except BatchStop:
                return 1
            return 0 if summary["state"] == "finished" and "UPLOAD FAILED" not in summary["reason"] else 1
        elif a.command == "publish-log":
            publish_final(spec, Path(a.log or ""), a.exit_code)
    except AwsCliMissing as e:
        print(f"error: {e}", file=sys.stderr)
        return 3  # aws_batch.sh installs the AWS CLI and tries again
    except StoreError as e:
        raise SystemExit(f"error: {e}") from None
    return 0


if __name__ == "__main__":
    sys.exit(main())
