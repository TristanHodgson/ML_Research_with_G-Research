"""
Label runs and build the dataset tables.

    python analysis/label_runs.py runs/pilot_lr runs/main --out datasets/main
    python analysis/label_runs.py runs/main --out datasets/main --reference   # also flag runs above the healthy median

Writes labels.json into every run directory and runs/events/mechanisms.parquet into --out.
Labelling is offline and cheap: rerun it whenever the label definitions (analysis/labels.py) change.
"""

import argparse
import json
import sys
from dataclasses import fields

from analysis.dataset import build_dataset
from analysis.labels import LabelConfig
from instab.config import parse_value


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", nargs="+", help="run directories or directories containing runs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--reference", action="store_true", help="use the median healthy loss curve as a reference")
    ap.add_argument("--set", nargs="*", default=[], help="LabelConfig overrides, e.g. spike_k=5")
    args = ap.parse_args()
    kw = {}
    names = {f.name for f in fields(LabelConfig)}
    for s in args.set:
        k, v = s.split("=", 1)
        if k not in names:
            raise SystemExit(f"unknown label setting {k}; options: {sorted(names)}")
        kw[k] = parse_value(v)
    runs = build_dataset(args.roots, args.out, LabelConfig(**kw), use_reference=args.reference)
    if len(runs):
        print(runs.groupby(["family", "outcome"]).size().to_string())
        print(json.dumps(runs["failure_mode"].value_counts(dropna=False).to_dict(), indent=1, default=str))
    print(f"{len(runs)} runs -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
