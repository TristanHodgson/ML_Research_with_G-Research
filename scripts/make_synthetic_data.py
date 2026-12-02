"""
Write a small synthetic token dataset (a sparse random Markov chain), for smoke tests without downloads.

    python scripts/make_synthetic_data.py            # -> $INSTAB_DATA_DIR/synthetic (default ~/.cache/instab/synthetic)
    python scripts/train.py --config configs/tiny_cpu.toml
"""

import argparse

from instab.common import data_root
from instab.data import make_synthetic

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(data_root() / "synthetic"))
    ap.add_argument("--vocab-size", type=int, default=512)
    ap.add_argument("--train-tokens", type=int, default=500_000)
    args = ap.parse_args()
    print(make_synthetic(args.out, args.vocab_size, args.train_tokens))
