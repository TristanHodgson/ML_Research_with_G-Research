"""
Prepare a training dataset: get text, train a BPE tokenizer on it, and tokenise it into the flat
token files that training reads. Each prepared dataset is a folder $INSTAB_DATA_DIR/<name>/
(default ~/.cache/instab/<name>/); select it for a run with data.dataset=<name>.

    python scripts/prepare_data.py                                  # ClimbMix, 8k vocab, 1B train tokens
    python scripts/prepare_data.py --dataset fineweb-edu            # FineWeb-Edu instead
    python scripts/prepare_data.py --dataset fineweb-edu --tokenizer climbmix   # ... with ClimbMix's tokenizer
    python scripts/prepare_data.py --train-tokens 200M --name climbmix-200m     # a smaller copy
    python scripts/prepare_data.py --vocab-size 16384 --name climbmix-16k       # a different vocab
    python scripts/prepare_data.py --files my_texts/*.jsonl --name mydata       # your own text
    python scripts/prepare_data.py --list                           # what is available / prepared

Built-in datasets (downloaded from Hugging Face, the same shards nanoChat uses):
    climbmix      NVIDIA ClimbMix, nanoChat's current pretraining corpus (default)
    fineweb-edu   FineWeb-Edu 100B, nanoChat's earlier corpus

Your own text (--files): .parquet (a "text" column, or --text-column), .jsonl (a "text" field per
line) or .txt (one document per file). The first --val-tokens tokens become the validation split.

Output folder:  train.bin, val.bin (uint16 token ids), tokenizer.pkl, meta.json.
Downloads are cached in $INSTAB_DATA_DIR/raw/<dataset>/ and reused. Prepare a dataset once and copy
the folder to every machine: every run that uses it must see identical tokens.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from instab.common import data_root, list_datasets, resolve_dataset
from instab.config import parse_count

HF = "https://huggingface.co/datasets/karpathy"
DATASETS = {
    # name: shard URL prefix, index of the last shard (held out for validation, as in nanoChat), description
    "climbmix": (f"{HF}/climbmix-400b-shuffle/resolve/main", 6542, "NVIDIA ClimbMix (nanoChat's current corpus)"),
    "fineweb-edu": (f"{HF}/fineweb-edu-100b-shuffle/resolve/main", 1822, "FineWeb-Edu 100B (nanoChat's earlier corpus)"),
}


# ----------------------------------------------------------------------------------------------
# Text sources. Each yields batches (lists) of document strings.

def download(url_prefix: str, i: int, raw: Path, attempts: int = 5) -> Path:
    import requests
    name = f"shard_{i:05d}.parquet"
    path = raw / name
    if path.exists():
        return path
    tmp = path.with_suffix(".parquet.tmp")
    for a in range(1, attempts + 1):
        try:
            with requests.get(f"{url_prefix}/{name}", stream=True, timeout=60) as r:
                r.raise_for_status()
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
            os.replace(tmp, path)
            print(f"  downloaded {name}", flush=True)
            return path
        except Exception as e:  # noqa: BLE001
            print(f"  download {name} attempt {a} failed: {e}", flush=True)
            if tmp.exists():
                tmp.unlink()
            time.sleep(2 ** a)
    raise RuntimeError(f"could not download {url_prefix}/{name}")


def parquet_batches(path: Path, column: str = "text"):
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(path)
    for rg in range(pf.num_row_groups):
        yield pf.read_row_group(rg, columns=[column]).column(column).to_pylist()


def shard_batches(url_prefix: str, shard_ids, raw: Path, workers: int, used: list):
    """Download shards in order (prefetching the next ones) and yield their text."""
    shard_ids = list(shard_ids)
    with ThreadPoolExecutor(workers) as ex:
        futures = {}
        for k in range(len(shard_ids)):
            for j in range(k, min(k + workers, len(shard_ids))):
                if j not in futures:
                    futures[j] = ex.submit(download, url_prefix, shard_ids[j], raw)
            path = futures.pop(k).result()
            used.append(path.name)
            yield from parquet_batches(path)


def file_batches(patterns: list[str], text_column: str, used: list, batch: int = 1024):
    files = sorted({f for p in patterns for f in (glob.glob(p) or [p])})
    if not files:
        raise SystemExit("--files matched nothing")
    for f in files:
        p = Path(f)
        if not p.exists():
            raise SystemExit(f"no such file: {p}")
        used.append(str(p))
        if p.suffix == ".parquet":
            yield from parquet_batches(p, text_column)
        elif p.suffix == ".jsonl":
            docs = []
            with open(p) as fh:
                for line in fh:
                    if line.strip():
                        docs.append(json.loads(line)[text_column])
                    if len(docs) == batch:
                        yield docs
                        docs = []
            if docs:
                yield docs
        elif p.suffix == ".txt":
            yield [p.read_text()]
        else:
            raise SystemExit(f"unsupported file type {p.suffix} (use .parquet, .jsonl or .txt)")


# ----------------------------------------------------------------------------------------------

def tokenize_into(tok, batches, out: Path, target: int, threads: int) -> int:
    """Append BOS-prefixed documents from `batches` to `out` until `target` tokens are written."""
    dtype = np.uint16 if tok.vocab_size <= 65536 else np.uint32
    written, t0, last = 0, time.time(), 0.0
    with open(out, "wb") as f:
        for texts in batches:
            rows = tok.encode_batch(texts, num_threads=threads)
            arr = np.concatenate([np.asarray(r, dtype=dtype) for r in rows])[:target - written]
            arr.tofile(f)
            written += len(arr)
            if time.time() - last > 10 or written >= target:
                last = time.time()
                print(f"  {out.name}: {written / 1e6:.1f}M / {target / 1e6:.0f}M tokens "
                      f"({written / max(last - t0, 1e-9) / 1e6:.2f}M tok/s)", flush=True)
            if written >= target:
                break
    if written < target:
        print(f"WARNING: the source ran out: {out.name} has {written:,} tokens (asked for {target:,})")
    return written


def get_tokenizer(args, out: Path, text_for_training):
    from instab.tokenizer import Tokenizer
    if args.tokenizer:
        src = resolve_dataset(args.tokenizer)
        tok = Tokenizer.load(src)
        print(f"using the tokenizer of {src} ({tok.vocab_size} tokens)")
        return tok
    if (out / "tokenizer.pkl").exists() and not args.retrain_tokenizer:
        tok = Tokenizer.load(out)
        print(f"using the existing tokenizer in {out} ({tok.vocab_size} tokens)")
        return tok
    budget = int(args.tok_chars)

    def texts():
        n = 0
        for batch in text_for_training():
            for t in batch:
                t = t[:10_000]
                n += len(t)
                yield t
                if n >= budget:
                    return

    print(f"training a {args.vocab_size}-token BPE tokenizer on {budget / 1e6:.0f}M characters ...")
    t0 = time.time()
    tok = Tokenizer.train(texts(), args.vocab_size)
    tok.save(out)
    print(f"  done in {time.time() - t0:.0f}s")
    return tok


def show_list():
    print("Built-in datasets (python scripts/prepare_data.py --dataset NAME):")
    for k, (_, _, about) in DATASETS.items():
        print(f"  {k:12s} {about}")
    print(f"\nPrepared datasets in {data_root()} (use with data.dataset=NAME):")
    names = list_datasets()
    for name in names:
        m = json.loads((data_root() / name / "meta.json").read_text())
        print(f"  {name:20s} {m['train_tokens'] / 1e6:9.2f}M train tokens, vocab {m['vocab_size']}, from {m.get('dataset')}")
    if not names:
        print("  (none yet)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="climbmix", choices=sorted(DATASETS), help="built-in dataset to download")
    ap.add_argument("--files", nargs="+", default=None, help="use your own text files instead (needs --name)")
    ap.add_argument("--text-column", default="text", help="column / field holding the text in --files")
    ap.add_argument("--name", default="", help="name of the output folder (default: the dataset name)")
    ap.add_argument("--vocab-size", type=int, default=8192)
    ap.add_argument("--tokenizer", default="", help="reuse the tokenizer of another prepared dataset (name or path)")
    ap.add_argument("--train-tokens", default="1B", help="training tokens to write (e.g. 200M, 1B)")
    ap.add_argument("--val-tokens", default="10M", help="validation tokens to write")
    ap.add_argument("--tok-chars", default="2B", help="characters of text used to train the tokenizer")
    ap.add_argument("--tok-shards", type=int, default=8, help="built-in datasets: shards to train the tokenizer on")
    ap.add_argument("--workers", type=int, default=4, help="parallel downloads")
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 8, help="tokeniser threads")
    ap.add_argument("--retrain-tokenizer", action="store_true", help="train a new tokenizer even if one exists")
    ap.add_argument("--list", action="store_true", help="list built-in and prepared datasets, then exit")
    args = ap.parse_args()
    if args.list:
        show_list()
        return 0
    for k in ("train_tokens", "val_tokens", "tok_chars"):
        setattr(args, k, int(parse_count(str(getattr(args, k)), "--" + k.replace("_", "-"))))
    if args.files and not args.name:
        raise SystemExit("--files needs --name (the name you will use as data.dataset)")

    name = args.name or args.dataset
    out = resolve_dataset(name)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "meta.json").exists():
        print(f"NOTE: {out} already holds a prepared dataset; its token files will be rewritten.")

    used_train, used_val, used_tok = [], [], []
    if args.files:
        source = "files:" + ",".join(sorted(args.files))
        stream = file_batches(args.files, args.text_column, used_train)
        tok = get_tokenizer(args, out, lambda: file_batches(args.files, args.text_column, used_tok))
        print("tokenising the validation split (the first documents) ...")
        val_n = tokenize_into(tok, stream, out / "val.bin", args.val_tokens, args.threads)
        print("tokenising the training split ...")
        train_n = tokenize_into(tok, stream, out / "train.bin", args.train_tokens, args.threads)
        used_val = used_train[:1]
    else:
        url, last, _ = DATASETS[args.dataset]
        source = url
        raw = data_root() / "raw" / args.dataset
        raw.mkdir(parents=True, exist_ok=True)
        tok = get_tokenizer(args, out, lambda: shard_batches(url, range(args.tok_shards), raw, args.workers, used_tok))
        print("tokenising the validation split (the last shard, as in nanoChat) ...")
        val_n = tokenize_into(tok, shard_batches(url, [last], raw, 1, used_val), out / "val.bin",
                              args.val_tokens, args.threads)
        print("tokenising the training split ...")
        train_n = tokenize_into(tok, shard_batches(url, range(last), raw, args.workers, used_train),
                                out / "train.bin", args.train_tokens, args.threads)

    if args.tokenizer and resolve_dataset(args.tokenizer).resolve() != out.resolve():
        shutil.copy(resolve_dataset(args.tokenizer) / "tokenizer.pkl", out / "tokenizer.pkl")
    meta = {
        "dataset": "files" if args.files else args.dataset, "name": name, "source": source,
        "vocab_size": tok.vocab_size, "bos_id": tok.bos_id,
        "dtype": "uint16" if tok.vocab_size <= 65536 else "uint32",
        "train_tokens": train_n, "val_tokens": val_n,
        "train_sources": used_train, "val_sources": used_val,
        "tokenizer_digest": tok.digest(), "tokenizer_from": args.tokenizer or name,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "packing": "flat stream, documents prefixed with BOS; rows are windows of seq_len+1 at multiples of seq_len",
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps({k: v for k, v in meta.items() if "sources" not in k}, indent=2))
    print(f"\nReady. Train on it with:  python scripts/train.py data.dataset={name} --run-id ...")
    return 0


if __name__ == "__main__":
    sys.exit(main())
