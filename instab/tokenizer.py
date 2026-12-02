"""
BPE tokenizer: trained with rustbpe, applied with tiktoken. Ported from nanoChat's nanochat/tokenizer.py
(chat rendering removed: this project only pretrains). Only data preparation needs it; training reads
pre-tokenised data.
"""

from __future__ import annotations

import hashlib
import pickle
from pathlib import Path

# Kept identical to nanoChat so token ids of special tokens match upstream conventions.
SPECIAL_TOKENS = ["<|bos|>", "<|user_start|>", "<|user_end|>", "<|assistant_start|>", "<|assistant_end|>",
                  "<|python_start|>", "<|python_end|>", "<|output_start|>", "<|output_end|>"]

# nanoChat's GPT-4-style split pattern (numbers split into groups of up to 2 digits).
SPLIT_PATTERN = (r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,2}| ?[^\s\p{L}\p{N}]++[\r\n]*|"""
                 r"""\s*[\r\n]|\s+(?!\S)|\s+""")


class Tokenizer:
    def __init__(self, enc):
        self.enc = enc
        self.bos_id = enc.encode_single_token("<|bos|>")

    @classmethod
    def train(cls, text_iterator, vocab_size: int) -> "Tokenizer":
        import rustbpe
        import tiktoken
        tok = rustbpe.Tokenizer()
        n = vocab_size - len(SPECIAL_TOKENS)
        assert n >= 256, f"vocab_size too small: {vocab_size}"
        tok.train_from_iterator(text_iterator, n, pattern=SPLIT_PATTERN)
        ranks = {bytes(k): v for k, v in tok.get_mergeable_ranks()}
        special = {name: len(ranks) + i for i, name in enumerate(SPECIAL_TOKENS)}
        enc = tiktoken.Encoding(name="rustbpe", pat_str=tok.get_pattern(), mergeable_ranks=ranks,
                                special_tokens=special)
        return cls(enc)

    @classmethod
    def load(cls, directory: str | Path) -> "Tokenizer":
        with open(Path(directory) / "tokenizer.pkl", "rb") as f:
            return cls(pickle.load(f))

    def save(self, directory: str | Path) -> Path:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        p = d / "tokenizer.pkl"
        with open(p, "wb") as f:
            pickle.dump(self.enc, f)
        return p

    @property
    def vocab_size(self) -> int:
        return self.enc.n_vocab

    def encode_batch(self, texts: list[str], num_threads: int = 8) -> list[list[int]]:
        """Encode documents, each prefixed with BOS."""
        ids = self.enc.encode_ordinary_batch(texts, num_threads=num_threads)
        return [[self.bos_id] + row for row in ids]

    def decode(self, ids) -> str:
        return self.enc.decode(list(ids))

    def digest(self) -> str:
        """Content hash of the vocabulary (recorded in the data's meta.json)."""
        h = hashlib.sha256()
        for i in range(self.enc.n_vocab):
            h.update(self.enc.decode_single_token_bytes(i))
            h.update(b"\x00")
        return h.hexdigest()[:16]
