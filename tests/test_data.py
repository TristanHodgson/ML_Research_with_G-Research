import numpy as np
import torch

from instab.config import ShockConfig
from instab.data import BatchSource, TokenFile


def _src(synth_dir, seed=0, shocks=None, B=4, T=32, accum=2):
    return BatchSource(TokenFile(synth_dir, "train"), T, B, accum, seed, "cpu", shocks)


def test_batches_are_deterministic(synth_dir):
    a, b = _src(synth_dir), _src(synth_dir)
    for step, micro in [(0, 0), (5, 1), (123, 0)]:
        xa, ya = a.batch(step, micro)
        xb, yb = b.batch(step, micro)
        assert torch.equal(xa, xb) and torch.equal(ya, yb)
        assert torch.equal(xa[:, 1:], ya[:, :-1])  # targets are inputs shifted by one


def test_seed_changes_order(synth_dir):
    xa, _ = _src(synth_dir, seed=0).batch(3, 0)
    xb, _ = _src(synth_dir, seed=1).batch(3, 0)
    assert not torch.equal(xa, xb)


def test_epoch_wraps_and_covers_all_rows(synth_dir):
    s = _src(synth_dir, B=7, accum=1)
    n = s.N
    steps = -(-n // 7)
    ids = np.concatenate([s.row_ids(t, 0) for t in range(steps)])[:n]
    assert sorted(ids.tolist()) == list(range(n))  # first epoch is a permutation
    nxt = s.row_ids(steps + 3, 0)  # second epoch, different order
    assert ((nxt >= 0) & (nxt < n)).all()


def test_shocks_only_at_given_steps(synth_dir):
    clean = _src(synth_dir)
    shocked = _src(synth_dir, shocks=ShockConfig(steps=[10], kind="repeat_token", fraction=0.5, length=2))
    for step in (9, 12):
        assert torch.equal(clean.batch(step, 0)[0], shocked.batch(step, 0)[0])
    for step in (10, 11):
        x, _ = shocked.batch(step, 0)
        assert not torch.equal(clean.batch(step, 0)[0], x)
        constant_rows = sum(int((r == r[0]).all()) for r in x)
        assert constant_rows == 2  # half of B=4 rows are a single repeated token
    assert torch.equal(shocked.batch(10, 1)[0], _src(synth_dir, shocks=shocked.shocks).batch(10, 1)[0])


def test_subset_tokens_limits_unique_data(synth_dir):
    T = 32
    s = BatchSource(TokenFile(synth_dir, "train"), T, 4, 1, 0, "cpu", subset_tokens=10 * T + 1)
    assert s.N == 10
    ids = np.concatenate([s.row_ids(step, 0) for step in range(10)])
    assert ids.max() < 10 and len(set(ids.tolist())) == 10   # 40 rows drawn = 4 epochs over the same 10
