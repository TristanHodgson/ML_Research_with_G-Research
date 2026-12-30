import numpy as np

from analysis.labels import LabelConfig, detect_divergence, detect_spikes


def _curve(n=1000, seed=0):
    rng = np.random.default_rng(seed)
    steps = np.arange(n)
    loss = 3 + 5 * np.exp(-steps / 150) + rng.normal(0, 0.02, n)
    return steps, loss


def test_healthy_curve_has_no_events():
    steps, loss = _curve()
    assert detect_spikes(steps, loss, LabelConfig(), False) == []
    assert detect_divergence(steps, loss, LabelConfig()) is None


def test_recovered_and_unrecovered_spikes():
    steps, loss = _curve()
    loss[400:405] += 2.0                      # spike that comes back
    loss[700:] += 1.5                          # jumps and stays up
    ev = detect_spikes(steps, loss, LabelConfig(), True)
    assert [e.start for e in ev] == [400, 700]
    assert ev[0].recovered is True and ev[0].end is not None and ev[0].end < 420
    assert ev[1].recovered is False


def test_divergence_onset():
    steps, loss = _curve()
    loss[600:] += np.linspace(0, 4, 400)       # slow blow-up to the end
    d = detect_divergence(steps, loss, LabelConfig())
    assert d is not None and 600 < d.start < 750


def test_divergence_needs_patience():
    steps, loss = _curve()
    loss[950:] += 3                            # only 50 steps above: not "sustained"
    assert detect_divergence(steps, loss, LabelConfig(divergence_patience=100)) is None


def test_reference_curve_flags_runs_that_never_learn():
    steps, _ = _curve()
    flat = np.full(len(steps), 6.0) + np.random.default_rng(1).normal(0, 0.02, len(steps))
    ref = 3 + 5 * np.exp(-steps / 150)
    assert detect_divergence(steps, flat, LabelConfig()) is None
    d = detect_divergence(steps, flat, LabelConfig(), reference=ref)
    assert d is not None
