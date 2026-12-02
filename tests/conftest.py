

import pytest

from instab.config import load_config
from instab.data import make_synthetic


@pytest.fixture(scope="session")
def synth_dir(tmp_path_factory):
    return make_synthetic(tmp_path_factory.mktemp("data") / "synth", vocab_size=512, train_tokens=200_000)


@pytest.fixture
def tiny(synth_dir, tmp_path):
    """Factory for tiny CPU run configs: tiny(extra_overrides...) -> RunConfig."""
    def make(*extra, steps=30, run_id="t"):
        return load_config(None, [
            "model.depth=2", "model.head_dim=64", "model.seq_len=64",
            "data.device_batch_size=8", "data.total_batch_size=1024", f"data.dataset='{synth_dir}'",
            f"schedule.num_steps={steps}", "schedule.warmup_steps=5",
            "runtime.device='cpu'", "runtime.eval_every=10", "runtime.eval_tokens=2048", "runtime.log_every=1000",
            "checkpoint.every=10", "checkpoint.retention='all'", "checkpoint.ring_size=2",
            f"runs_dir='{tmp_path / 'runs'}'", f"run_id='{run_id}'", *extra])
    return make
