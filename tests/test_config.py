import json

import pytest

from instab.config import (RunConfig, config_from_json, from_dict, load_config, save_config, to_dict,
                           trajectory_hash)


def test_base_config_loads():
    cfg = load_config("configs/base.toml")
    assert cfg.model.depth == 8 and cfg.fp8.enabled and cfg.fp8.backend == "emulated"


def test_inherit_and_overrides():
    cfg = load_config("configs/tiny_cpu.toml", ["optim.lr_scale=4", "fp8.scaling=delayed", "model.qk_norm=false",
                                                "data.shocks.steps=[5, 9]"])
    assert cfg.model.depth == 2 and cfg.model.aspect_ratio == 64  # from tiny + inherited base
    assert cfg.optim.lr_scale == 4.0 and cfg.fp8.scaling == "delayed" and cfg.model.qk_norm is False
    assert cfg.data.shocks.steps == [5, 9]


def test_unknown_key_is_an_error():
    with pytest.raises(KeyError):
        load_config(None, ["optim.lr_scael=4"])
    with pytest.raises(KeyError):
        load_config(None, ["optm.lr_scale=4"])


def test_invalid_value_rejected():
    with pytest.raises(ValueError, match="needs fp8.granularity"):
        load_config(None, ["fp8.scaling=delayed", "fp8.granularity=row"])
    with pytest.raises(ValueError, match="optim.lr_scale"):
        load_config(None, ["optim.lr_scale=0"])
    with pytest.raises(ValueError, match="model.mlp"):
        load_config(None, ["model.mlp=swish"])


def test_every_setting_has_allowed_values_and_defaults_satisfy_them():
    from instab.config import ALLOWED, flatten
    keys = set(flatten(to_dict(RunConfig())))
    assert sorted(keys - set(ALLOWED)) == [], "add these settings to config.ALLOWED"
    assert sorted(set(ALLOWED) - keys) == [], "config.ALLOWED has settings that no longer exist"
    load_config("configs/base.toml")  # validate() runs inside


def test_json_roundtrip(tmp_path):
    cfg = load_config("configs/base.toml", ["experiment.family=['A']", "experiment.severity={'optim.lr_scale': 8}"])
    save_config(cfg, tmp_path / "c.json")
    back = config_from_json(tmp_path / "c.json")
    assert to_dict(back) == to_dict(cfg)
    assert json.loads((tmp_path / "c.json").read_text())["experiment"]["family"] == ["A"]


def test_trajectory_hash_ignores_metadata():
    a = from_dict(RunConfig, {})
    b = from_dict(RunConfig, {"run_id": "x", "experiment": {"family": ["A"]}, "telemetry": {"every": 5},
                              "runtime": {"max_steps": 10, "eval_every": 3}, "checkpoint": {"every": 7}})
    c = from_dict(RunConfig, {"optim": {"lr_scale": 2.0}})
    assert trajectory_hash(a) == trajectory_hash(b)
    assert trajectory_hash(a) != trajectory_hash(c)


def test_base_toml_lists_every_setting_with_its_default():
    """configs/base.toml is the user-facing reference: it must contain every key, with the code default."""
    from instab.config import flatten, load_config_dict
    in_file = flatten(load_config_dict("configs/base.toml"))
    in_code = flatten(to_dict(RunConfig()))
    assert sorted(set(in_code) - set(in_file)) == [], "add these settings to configs/base.toml"
    assert sorted(set(in_file) - set(in_code)) == [], "configs/base.toml has settings the code does not know"
    diff = {k: (in_file[k], in_code[k]) for k in in_code if in_file[k] != in_code[k]}
    assert diff == {}, "configs/base.toml value != default in instab/config.py: (file, code)"


def test_training_length_and_counts():
    cfg = load_config("configs/base.toml", ["schedule.train_tokens=100M"])
    assert cfg.schedule.num_steps == -(-100_000_000 // 131072) == 763
    cfg = load_config("configs/base.toml", ["schedule.train_tokens=1.5B", "data.total_batch_size=2**18"])
    assert cfg.schedule.num_steps == -(-1_500_000_000 // 2**18)
    assert load_config(None, ["data.subset_tokens=20M"]).data.subset_tokens == 20_000_000
    assert load_config(None, ["schedule.num_steps=1e3"]).schedule.num_steps == 1000
    with pytest.raises(ValueError):
        load_config(None, ["schedule.num_steps=lots"])


def test_example_configs_load():
    from pathlib import Path
    for p in sorted(Path("configs").glob("*.toml")):
        load_config(p)
