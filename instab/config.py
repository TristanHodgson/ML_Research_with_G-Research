"""
Run configuration.

A run is fully described by a `RunConfig` (plus the code commit and the prepared
data, both recorded in env.json). Everything is a plain dataclass so it
round-trips through JSON exactly; the resolved config is written to every run
directory as config.json and is what replay and twin runs read back.

Config files are TOML. CLI overrides use dotted keys, e.g.
    python scripts/train.py optim.lr_scale=4 fp8.scaling=delayed schedule.train_tokens=100M

configs/base.toml lists every setting with an explanation; it must match the defaults below
(tests/test_config.py checks this).

Unknown keys are an error (a typo in a sweep would otherwise silently produce
a run with default settings).

IMPORTANT: `experiment` holds the failure family and severity of a run. It is
metadata for analysis and held-out splits only. It must never be used as a
predictor input; see docs/DATASET.md.
"""

from __future__ import annotations

import ast
import copy
import dataclasses
import hashlib
import json
import tomllib
import types
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ModelConfig:
    depth: int = 8                    # number of transformer blocks
    aspect_ratio: int = 64            # model_dim = depth * aspect_ratio, rounded up to a multiple of head_dim
    head_dim: int = 128
    n_kv_head: int = 0                # 0 = same as n_head (no GQA)
    seq_len: int = 1024
    window_pattern: str = "L"         # nanoChat sliding windows; "L" = full context (SDPA has no efficient windows)
    vocab_size: int = 0               # 0 = take from the prepared data's meta.json
    # --- architecture knobs (failure families C and D) ---
    mlp: str = "relu2"                # relu2 (nanoChat default) | swiglu | gelu
    mlp_hidden_mult: float = 4.0      # hidden = mult * dim (swiglu: per branch, so use ~8/3 for equal params)
    qk_norm: bool = True
    qk_scale: float = 1.2             # multiplies q and k after QK-norm (nanoChat default); ignored without qk_norm
    logit_softcap: float = 15.0       # 0 disables the tanh softcap on output logits
    value_embeds: bool = True         # nanoChat ResFormer value embeddings on alternating layers
    smear: bool = True                # nanoChat previous-token "smear" gate
    backout: bool = True              # nanoChat mid-layer residual subtraction before lm_head
    # --- initialisation knobs (failure family F) ---
    init_scale: float = 1.0           # multiplies the init std of all block matrices
    embed_init_std: float = 0.8
    lm_head_init_std: float = 0.001
    zero_init_proj: bool = True       # nanoChat zero-inits attn.c_proj and mlp.c_proj
    proj_init_scale: float = 1.0      # init scale for c_proj when zero_init_proj = false (relative to c_q)


@dataclass
class FP8Config:
    enabled: bool = True              # false = plain bf16 run (the "twin" of an FP8 run)
    backend: str = "emulated"         # emulated (true FP8 rounding, bf16/fp32 GEMM) | scaled_mm (hardware FP8 GEMM)
    fwd_format: str = "e4m3"          # format of activations and weights
    bwd_format: str = "e5m2"          # format of gradients
    scaling: str = "current"          # current (dynamic, per call) | delayed (amax history, TE-style)
    amax_history_len: int = 16        # delayed scaling only
    amax_compute: str = "max"         # delayed scaling only: max | most_recent
    granularity: str = "tensor"       # tensor | row | block
    block_size: int = 32              # granularity = block only (MX-style blocks along the contraction dim)
    pow2_scales: bool = True          # round scales down to powers of two (exact emulation; MX/DeepSeek style)
    margin: int = 0                   # scale = fp8_max / (amax * 2**margin); negative = deliberate over-scaling (saturation)
    # Which nn.Linear modules run in FP8: fnmatch patterns over the module's qualified name.
    include: list[str] = field(default_factory=lambda: ["transformer.h.*.attn.c_[qkv]", "transformer.h.*.attn.c_proj",
                                                         "transformer.h.*.mlp.c_*"])
    exclude: list[str] = field(default_factory=list)
    fast_accum: bool = False          # scaled_mm backend only


@dataclass
class OptimConfig:
    matrix_optimizer: str = "muon"    # muon | adamw  (for the 2D block matrices)
    lr_scale: float = 1.0             # multiplies every learning rate (failure family A)
    # Learning rates. Defaults are nanoChat's, pre-multiplied by its batch-size rule
    # sqrt(B / 2**19) = 0.5 for the base batch of 2**17 tokens.
    matrix_lr: float = 0.01
    embedding_lr: float = 0.15
    unembedding_lr: float = 0.004
    scalar_lr: float = 0.25
    weight_decay: float = 0.39        # Muon cautious weight decay (nanoChat's scaling rule applied to the base run)
    # AdamW groups (embeddings, lm_head, scalars; also matrices when matrix_optimizer = adamw)
    adam_eps: float = 1e-10
    adam_beta1: float = 0.0           # 0 = nanoChat's per-group default (0.8, or 0.96 for x0 scalars); else override all
    adam_beta2: float = 0.0           # 0 = nanoChat's per-group default (0.95..0.995); else override all
    adamw_matrix_lr: float = 0.002    # matrix lr when matrix_optimizer = adamw
    adamw_matrix_wd: float = 0.1
    muon_beta2: float = 0.9
    grad_clip: float = 0.0            # global grad-norm clip; 0 = off (nanoChat default)
    z_loss: float = 0.0               # z-loss coefficient on output logsumexp; 0 = off (nanoChat default)


@dataclass
class ScheduleConfig:
    # Training length. Set ONE of these: train_tokens (if > 0) wins and num_steps is derived from it
    # as ceil(train_tokens / data.total_batch_size). Tokens trained = num_steps * data.total_batch_size.
    num_steps: int = 3000
    train_tokens: int = 0
    warmup_steps: int = 40
    warmdown_ratio: float = 0.65
    final_lr_frac: float = 0.05
    weight_decay_schedule: str = "cosine"   # cosine (nanoChat) | constant


@dataclass
class ShockConfig:
    """Data shocks (failure family G): replace some of a batch with corrupted data at given steps."""
    steps: list[int] = field(default_factory=list)
    kind: str = "random"              # random (uniform random tokens) | repeat_token | repeat_seq
    fraction: float = 1.0             # fraction of rows in the batch that are corrupted
    length: int = 1                   # number of consecutive steps each shock lasts


@dataclass
class DataConfig:
    dataset: str = "climbmix"         # a dataset made by scripts/prepare_data.py: its name (a folder in
                                      # $INSTAB_DATA_DIR) or a path to the folder
    subset_tokens: int = 0            # use only the first N tokens of the training split (0 = all of it);
                                      # if a run needs more tokens than this, the data repeats (epochs)
    device_batch_size: int = 32
    total_batch_size: int = 131072    # tokens per optimizer step (2**17)
    seed: int = -1                    # data-order seed; -1 = use the run seed
    shocks: ShockConfig = field(default_factory=ShockConfig)


@dataclass
class TelemetryConfig:
    enabled: bool = True
    every: int = 1                    # collect tensor statistics every N steps (scalars are always every step)
    activations: bool = True          # stats of FP8-quantised inputs / gradients (inside the quantiser)
    params: bool = True               # weights, grads, updates and optimizer state
    residual: bool = True             # residual stream after every block
    attention: bool = True            # max attention logit and entropy (on a subsample of rows)
    attention_rows: int = 1           # batch rows used for attention statistics


@dataclass
class CheckpointConfig:
    every: int = 100
    # Retention, applied when the run ends: keep step 0, every `keep_every` steps, and every
    # checkpoint within `pre_failure_window` steps before a failure. "all" keeps everything.
    retention: str = "failure_window"  # failure_window | all
    keep_every: int = 1000
    pre_failure_window: int = 500
    ring_size: int = 4                # dense in-memory snapshots of the last N steps, dumped on failure; 0 = off
    ring_every: int = 1
    ring_grads: bool = True
    ring_optimizer: bool = True


@dataclass
class FailureConfig:
    """Online failure detection. Only decides when to stop a run; labels are computed offline (instab/labels.py)."""
    divergence_delta: float = 1.5     # stop if EMA loss exceeds its running minimum by this many nats ...
    divergence_patience: int = 200    # ... for this many consecutive steps
    loss_ceiling: float = 0.0         # stop at once if EMA loss exceeds this (0 = ln(vocab_size) + 2)
    post_failure_steps: int = 0       # extra steps to keep training after a stop condition (to see aftermath)
    min_steps: int = 0                # never stop for divergence before this step


@dataclass
class RuntimeConfig:
    device: str = ""                  # cuda | cpu | mps; "" = autodetect
    deterministic: bool = True
    compile: bool = True              # torch.compile the fused kernels (quantiser, stats, optimizer); CUDA only
    attn_backend: str = "auto"        # auto | fa3 | sdpa_flash | sdpa_math | sdpa
    eval_every: int = 250             # validation loss every N steps (-1 = off)
    eval_tokens: int = 2**20
    log_every: int = 10               # console log interval
    max_steps: int = 0                # stop after this many steps without changing the schedule (0 = num_steps);
                                      # a truncated run is "paused" and can be extended later with --resume


@dataclass
class ExperimentConfig:
    """Metadata only. Never a predictor input."""
    family: list[str] = field(default_factory=list)       # e.g. ["A"] or ["A", "C"] for combined runs
    severity: dict[str, Any] = field(default_factory=dict)  # knob -> value, e.g. {"optim.lr_scale": 8}
    sweep: str = ""
    notes: str = ""
    tags: list[str] = field(default_factory=list)


@dataclass
class RunConfig:
    run_id: str = ""
    seed: int = 0                     # model init seed (and data order seed unless data.seed is set)
    runs_dir: str = ""                # "" = $INSTAB_RUNS_DIR or ./runs
    model: ModelConfig = field(default_factory=ModelConfig)
    fp8: FP8Config = field(default_factory=FP8Config)
    optim: OptimConfig = field(default_factory=OptimConfig)
    schedule: ScheduleConfig = field(default_factory=ScheduleConfig)
    data: DataConfig = field(default_factory=DataConfig)
    telemetry: TelemetryConfig = field(default_factory=TelemetryConfig)
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)
    failure: FailureConfig = field(default_factory=FailureConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)

    def __post_init__(self):
        if self.schedule.train_tokens > 0:
            self.schedule.num_steps = -(-self.schedule.train_tokens // self.data.total_batch_size)

    @property
    def data_seed(self) -> int:
        return self.seed if self.data.seed < 0 else self.data.seed


# Sections that do not change the training trajectory. Two configs that differ only here
# describe the same run (used for the trajectory hash and for replay compatibility).
NON_TRAJECTORY_KEYS = {"run_id", "runs_dir", "telemetry", "experiment", "checkpoint", "failure",
                       "runtime.eval_every", "runtime.eval_tokens", "runtime.log_every", "runtime.device",
                       "runtime.max_steps",
                       "data.dataset"}   # the data itself is checked separately (Trainer.load_state_dict)


# ----------------------------------------------------------------------------
# dict <-> dataclass

def to_dict(cfg) -> dict:
    return dataclasses.asdict(cfg)


def _coerce(value: Any, tp: Any, key: str) -> Any:
    origin = typing.get_origin(tp)
    if dataclasses.is_dataclass(tp):
        if not isinstance(value, dict):
            raise TypeError(f"{key}: expected a table, got {value!r}")
        return from_dict(tp, value, prefix=key + ".")
    if origin in (list, tuple):
        (inner,) = typing.get_args(tp)[:1] or (Any,)
        if not isinstance(value, (list, tuple)):
            value = [value]
        return [_coerce(v, inner, key) for v in value]
    if origin is dict:
        kt, vt = typing.get_args(tp)
        return {str(k): _coerce(v, vt, key) for k, v in dict(value).items()}
    if origin in (typing.Union, types.UnionType):
        return value
    if tp is bool:
        if isinstance(value, str):
            if value.lower() in ("true", "1", "yes"):
                return True
            if value.lower() in ("false", "0", "no"):
                return False
            raise ValueError(f"{key}: cannot parse {value!r} as bool")
        return bool(value)
    if tp in (int, float) and isinstance(value, str):
        value = parse_count(value, key)
    if tp is int:
        if isinstance(value, float) and not value.is_integer():
            raise ValueError(f"{key}: expected int, got {value!r}")
        return int(value)
    if tp is float:
        return float(value)
    if tp is str:
        return str(value)
    return value


def flatten(d: dict, prefix: str = "") -> dict:
    """{"optim": {"lr_scale": 1}} -> {"optim.lr_scale": 1} (the CLI override spelling)."""
    out = {}
    for k, v in d.items():
        if isinstance(v, dict) and v and all(isinstance(x, str) for x in v) and k != "severity":
            out.update(flatten(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def from_dict(cls, d: dict, prefix: str = ""):
    hints = typing.get_type_hints(cls)
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = set(d) - names
    if unknown:
        raise KeyError(f"unknown config key(s): {', '.join(prefix + k for k in sorted(unknown))}")
    kwargs = {k: _coerce(v, hints[k], prefix + k) for k, v in d.items()}
    return cls(**kwargs)


_SUFFIX = {"k": 1e3, "m": 1e6, "b": 1e9, "g": 1e9, "t": 1e12}


def parse_count(text: str, key: str = "") -> float:
    """'393M' -> 393e6, '1.5B' -> 1.5e9, '2**17' -> 131072, '1e8' -> 1e8."""
    t = text.strip().replace("_", "").lower()
    try:
        if t and t[-1] in _SUFFIX:
            return float(t[:-1]) * _SUFFIX[t[-1]]
        if "**" in t:
            a, b = t.split("**")
            return float(int(a) ** int(b))
        return float(t)
    except ValueError:
        raise ValueError(f"{key}: cannot parse {text!r} as a number (examples: 3000, 1e8, 100M, 1.5B)") from None


def _parse_value(text: str) -> Any:
    """Parse a CLI override value: Python/TOML-ish literals, falling back to a bare string."""
    lowered = text.strip().lower()
    if lowered in ("true", "false"):
        return lowered == "true"
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return text


def apply_overrides(d: dict, overrides: list[str]) -> dict:
    d = copy.deepcopy(d)
    for ov in overrides:
        if "=" not in ov:
            raise ValueError(f"override must look like key.sub=value, got {ov!r}")
        key, text = ov.split("=", 1)
        parts = key.strip().split(".")
        node = d
        for p in parts[:-1]:
            node = node.setdefault(p, {})
            if not isinstance(node, dict):
                raise KeyError(f"override {key}: {p} is not a table")
        node[parts[-1]] = _parse_value(text)
    return d


def deep_merge(base: dict, upd: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config_dict(path: str | Path) -> dict:
    """Load a TOML or JSON config file. A TOML file may say `inherit = "other.toml"` (relative path)."""
    path = Path(path)
    if path.suffix == ".json":
        return json.loads(path.read_text())
    d = tomllib.loads(path.read_text())
    parent = d.pop("inherit", None)
    if parent:
        d = deep_merge(load_config_dict(path.parent / parent), d)
    return d


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> RunConfig:
    d = load_config_dict(path) if path else {}
    d = apply_overrides(d, overrides or [])
    cfg = from_dict(RunConfig, d)
    validate(cfg)
    return cfg


def save_config(cfg: RunConfig, path: str | Path) -> None:
    Path(path).write_text(json.dumps(to_dict(cfg), indent=2, sort_keys=True))


def config_from_json(path: str | Path) -> RunConfig:
    return from_dict(RunConfig, json.loads(Path(path).read_text()))


def _strip(d: dict, keys: set[str], prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        full = prefix + k
        if full in keys:
            continue
        out[k] = _strip(v, keys, full + ".") if isinstance(v, dict) else v
    return out


def trajectory_hash(cfg: RunConfig) -> str:
    """Hash of everything that affects the training trajectory (not logging, paths or metadata)."""
    d = _strip(to_dict(cfg), NON_TRAJECTORY_KEYS)
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16]


# ----------------------------------------------------------------------------

# ----------------------------------------------------------------------------
# Allowed values of every setting. Used by validate(), printed by `train.py --show-config`,
# and summarised in the README. tests/test_config.py checks every setting has an entry.

class Rule(typing.NamedTuple):
    text: str                          # human-readable description of the allowed values
    ok: typing.Callable[[Any], bool]


def _choice(*opts: str) -> Rule:
    return Rule(" | ".join(opts), lambda v: v in opts)


def _num(lo: float, hi: float | None = None, lo_open: bool = False, hi_open: bool = False, note: str = "") -> Rule:
    if hi is None:
        text = f"{'>' if lo_open else '>='} {lo:g}"
    else:
        text = f"{'(' if lo_open else '['}{lo:g}, {hi:g}{')' if hi_open else ']'}"
    def ok(v):
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return False
        return (v > lo if lo_open else v >= lo) and (hi is None or (v < hi if hi_open else v <= hi))
    return Rule(text + (f" ({note})" if note else ""), ok)


def _int(lo: int, note: str = "") -> Rule:
    r = _num(lo, note=note)
    return Rule("integer " + r.text, lambda v: isinstance(v, int) and r.ok(v))


ANY = Rule("any", lambda v: True)
BOOL = Rule("true | false", lambda v: isinstance(v, bool))
POS = _num(0, lo_open=True)
NONNEG = _num(0)
FRACTION = _num(0, 1)
BETA = Rule("0 (= nanoChat's per-group value) or a number in (0, 1)", lambda v: isinstance(v, (int, float)) and 0 <= v < 1)
LR = _num(0, note="0 freezes those parameters")
BUILTIN_DATASETS = ("climbmix", "fineweb-edu")   # scripts/prepare_data.py --dataset

ALLOWED: dict[str, Rule] = {
    "run_id": Rule("any name without '/'", lambda v: "/" not in v),
    "seed": _int(0),
    "runs_dir": Rule("a directory ('' = $INSTAB_RUNS_DIR or ./runs)", lambda v: True),
    "model.depth": _int(1, "number of transformer blocks"),
    "model.aspect_ratio": _int(1),
    "model.head_dim": Rule("multiple of 16, e.g. 64 or 128", lambda v: isinstance(v, int) and v >= 16 and v % 16 == 0),
    "model.n_kv_head": Rule("0 (= number of heads) or a divisor of the number of heads",
                            lambda v: isinstance(v, int) and v >= 0),
    "model.seq_len": _int(16),
    "model.window_pattern": Rule("letters L (full context) and S (quarter), e.g. L or SSSL",
                                 lambda v: bool(v) and all(c in "SL" for c in v.upper())),
    "model.vocab_size": Rule("0 (= the dataset's vocab) or >= the dataset's vocab", lambda v: isinstance(v, int) and v >= 0),
    "model.mlp": _choice("relu2", "swiglu", "gelu"),
    "model.mlp_hidden_mult": POS,
    "model.qk_norm": BOOL,
    "model.qk_scale": POS,
    "model.logit_softcap": _num(0, note="0 = off"),
    "model.value_embeds": BOOL,
    "model.smear": BOOL,
    "model.backout": BOOL,
    "model.init_scale": POS,
    "model.embed_init_std": POS,
    "model.lm_head_init_std": NONNEG,
    "model.zero_init_proj": BOOL,
    "model.proj_init_scale": NONNEG,
    "fp8.enabled": BOOL,
    "fp8.backend": Rule("emulated | scaled_mm (needs an Ada/Hopper/Blackwell GPU; tensor or row granularity)",
                        lambda v: v in ("emulated", "scaled_mm")),
    "fp8.fwd_format": _choice("e4m3", "e5m2"),
    "fp8.bwd_format": _choice("e4m3", "e5m2"),
    "fp8.scaling": Rule("current | delayed (delayed needs granularity = tensor)", lambda v: v in ("current", "delayed")),
    "fp8.amax_history_len": _int(1),
    "fp8.amax_compute": _choice("max", "most_recent"),
    "fp8.granularity": _choice("tensor", "row", "block"),
    "fp8.block_size": Rule("a divisor of the layer widths, e.g. 16, 32, 64, 128",
                           lambda v: isinstance(v, int) and v >= 1),
    "fp8.pow2_scales": BOOL,
    "fp8.margin": Rule("any integer (negative = deliberately saturate the largest values)", lambda v: isinstance(v, int)),
    "fp8.include": Rule("list of module-name patterns, e.g. \"transformer.h.*.mlp.c_*\" or \"lm_head\"",
                        lambda v: isinstance(v, list)),
    "fp8.exclude": Rule("list of module-name patterns", lambda v: isinstance(v, list)),
    "fp8.fast_accum": BOOL,
    "optim.matrix_optimizer": _choice("muon", "adamw"),
    "optim.lr_scale": POS,
    "optim.matrix_lr": LR,
    "optim.embedding_lr": LR,
    "optim.unembedding_lr": LR,
    "optim.scalar_lr": LR,
    "optim.weight_decay": NONNEG,
    "optim.adam_eps": POS,
    "optim.adam_beta1": BETA,
    "optim.adam_beta2": BETA,
    "optim.adamw_matrix_lr": LR,
    "optim.adamw_matrix_wd": NONNEG,
    "optim.muon_beta2": _num(0, 1, hi_open=True),
    "optim.grad_clip": _num(0, note="0 = off"),
    "optim.z_loss": _num(0, note="0 = off"),
    "schedule.num_steps": _int(1),
    "schedule.train_tokens": _int(0, "0 = use num_steps; e.g. 100M"),
    "schedule.warmup_steps": _int(0),
    "schedule.warmdown_ratio": FRACTION,
    "schedule.final_lr_frac": FRACTION,
    "schedule.weight_decay_schedule": _choice("cosine", "constant"),
    "data.dataset": Rule(" | ".join(BUILTIN_DATASETS) + " | the --name of a dataset you prepared | a path",
                         lambda v: isinstance(v, str) and v != ""),
    "data.subset_tokens": _int(0, "0 = all; otherwise at least device_batch_size x seq_len"),
    "data.device_batch_size": _int(1),
    "data.total_batch_size": Rule("a multiple of device_batch_size x seq_len (32 x 1024 = 32768 by default)",
                                  lambda v: isinstance(v, int) and v >= 1),
    "data.seed": Rule("-1 (= the run seed) or integer >= 0", lambda v: isinstance(v, int) and v >= -1),
    "data.shocks.steps": Rule("list of step numbers, e.g. [1500]",
                              lambda v: isinstance(v, list) and all(isinstance(x, int) and x >= 0 for x in v)),
    "data.shocks.kind": _choice("random", "repeat_token", "repeat_seq"),
    "data.shocks.fraction": FRACTION,
    "data.shocks.length": _int(1),
    "telemetry.enabled": BOOL,
    "telemetry.every": _int(1),
    "telemetry.activations": BOOL,
    "telemetry.params": BOOL,
    "telemetry.residual": BOOL,
    "telemetry.attention": BOOL,
    "telemetry.attention_rows": _int(1, "at most device_batch_size"),
    "checkpoint.every": _int(1),
    "checkpoint.retention": _choice("failure_window", "all"),
    "checkpoint.keep_every": _int(0),
    "checkpoint.pre_failure_window": _int(0),
    "checkpoint.ring_size": _int(0, "0 = off"),
    "checkpoint.ring_every": _int(1),
    "checkpoint.ring_grads": BOOL,
    "checkpoint.ring_optimizer": BOOL,
    "failure.divergence_delta": POS,
    "failure.divergence_patience": _int(1),
    "failure.loss_ceiling": _num(0, note="0 = ln(vocab) + 2"),
    "failure.post_failure_steps": _int(0),
    "failure.min_steps": _int(0),
    "runtime.device": Rule("'' (auto) | cuda | cpu | mps", lambda v: v in ("", "cuda", "cpu", "mps")),
    "runtime.deterministic": BOOL,
    "runtime.compile": BOOL,
    "runtime.attn_backend": _choice("auto", "fa3", "sdpa_flash", "sdpa_math", "sdpa"),
    "runtime.eval_every": Rule("-1 (off) or integer >= 1", lambda v: isinstance(v, int) and (v == -1 or v >= 1)),
    "runtime.eval_tokens": _int(1),
    "runtime.log_every": _int(1),
    "runtime.max_steps": _int(0, "0 = off"),
    "experiment.family": Rule("list of family letters A-G", lambda v: isinstance(v, list)),
    "experiment.severity": Rule("table of setting -> value", lambda v: isinstance(v, dict)),
    "experiment.sweep": ANY,
    "experiment.notes": ANY,
    "experiment.tags": Rule("list of strings", lambda v: isinstance(v, list)),
}


def validate(cfg: RunConfig) -> None:
    """Raise ValueError listing every setting with a value outside its allowed range."""
    errors = []
    for key, value in flatten(to_dict(cfg)).items():
        rule = ALLOWED.get(key)
        if rule is not None and not rule.ok(value):
            errors.append(f"{key} = {value!r}: allowed values are {rule.text}")
    m, f, d = cfg.model, cfg.fp8, cfg.data
    if f.scaling == "delayed" and f.granularity != "tensor":
        errors.append("fp8.scaling = 'delayed' needs fp8.granularity = 'tensor'")
    if f.backend == "scaled_mm" and f.granularity not in ("tensor", "row"):
        errors.append("fp8.backend = 'scaled_mm' supports fp8.granularity = 'tensor' or 'row' only")
    if m.head_dim >= 16 and m.depth >= 1 and m.aspect_ratio >= 1:
        n_head = -(-m.depth * m.aspect_ratio // m.head_dim)
        if m.n_kv_head and n_head % m.n_kv_head:
            errors.append(f"model.n_kv_head = {m.n_kv_head} must divide the number of heads ({n_head})")
    rows = d.device_batch_size * m.seq_len
    if rows > 0 and d.total_batch_size % rows:
        errors.append(f"data.total_batch_size = {d.total_batch_size} must be a multiple of data.device_batch_size x "
                      f"model.seq_len = {rows}")
    if 0 < d.subset_tokens <= rows:
        errors.append(f"data.subset_tokens = {d.subset_tokens} must be 0 or more than device_batch_size x seq_len = {rows}")
    if cfg.telemetry.attention_rows > d.device_batch_size:
        errors.append("telemetry.attention_rows must be at most data.device_batch_size")
    if errors:
        raise ValueError("invalid settings:\n  " + "\n  ".join(errors))
