# Architecture

This document covers how the code produces a labelled dataset of FP8 training runs. The output itself is described in [DATASET.md](DATASET.md).

The code has two halves that meet only at the run directory. **Training** (`instab/`, with the CLIs in `scripts/` and the settings in `configs/`) writes it; **analysis** (`analysis/`) only reads it, so work on the analysis never needs changes to training.

```text
TRAINING  instab/ + scripts/ + configs/                               the run directory
configs/*.toml ──► config.py ──► trainer.py ─┬─► stats/*.parquet       (telemetry.py)
                                 │           ├─► checkpoints/*.pt      (checkpoint.py)
   data.py ──── batch(step) ─────┤           ├─► dense/*.pt            (ring buffer, on failure)
   model.py + fp8.py + optim.py ─┘           └─► status.json, events.jsonl, train.log
   replay.py ◄── any checkpoint ─────────────────► dense/replay/*.pt     (any window, on request)
   sweep.py: spec.toml ─► many run configs ─► restart-safe GPU queue ─► scripts/train.py
   batch.py: batch.toml ─► claims runs in S3 ─► sweep runs on this machine ─► uploads ─► shutdown

ANALYSIS  analysis/                                                    reads the run directory
   labels.py ──► labels.json            dataset.py ──► runs / events / mechanisms .parquet
   plot_run.py ──► telemetry plots      snapshots.py + plot_updates.py ──► update coherence
```

## Design principles

1. **A run is a pure function of its config.** The model init, every batch and every data shock are keyed on `(seed, step, micro_step)`. Together with deterministic kernels, this lets us replay any stretch of a run from a checkpoint bitwise-exactly. We can then go back and collect dense data (full tensors, extra hooks) around a failure we only noticed afterwards. `trajectory_hash(cfg)` names the config keys that affect numerics; a checkpoint refuses to load into a trainer whose hash differs.
2. **Record raw facts online, label offline.** The trainer only decides *when to stop* a run (`FailureMonitor`). Spike, divergence and NaN labels, `t_fail` and mechanism scores are all computed afterwards by `analysis/labels.py` from the Parquet files. Labelling rules can therefore change without re-running anything.
3. **Never give the classifier the answer.** The failure family and severity are stored in `config.json` under `experiment` and copied into `runs.parquet`. They are excluded from `trajectory_hash`, and they must never be used as features (see [DATASET.md](DATASET.md#leakage-rules)).
4. **One host sync per step.** All telemetry is reduced on device into an `[n_tensors, 12]` tensor and copied to the host in one transfer, together with the step's scalars. Telemetry overhead is mostly the extra elementwise passes, not synchronisation.

## Modules

Training, in `instab/`:

| Module | Role |
| --- | --- |
| `config.py` | Dataclass config tree. TOML with `inherit = "base.toml"`, dotted CLI overrides (`optim.lr_scale=2`), unknown keys are errors. `trajectory_hash`, `validate`. |
| `model.py` | nanoChat GPT (rotary, QK-norm, relu², value embeddings, smear, backout, logit softcap), plus switches used by the failure families and telemetry taps. Explained from scratch, with a diagram, in [MODEL.md](MODEL.md). |
| `fp8.py` | `FP8Linear` and `convert_to_fp8`. Every quantisation also computes its telemetry vector in the same pass. |
| `attention.py` | Causal attention backend selection (FA3 / SDPA flash / SDPA math), plus attention-logit statistics on a subsample of rows. |
| `optim.py` | nanoChat's Muon + AdamW, single rank. Exposes optimizer state to telemetry. |
| `data.py` | Memory-mapped token file, deterministic `batch(step, micro)`, data shocks, synthetic data. |
| `tokenizer.py` | rustbpe training + tiktoken encoding (nanoChat's tokenizer, same special tokens). |
| `telemetry.py` | Statistic definitions (`STAT_COLS`, `KINDS`), the per-step collector and the Parquet writer/reader. |
| `checkpoint.py` | Save/load, retention, fingerprints (per-tensor digests for replay checks), the dense ring buffer. |
| `trainer.py` | Training loop, LR/momentum/WD schedules, online stop conditions, resume, hooks. |
| `replay.py` | Re-run `[start, end)` from the nearest checkpoint, verify against the record, attach hooks. |
| `sweep.py` | Expand a sweep spec into configs, run them as a restart-safe subprocess queue. |
| `batch.py` | One machine's share of a batch: claim runs in S3 (conditional writes), train them, upload each run, report progress. Driven by `scripts/aws_batch.sh` (D16). |
| `common.py` | Paths, logging, determinism switches, the compile switch shared by the FP8 quantiser and the optimizer (`set_compile`, `maybe_compiled`), environment capture, atomic writes. |

Analysis, in `analysis/` (details in [ANALYSIS.md](ANALYSIS.md#11-writing-your-own-analysis)):

| Module | Role |
| --- | --- |
| `labels.py` | Offline labels per run (`labels.json`) and per-step prediction targets. |
| `dataset.py` | Label many runs and assemble the run-level tables. |
| `snapshots.py` | Find and load full snapshots (checkpoints, dense dumps) on one step convention; update coherence. |
| `common.py` | Settings (`settings.toml`), fetching runs from S3, figure helpers. |
| `label_runs.py`, `plot_run.py`, `plot_updates.py` | The command-line tools. |

## FP8

`convert_to_fp8` swaps the `nn.Linear`s matched by `fp8.include` (by default all attention and MLP projections in every block: 48 layers at depth 8) for `FP8Linear`. The embeddings, value embeddings and `lm_head` stay in bf16, as in nanoChat. Family B has a group that puts `lm_head` into FP8 as well.

Each FP8 matmul quantises both operands along the contraction dimension (`mm_nt(A, B) = A @ Bᵀ`):

| Role (telemetry `kind`) | Tensor | Format (default) |
| --- | --- | --- |
| `act_in` | input activations X | `fwd_format` (E4M3) |
| `w_q` | weight W | `fwd_format` (E4M3) |
| `grad_out` | output gradient G | `bwd_format` (E5M2) |

The **recipe** is set by `[fp8]`:

- **Scaling.** `current` takes the scale from this call's amax. `delayed` takes it from an amax history, as in Transformer Engine (tensor granularity only); the history is bootstrapped on first use and stored as buffers, so it is checkpointed and replayed.
- **Granularity.** One scale per `tensor`, per `row`, or per `block` of 32 elements, MX-style.
- **Scale rounding.** `pow2_scales` rounds each scale down to a power of two.
- **Margin.** A negative margin over-scales on purpose, so the largest values saturate.

**Backends.** The default, `emulated`, really rounds values to `torch.float8_*` (with saturation), dequantises, and multiplies in bf16 (pow2 scales, exact) or fp32/TF32. This matches a hardware FP8 GEMM with fp32 accumulation up to summation order, supports every recipe, and runs on CPU for tests. `scaled_mm` uses the hardware path (tensor/row scaling only); `tests/test_fp8.py::test_scaled_mm_matches_emulated` cross-checks the two on a GPU. We emulate because the project studies *numerics*, not speed, and emulation lets every recipe produce the same telemetry. See [DECISIONS.md](DECISIONS.md).

## Telemetry

Every step (or every `telemetry.every` steps), the trainer records a 12-number vector, `STAT_COLS`, for each `(tensor name, kind)` pair:

`rms, absmax, mean, kurt, nonfinite, chan_ratio, scale, amax_used, sat_frac, underflow_frac, qerr, entropy`

Not every statistic applies to every kind; those that don't are NaN. For example, `scale` and `sat_frac` exist only for FP8 quantiser inputs, and `entropy` only for attention. Statistics are reduced across the micro-steps of one optimizer step: absmax, chan_ratio and amax_used take the max, nonfinite is summed, and the rest are averaged.

At depth 8 this gives 475 rows per step:

| Kinds | Rows per step | Comes from |
| --- | --- | --- |
| `act_in`, `w_q`, `grad_out` | 48 each | inside the FP8 quantiser (the exact values that get rounded) |
| `resid`, `attn` | 8 each | the residual stream after each block, and attention logits |
| `weight`, `grad`, `update`, `opt_m`, `opt_v` | 63 each | every parameter, its gradient, the applied update and the optimizer state (via `_foreach_norm`) |

Per-step scalars (loss, grad norm, update ratio, logit stats, LR multipliers, time, ...) are written alongside. Both are buffered on the host and flushed to Parquet at each checkpoint, so `stats/` always matches the latest checkpoint. On resume, rows past the checkpoint are truncated first.

## Checkpoints, ring buffer and replay

- **Checkpoints.** A full checkpoint is saved every `checkpoint.every = 100` steps: model, optimizer, FP8 amax histories and trainer state. No RNG state is needed because batches are step-indexed. A checkpoint is about 361 MB with optimizer state. When a run really ends (not when it pauses), retention keeps step 0, the last checkpoint, multiples of `keep_every` and everything within `pre_failure_window` steps before an *online* stop ([BUDGET.md](BUDGET.md)). Failures found only offline (e.g. a divergence the monitor did not stop on) may therefore need a replay of up to `keep_every` steps to get dense data.
- **Ring buffer.** The ring buffer keeps the last `ring_size` steps of full weights, grads and optimizer state in pinned host memory, copied on a side CUDA stream. It is dumped to `dense/` only when a run goes non-finite. This captures the exact state just before a NaN, which a 100-step checkpoint cadence would miss.
- **Replay.** `replay.replay(run_dir, start, end, hooks=...)` loads the nearest checkpoint ≤ `start` and retrains to `end`. It then compares the losses, every telemetry statistic and checkpoint fingerprints against the recorded run. Hooks (`step_start`, `micro_start`, `before_optimizer`, `after_optimizer`) can capture anything; `dense_dump_hook` saves full tensors. Replay is bitwise-exact on CPU in the tests, and `scripts/check_determinism.py` checks it on the GPU.

## Online stop conditions (`FailureMonitor`)

A run stops when:

- any gradient or parameter is non-finite (dense dump first);
- the EMA loss exceeds `loss_ceiling` (default ln V + 2, i.e. worse than uniform guessing);
- the EMA loss stays `divergence_delta` nats above its running minimum for `divergence_patience` steps.

`post_failure_steps` keeps training for a while after a stop condition, to record what happens next. These conditions only exist to save GPU time. The *labels* come from `analysis/labels.py`, which uses its own, more careful rules.

## Sweeps

A sweep spec (`configs/sweeps/*.toml`) has a `name`, `seeds`, shared `[overrides]` and `[[group]]`s. Each group has an `id`, a `family`, its own `overrides` and a `grid`. `expand` produces one config per (group × grid point × seed), with run IDs like `A-2-s0`, and records `experiment.family`/`severity`/`sweep`. `sweep run` launches `scripts/train.py` subprocesses, several per GPU. It restarts safely: finished runs are skipped, interrupted runs resume from their last checkpoint, crashed runs are retried up to `--retry` times, and `--max-hours` stops launching new runs once the budget is spent.

## Extending

- **New statistic.** Add a column to `STAT_COLS` and compute it in `act_stats`/`foreach_stats`/`_quantize_impl`. Old Parquet files simply lack the column, and `load_tensor_stats` handles that.
- **New failure knob.** Add a config field with a default that preserves current behaviour. Make sure it affects `trajectory_hash` (it does unless listed in `NON_TRAJECTORY_KEYS`), and add a replay test variant in `tests/test_train_replay.py`.
- **New label.** Change `analysis/labels.py` and re-run `analysis/label_runs.py`; no retraining is needed.
- **New snapshot metric.** Follow `update_coherence` in `analysis/snapshots.py`; snapshots already exist for every run, and `scripts/replay.py --dump-dense` makes more.
