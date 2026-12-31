# The dataset

Every training run writes one self-contained **run directory**. `analysis/label_runs.py` labels a set of run directories and builds the **run-level tables** from them. Classifier features come from each run's Parquet telemetry; labels and targets come from the labels.

## Run directory

```text
runs/<sweep>/<run_id>/
  config.json        full resolved RunConfig: re-run with python scripts/train.py --config-json
  env.json           argv, hostname, python/torch/CUDA/cuDNN versions, GPU, git commit, installed package versions, data meta, param counts
  git.diff           uncommitted changes at launch (so a run from a dirty tree is reproducible)
  status.json        state: running | paused | completed | stopped | crashed; stop_reason, stop_step, step, tokens, total_time_s
  events.jsonl       start / resume / stop_condition / dense_dump / completed / paused / stopped / crash (with traceback) / retention
  train.log
  stdout.log         console output, when the run was launched by the sweep runner
  env_resume_SSSSSS.json, git_resume_SSSSSS.diff   the same as env.json / git.diff, for each resume
  stats/
    scalars_SSSSSS_EEEEEE.parquet   one row per step
    tensors_SSSSSS_EEEEEE.parquet   one row per (step, tensor, kind)
  checkpoints/ckpt_SSSSSS.pt        full state (after retention, see BUDGET.md)
  dense/dense_SSSSSS.pt             ring buffer: full weights/grads/opt state for the last steps before a NaN
  dense/replay/dense_SSSSSS.pt      the same for any window, written by scripts/replay.py --dump-dense
  labels.json                       written by analysis/label_runs.py (offline; safe to delete and rebuild)
```

Each stats part covers the steps between two checkpoints and is written atomically (`.tmp` + rename). Read them with `instab.telemetry.load_scalars(run_dir)` / `load_tensor_stats(run_dir)`, or `analysis.dataset.load_stats(run_dir)`, which concatenate the parts and handle resumed runs.

Full snapshots (checkpoints and both kinds of dense file) are read with `analysis.snapshots`: `find_snapshots(run_dir)` lists them by the step whose start they record (`ckpt_S.pt` holds the state before step S, `dense_T.pt` the state after step T, i.e. before T + 1), and `load_params(snapshot)` loads the weights of one.

### `scalars_*.parquet` (index: `step`)

| Column | Meaning |
| --- | --- |
| `loss`, `loss_max_micro` | training loss (mean and max over micro-steps) |
| `smooth_loss` | the online monitor's EMA loss |
| `val_loss` | every `runtime.eval_every` steps (always bf16, FP8 disabled), else NaN |
| `grad_norm`, `param_norm`, `update_norm`, `update_ratio` | global norms; `update_ratio = update_norm / param_norm` |
| `nonfinite_grads`, `nonfinite_params` | count of parameters whose grad / value contains a non-finite element |
| `logits_absmax`, `logits_rms` | output logits (before softcap) |
| `z_max`, `z_mean` | logsumexp of the output logits (what z-loss penalises) |
| `lr_mult`, `lr_matrix`, `muon_momentum`, `wd_mult` | schedule state |
| `dt`, `tokens` | step wall time (s), cumulative tokens |

### `tensors_*.parquet` (long format)

| Column | Type | Meaning |
| --- | --- | --- |
| `step` | int | optimizer step |
| `idx` | int16 | row id, in **execution order** within a step (forward, then backward, then optimizer) |
| `name` | dict | e.g. `transformer.h.3.attn.c_q` (an FP8 layer), `transformer.h.3.attn.c_q.weight` (its parameter), `attn.3` / `resid.3` (attention scores / residual stream of block 3), `lm_head.weight`. Where each one sits in the model: [MODEL.md](MODEL.md) |
| `kind` | dict | `act_in`, `w_q`, `grad_out`, `resid`, `attn`, `weight`, `grad`, `update`, `opt_m`, `opt_v` |
| `layer` | int16 | block index, -1 if not in a block |
| `module` | dict | layer-independent name, e.g. `attn.c_q`, `mlp.c_fc`, `resid`, `value_embeds`, `lm_head` |
| 12 stats | float32 | see below; NaN where a statistic does not apply |

| Stat | Meaning |
| --- | --- |
| `rms`, `absmax`, `mean` | of the tensor's values |
| `kurt` | kurtosis E[x⁴]/E[x²]² (3 for a Gaussian; large = outliers) |
| `nonfinite` | count of NaN/Inf elements (summed over micro-steps); for the parameter kinds, 1 if the tensor has any |
| `chan_ratio` | max per-channel RMS / overall RMS (outlier features; 1 = no outlier channel) |
| `scale` | FP8 scale used (geometric mean for row/block granularity) |
| `amax_used` | the amax the scale was computed from (= absmax for current scaling; history for delayed) |
| `sat_frac` | fraction of elements clipped at the FP8 max |
| `underflow_frac` | fraction of non-zero elements that rounded to zero |
| `qerr` | relative quantisation error ‖q(x) − x‖ / ‖x‖ |
| `entropy` | attention entropy (attention rows only) |

There are 475 rows per step at depth 8 (see [ARCHITECTURE.md](ARCHITECTURE.md#telemetry)). Not every kind has every statistic: the FP8 statistics (`scale`, `amax_used`, `sat_frac`, `underflow_frac`, `qerr`) only exist for `act_in`/`w_q`/`grad_out`, and are NaN in bf16 runs.

## Labels (`labels.json`, one per run)

`analysis/labels.py` produces these offline from the scalars and tensor stats. Thresholds live in `LabelConfig`; the values used are saved with every label set.

| Field | Meaning |
| --- | --- |
| `outcome` | `healthy`, `nan_inf`, `diverged`, `unrecovered_spike`, `crashed` (infrastructure, *not* instability), `incomplete` (paused or still running) |
| `failed` | `outcome in {nan_inf, diverged, unrecovered_spike}` |
| `failure_mode` | `sudden_nan`, `spike_then_nan`, `divergence_then_nan`, `divergence`, `unrecovered_spike` |
| `t_fail` | **onset** of the failure: the step at which the precursor event began (the spike or divergence start), or the NaN step for a sudden NaN. This is the prediction target |
| `t_nan`, `t_div`, `first_spike` | times of the individual events |
| `events` | all `loss_spike` / `divergence` / `nan_inf` events: start, peak, end, magnitude (nats), z-score, recovered |
| `nan` | where it first went non-finite: step, loss/grad/param flags, and `first_tensor` = the lowest-`idx` non-finite row at that step (name, kind, layer, module, `phase` ∈ forward/backward/optimizer) |
| `mechanisms` | precursor-window scores per known mechanism (see below) |
| `first_anomalies` | the earliest (tensor, stat) series to leave their robust range before `t_fail`, with lead time |
| `family`, `severity` | **copied from the config for analysis only — never features** |

**Definitions** (defaults in brackets):

- **Loss spike.** The loss exceeds a trailing robust baseline (median ± k·MAD over [50] steps) by more than max(k=[6]·σ, [0.3] nats). It counts as *recovered* if the median-filtered loss gets back within max(2σ, [0.1] nats) of the baseline within [300] steps. Spikes in the first [100] steps are ignored.
- **Divergence.** The median-filtered loss ([21] steps) stays more than [1.0] nat above its running minimum until the end of the run, for at least [100] steps. With `--reference`, it is also measured against the median curve of the healthy runs, which catches runs that never learn.
- **NaN localisation.** Within a step, telemetry rows are recorded in execution order, so the lowest-`idx` non-finite row is the first tensor to overflow. `nonfinite` counts are exact; when the dense ring buffer exists, `dense/` holds the full tensors from just before.

**Mechanism scores.** Each score compares the precursor window [t_fail − 200, t_fail] with the baseline window before it. For each tensor the score is the max over the precursor window divided by the median over the baseline; the reported score is the largest over tensors, together with *where* (tensor:kind). Two exceptions: `attn_entropy_collapse` uses the min over the window and reports the smallest ratio, and `fp8_saturation` / `fp8_underflow` report the largest fraction in the window itself (with the baseline's max alongside).

| Score | Mechanism |
| --- | --- |
| `attn_logit_growth`, `attn_entropy_collapse` | attention logit growth, as in Dehghani et al. |
| `fp8_saturation`, `fp8_underflow`, `fp8_qerr_growth` | FP8 range / precision loss |
| `activation_outliers`, `outlier_channels`, `residual_growth` | outlier features / massive activations |
| `weight_growth`, `update_spike`, `grad_spike` | optimizer instability |
| `grad_norm_ratio`, `update_ratio_ratio`, `param_norm_ratio`, `output_logit_ratio`, `z_max_ratio` | global versions of the above |

**Per-step targets.** `labels.per_step_targets(scalars, labels)` returns, for each step:

- `steps_to_fail`: inf for healthy runs, and NaN after the onset, so those steps are excluded from training;
- `in_spike`.

"Fails within n steps" at step t is `steps_to_fail <= n`.

## Run-level tables (`python analysis/label_runs.py ROOTS --out DIR`)

| File | Rows | Content |
| --- | --- | --- |
| `runs.parquet` | one per run | all label fields above, flattened (`nan_first_tensor`, `nan_phase`, `first_anomaly`, ...), plus `cfg.*` (every config key, flattened), `sweep`, `run_dir`, `gpu` (the GPU type that trained it, from `env.json`) |
| `events.parquet` | one per event | `run_id` + Event fields |
| `mechanisms.parquet` | one per (run, mechanism) | `run_id`, `mechanism`, `score`, `where` |
| `label_config.json` | – | the `LabelConfig` used, so label sets are reproducible |

## Leakage rules

The aim is to predict failure from **telemetry**, not from knowing which knob we turned. When building features:

1. Use only `stats/scalars_*` and `stats/tensors_*` up to and including step t. Never use anything after t, smoothed values centred on t, or `val_loss` from a future eval.
2. **Never** use `family`, `severity`, `sweep`, `gpu`, run IDs or `cfg.*` columns as features. (`gpu` says which GPU type trained the run, L4 or A10G, so you can check that results do not depend on it and replay the run on the same type.) `cfg.*` contains the severity knobs directly (e.g. `cfg.optim.lr_scale`). They are in `runs.parquet` for splitting and analysis only.
3. Schedule scalars (`lr_mult`, `lr_matrix`, `muon_momentum`, `wd_mult`) are legitimate online signals: a real trainer knows its own learning rate. But `lr_matrix` encodes `lr_scale`, so check that the classifier is not simply learning "high LR ⇒ fail". Report results with and without these features.
4. Split train/test **by run**, never by step, and preferably by (family, severity) group as well: hold out whole groups to test transfer. Seeds of the same config are near-duplicates.
5. `crashed` runs are infrastructure failures. Exclude them; don't label them as healthy.
6. Recovered spikes are a useful hard-negative class: something went wrong but the run survived.
7. A snapshot metric over an interval [a, b], such as update coherence, describes the run up to step b. Use it as a feature only at steps t ≥ b, and remember that a live monitor would only have the snapshots it chose to keep.
