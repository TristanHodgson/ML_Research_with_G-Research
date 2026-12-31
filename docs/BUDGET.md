# Compute and storage budget

Total GPU budget: **about £1000** (first set at £300). Everything below marked *(estimate)* has not been measured yet. The first job on a new GPU type is to replace the estimates with measurements:

```bash
python scripts/check_determinism.py --price-per-hour <£/h>
```

This prints the measured step time, the £ cost per 3000-step run and the run count the budget allows.

## Measured facts (CPU, real config)

| Quantity | Value |
| --- | --- |
| Parameters (d8, 8k vocab) | 50.3M total: 25.2M in blocks (all FP8), 16.8M value embeddings, 4.2M token embedding, 4.2M lm_head |
| FP8 linear layers | 48 (6 per block) |
| Training FLOPs per token | 226M (6N + attention) |
| Tokens per run | 3000 steps × 131,072 = 393M (about 13 tokens per matmul parameter, close to nanoChat's 12) |
| Checkpoint size | 153 MB at step 0, 361 MB with optimizer state |
| Telemetry rows per step | 475 × 12 float32 stats |

## Measured on a GPU

| Run | GPU | Step time | Per 3000-step run |
| --- | --- | --- | --- |
| `first-base` (`configs/base.toml` unchanged: compile, deterministic kernels, full telemetry) | A10G 24 GB (AWS g5.xlarge) | 2.94 s median, about 45k tokens/s (≈ 10 TFLOP/s) | **2.5 GPU-hours, about £2 at £0.8/h** |

At that cost £1000 covers **about 400–500 runs in total**, pilot included. One run uses a small part of a 24 GB GPU, so measure whether two at once (`--per-gpu 2`) raise throughput. Replay determinism on a GPU is still unverified.

## Compute *(estimate)*

FLOPs per run ≈ 226M × 393M ≈ **8.9 × 10¹⁶**. The model is small, emulated FP8 adds extra elementwise passes, deterministic kernels are slower, and telemetry costs something too. So expect low utilisation: about 100–250 TFLOP/s on an H100, i.e. **about 6–15 minutes per run** on one H100. A model this small usually leaves the GPU underused, so run 2–3 runs per GPU (`--per-gpu`) and measure the throughput.

| GPU (on-demand, late 2026, varies by provider) | ≈ £/h | ≈ runs per £100 *(estimate)* |
| --- | --- | --- |
| H100 80GB | 1.6–2.5 | 250–500 |
| A100 80GB | 0.8–1.3 | 200–400 |
| RTX 4090 24GB (community clouds) | 0.3–0.5 | 150–400 (may need `data.device_batch_size=16`) |
| A10G 24GB (AWS g5.xlarge) | ≈ 0.8–1.0 | **40–50 (measured, one run at a time)** |
| L4 24GB (AWS g6.xlarge, used in the README's walkthrough) | ≈ 0.8 | not measured yet |

Emulated FP8 runs on any recent GPU, including the A100 (see [DECISIONS.md](DECISIONS.md)). Only the `scaled_mm` cross-check needs FP8 hardware (Ada/Hopper/Blackwell). **Pick the GPU type by measured £ per run, then keep it for the whole project.** Bitwise replay only holds on the same GPU type and software stack.

### Suggested split of £1000

Costed at the measured A10G price of about £2–2.5 per 3000-step run. A GPU that is cheaper per run, or two runs per GPU, buys more runs for the same money.

| Stage | Runs | £ *(estimate)* |
| --- | --- | --- |
| Setup + determinism check + `scaled_mm` cross-check on the chosen GPU | – | 20 |
| Pilot (`pilot_lr` 14 + `pilot_fp8` 24 + `pilot_arch` 34 runs; D runs 3× longer) | ~80 run-equivalents | 160–200 |
| Main dataset, in the bands the pilot finds | 250–300 | 550–650 |
| Replays for dense data and snapshot analysis, bf16 twins, a second model size (RQ3) | – | 80–100 |
| Reserve | – | 50–100 |

`python scripts/batch.py plan configs/batches/pilot.toml` prints the estimate for the whole pilot: 72 runs, 228k steps, about 190 GPU-hours and **about £150** at the measured A10G step time, on 15 machines of 5 runs each (about 13 h per machine). Each machine adds about 0.3 h of setup; the determinism check adds about 0.5 h once per GPU type and commit. Spot instances cost less, and a reclaimed machine only loses the run it was training (README section 6).

Spend in this order and re-plan after the pilot. If the pilot shows no usable "fails after a healthy stretch" band for a family, drop the family (PLAN.md Phase 0).

## Storage

| Item | Size |
| --- | --- |
| Telemetry, 3000-step run | 475 rows × 12 × 4 B ≈ 23 KB/step raw → ~70 MB raw, **~30–50 MB zstd** *(estimate)* |
| Checkpoints *during* a run (local disk) | 30 × 361 MB ≈ **11 GB per run** until retention runs at the end |
| Checkpoints kept, healthy run (`keep_every = 1000`) | steps 0, 1000, 2000, 3000 ≈ 1.2 GB |
| Checkpoints kept, failed run | the above + about 6 in the 500-step pre-failure window ≈ 2.5–3 GB |
| Dense ring dump (failed runs only) | 4 steps × (weights + grads + optimizer state) ≈ 3 GB |
| Pinned host RAM for the ring buffer | about 3 GB per concurrent run |
| Training data (1B tokens, uint16) | 2 GB |

For 600 runs with about 40% failing, expect **about 1.5–2 TB** of checkpoints, against **about 30 GB of telemetry**. Telemetry is the dataset; checkpoints make replay cheaper and are what snapshot metrics (`analysis/plot_updates.py`) read. Every run is deterministic from step 0, so any state can be rebuilt by replaying.

- Size local disk for (runs in flight × 11 GB) + data + the runs not yet synced: at least 200 GB for 4 runs at once.
- Batches (`scripts/aws_batch.sh`) upload each run with its snapshots as soon as it ends and then delete the local snapshots, so a machine needs only about 30 GB free whatever `runs_per_machine` is.
- Sync `runs/` to S3 as runs finish (`aws s3 sync runs s3://$BUCKET/runs --exclude '*/checkpoints/*' --exclude '*/dense/*'` for the cheap copy; checkpoints separately, as in the README).
- If storage gets tight, set `checkpoint.keep_every = 0` for the main sweep. That keeps only step 0, the last checkpoint and the pre-failure window, so a healthy run takes 0.5 GB. The cost is a longer replay (from step 0) when dense data is needed outside the window.
- Never delete `stats/`, `config.json`, `status.json` or `events.jsonl`.
