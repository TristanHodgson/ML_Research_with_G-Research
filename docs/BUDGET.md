# Compute and storage budget

Total GPU budget: **about £300**. Everything below marked *(estimate)* has not been measured on a GPU yet. The first job on a rented GPU is to replace the estimates with measurements:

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

## Compute *(estimate)*

FLOPs per run ≈ 226M × 393M ≈ **8.9 × 10¹⁶**. The model is small, emulated FP8 adds extra elementwise passes, deterministic kernels are slower, and telemetry costs something too. So expect low utilisation: about 100–250 TFLOP/s on an H100, i.e. **about 6–15 minutes per run** on one H100. A model this small usually leaves the GPU underused, so run 2–3 runs per GPU (`--per-gpu`) and measure the throughput.

| GPU (on-demand, late 2026, varies by provider) | ≈ £/h | ≈ runs per £100 *(estimate)* |
| --- | --- | --- |
| H100 80GB | 1.6–2.5 | 250–500 |
| A100 80GB | 0.8–1.3 | 200–400 |
| RTX 4090 24GB (community clouds) | 0.3–0.5 | 150–400 (may need `data.device_batch_size=16`) |

Emulated FP8 runs on any recent GPU, including the A100 (see [DECISIONS.md](DECISIONS.md)). Only the `scaled_mm` cross-check needs FP8 hardware (Ada/Hopper/Blackwell). **Pick the GPU type by measured £ per run, then keep it for the whole project.** Bitwise replay only holds on the same GPU type and software stack.

### Suggested split of £300

| Stage | Runs | £ *(estimate)* |
| --- | --- | --- |
| Setup + determinism check + `scaled_mm` cross-check on H100 | – | 10 |
| Pilot (`pilot_lr` 14 + `pilot_fp8` 24 + `pilot_arch` 34 runs; D runs 3× longer) | ~80 run-equivalents | 30–50 |
| Main dataset, in the bands the pilot finds | 500–800 | 150–200 |
| Replays for dense data, bf16 twins, a second model size (RQ3) | – | 40 |
| Reserve | – | 20–40 |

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

For 600 runs with about 40% failing, expect **about 1.5–2 TB** of checkpoints, against **about 30 GB of telemetry**. Telemetry is the dataset; checkpoints only make replay cheaper. Every run is deterministic from step 0, so any state can be rebuilt by replaying.

- Size local disk for (runs in flight × 11 GB) + data + the runs not yet synced: at least 200 GB for 4 runs at once.
- Sync `runs/` to object storage as runs finish (`rclone copy runs/ remote:bucket/runs/ --exclude 'checkpoints/**'` for the cheap copy; checkpoints separately).
- If storage gets tight, set `checkpoint.keep_every = 0` for the main sweep. That keeps only step 0, the last checkpoint and the pre-failure window, so a healthy run takes 0.5 GB. The cost is a longer replay (from step 0) when dense data is needed outside the window.
- Never delete `stats/`, `config.json`, `status.json` or `events.jsonl`.
