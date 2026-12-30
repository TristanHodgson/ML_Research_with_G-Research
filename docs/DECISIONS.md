# Design decisions and deviations from PLAN.md

This file records decisions and their reasons, so later changes can be weighed against them. Add an entry whenever a decision changes. Newest entries go at the bottom.

## D1. FP8 is our own emulated implementation, not torchao or Transformer Engine

PLAN.md said "via `torchao` or Transformer Engine". We wrote `instab/fp8.py` instead, starting from nanoChat's own minimal `fp8.py`. The default backend **emulates** FP8:

1. Values really are rounded to `torch.float8_e4m3fn` / `float8_e5m2`, with saturation.
2. They are dequantised and multiplied with a bf16 GEMM (power-of-two scales: exact) or an fp32/TF32 GEMM (other scales), accumulating in fp32.

Why:

- **Coverage of family B.** Family B needs delayed scaling, per-row and MX-style block scales, per-role formats, margins (deliberate over-scaling) and FP8 `lm_head`. torchao's float8 training covers tensor/row-wise current scaling. TE covers more, but it is a large, opaque dependency and hard to make deterministic.
- **Telemetry from inside the quantiser.** Saturation fraction, underflow fraction, quantisation error and the scale actually used are computed in the same pass as the cast. These are probably the most FP8-specific precursors, and a library would hide them.
- **Determinism and testability.** The emulation runs on CPU, so every recipe is covered by bitwise replay tests in CI with no GPU.
- **Hardware freedom.** Emulation does not need FP8 tensor cores, so A100s and A10Gs (cheaper) work too (see D13).

**What we give up.** Speed, which the project does not need. Also *exact* summation order inside a hardware FP8 GEMM. The `scaled_mm` backend runs the hardware path for tensor/row scaling, and `tests/test_fp8.py::test_scaled_mm_matches_emulated` checks the two agree on an FP8 GPU. **If we want to claim transfer to real FP8 training, re-run a sample of failing configs with `fp8.backend = "scaled_mm"`** and check that they fail the same way.

## D2. Model size: depth 8 (50.3M parameters), not depth 10

PLAN.md's parameter table leaves out nanoChat's **value embeddings** (ResFormer-style, on alternating layers). Each is a vocab × d_model table, so they add 16.8M parameters at depth 8 and about 26M at depth 10. With them, depth 10 is about 86M parameters and depth 8 is **50.3M**. Depth 8 matches the "~50M" target and PLAN's cheaper option. All 25.2M block parameters run in FP8, about 86% of matmul FLOPs. Value embeddings are lookups with no matmul, so they don't affect FP8 coverage. `model.depth=10` is a one-line override for the second model size (research question 3).

## D3. Data: pre-tokenised flat stream with a step-indexed permutation

nanoChat tokenises on the fly with BOS-aligned best-fit packing, and resumes only approximately. We tokenise once (`scripts/prepare_data.py`: ClimbMix, the same corpus as nanoChat at the pinned commit) into a flat `uint16` stream. We then read fixed-length windows in an order set by `PCG64([data_seed, epoch])`.

**Why.** batch = f(seed, step, micro_step). This makes replay bitwise-exact, gives a bf16 twin exactly the same data, and costs nothing at run time.

**Cost.** Windows can cross document boundaries (GPT-2 style). This matters little for a study of numerics.

## D4. Full attention (`window_pattern = "L"`)

nanoChat's default uses sliding-window layers, which only run fast with FA3 (Hopper). We use full context everywhere, so every GPU type takes the same code path. With seq_len 1024, the difference is small.

## D5. Learning rates are nanoChat's, pre-scaled for our batch

nanoChat scales LRs by √(B / 2¹⁹) and weight decay by its batch/token rule. We bake these factors into the defaults in `OptimConfig` for B = 2¹⁷: `matrix_lr = 0.01`, `weight_decay = 0.39`, and so on. `optim.lr_scale` multiplies every LR (family A). If `data.total_batch_size` changes, re-derive the defaults.

## D6. Labels are computed offline; the trainer only decides when to stop

See [ARCHITECTURE.md](ARCHITECTURE.md#design-principles). PLAN's labels (hard failure, spike recovered or not, divergence, t_fail, first tensor to overflow) are all in `labels.json`. We added `failure_mode`, mechanism scores and first anomalies.

**t_fail convention.** t_fail is the **onset** of the failure (the start of the spike or divergence that led to it), not the NaN step. Predicting the NaN step itself is too easy when a visible divergence comes first.

## D7. Dense state: a ring buffer in host memory plus deterministic replay

PLAN asked for "a ring buffer of dense states before failure". The last `ring_size = 4` steps of weights, grads and optimizer state are kept in pinned host memory and written to disk only if the run goes non-finite. Any other dense data (activations, a longer window, a spike that recovered) comes from **replay** with hooks (`instab/replay.py`), so we don't pay for it on every run.

## D8. Checkpoint retention

PLAN says "a full checkpoint every 100 steps". We do save every 100 steps, which bounds replay cost and supports resume. When a run finishes, we thin them out: keep step 0, every 1000 steps, the last checkpoint and the 500 steps before an online stop. Keeping everything would cost about 11 GB per run, roughly 6 TB for the project. See [BUDGET.md](BUDGET.md).

## D9. Telemetry granularity

PLAN: "one row per (run, step, tensor)". We store one row per (run, step, tensor, **kind**), where kind is the role (input activation, weight, output grad, parameter, gradient, update, optimizer moments, residual, attention). Each row holds 12 statistics, every step, for every tensor. Thinning later is easy (`telemetry.every`); data we never recorded can only be recovered by replay.

## D10. Determinism over speed

`runtime.deterministic = true` turns on PyTorch's deterministic algorithms, fixes the cuBLAS workspace and turns off reduced-precision bf16 reductions. Telemetry is computed from the same tensors in both modes, and the pow2-scale rounding is implemented with bit masks, so numerics do not depend on whether telemetry is on. **Replay holds only on the same GPU type, driver, CUDA and torch version.** `env.json` records all of these.

## D11. Plain venv + pip, not uv

The user does not want uv. `setup.sh cpu|gpu` runs `python -m venv`, installs torch from the PyTorch index that matches the machine (CPU or CUDA 12.8), then runs `pip install -e .`. torch has to come first: PyPI's default Linux wheel is a CUDA 13 build, which is a 3 GB download on a laptop and needs a newer driver than most rented GPUs have.

There is no lock file. Instead, every run records the exact version of every installed package in `env.json`, and `setup.sh` writes `pip freeze` to `.venv/requirements-frozen.txt`. That is enough to rebuild the environment of any run.

## D12. One obvious way to change a run

Usability requirement from the user: changing training data, dataset, learning rate, optimiser and so on must be obvious.

- **`configs/base.toml` lists every setting** with an explanation, equal to the code defaults. A test enforces this.
- **Changing a setting.** Use `section.key=value` on the command line or a small inheriting TOML file (`configs/example.toml`).
- **Checking before training.** `--dry-run` prints a plain-language run plan, and every run prints it at the start.
- **New knobs.** `schedule.train_tokens` sets the length in tokens instead of steps. `data.subset_tokens` limits the unique data, which then repeats. `data.dataset` names a prepared dataset. Counts accept `200M` / `1.5B`.
- **Datasets.** `prepare_data.py` handles several sources (ClimbMix, FineWeb-Edu, local files). Each dataset is its own named folder, and a dataset's tokenizer can be reused for another.
- **Allowed values.** Every setting's allowed values live in `config.ALLOWED`, used by `validate()` (which reports every bad value at once, by name) and printed by `--show-config`; the README table quotes them.
- **Path vs. identity.** `data.dataset` is a name or path, so it stays out of the trajectory hash and a dataset can live anywhere on a machine. Its identity (vocab, token count, tokenizer digest, source) is instead stored in every checkpoint and checked on resume and replay.

## D13. FP8 rounding is done with fp32 arithmetic, so compiled emulation runs on Ampere

The first GPU run (A10G, sm_86) failed while compiling the quantiser: Triton only emits E4M3 casts on sm_89+ (Ada/Hopper), so D1's "hardware freedom" did not hold with `runtime.compile = true`. That also ruled out the A100.

The quantiser now rounds to the FP8 grid with `round_to_fp8_grid` (exponent bits give a power-of-two ulp, then `round` half to even, with saturation and subnormals as before). These are fp32/int32 ops only, and every step is exact. `deq` and the stats come from these grid values. The FP8 storage tensor `q` is cast inside the graph where the device supports it (CPU, sm_89+). On older GPUs it leaves the graph as bf16, which holds every FP8 value exactly, and is cast eagerly. That costs one small extra kernel per quantisation.

**Numerics unchanged.** `tests/test_fp8.py::test_round_to_fp8_grid_matches_torch_cast` checks the rounding against torch's cast, bitwise: every FP8 value, every tie, their fp32 neighbours and 200k random values. Runs from before and after this change are bitwise identical on the same hardware, so the trajectory hash did not change.

## D14. No RNG state in checkpoints; one host transfer per step

- **RNG state.** Checkpoints used to store the global torch/numpy/CUDA RNG states and restore them on load. Nothing in training draws from those generators: batches, shocks and the initialisation are all seeded explicitly (D3), which PLAN.md's checkpoint update already relies on. The states were dead weight and contradicted the docs, so they are gone. Older checkpoints still load (the extra entry is ignored), and replaying a run recorded before the change is bitwise identical.
- **Host sync.** The trainer copied the step's scalars and its tensor statistics to the host in two separate transfers. They now go in one, which is what ARCHITECTURE.md's "one host sync per step" principle promised. Numerics and every recorded value are unchanged.

## D15. Analysis is its own package; the first snapshot metric is update coherence

- **Split.** Training and analysis scripts used to share `scripts/`, and the labelling code lived in the training package. The people building on the analysis rarely need to touch training, so everything that only *reads* run directories now lives in `analysis/`: `labels.py` and `dataset.py` (moved from `instab/`), `label_runs.py` and `plot_run.py` (moved from `scripts/`), shared helpers, the new snapshot tools and its settings file (was `configs/analysis/plot_run.toml`). `instab/`, `scripts/` and `configs/` are training only. `analysis` is installed next to `instab` (`pip install -e .`), so notebooks can import it; an environment from before the split needs that command once.
- **Snapshots.** Until now no analysis used the full snapshots (checkpoints, ring-buffer dumps), although keeping them is the basis of the checkpoint-and-replay design. `analysis/snapshots.py` finds and loads them under one step convention (a snapshot's step is the step whose start it records: `ckpt_S` = S, `dense_T` = T + 1), and `scripts/replay.py --dump-dense --params-only` writes extra ones to `dense/replay/`, where they are found automatically.
- **Metric.** Update coherence, `|W_b − W_a| / Σ_{t=a}^{b−1} |ΔW_t|` per parameter and for all parameters together. Why this one: it is about the updates; it needs both data sources (the displacement only exists in the snapshots, the path length only in the per-step telemetry), so it shows what the snapshots add; it is cheap (no SVD) and has natural reference points (1 = straight drift, 1/√n = random walk, below = oscillation, as at the edge of stability); and it works at whatever resolution snapshots exist, from 1000-step checkpoints to replayed single steps. Whether it carries warning signal before real failures is not known yet; the pilot will tell. Spectral metrics of the weights (largest singular value, stable rank) are the natural next ones and use the same loader.
