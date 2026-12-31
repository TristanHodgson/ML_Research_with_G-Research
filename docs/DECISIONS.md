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

## D16. The dataset is generated by batches: one command per AWS machine, work shared through S3 claims

The user wants to take a blank AWS GPU machine to finished results with one command, without staying logged in, with the runs chosen from a file in `configs/` and the number per machine (5) easy to change. `scripts/aws_batch.sh <batch file>` does that: quick checks in the foreground, then setup, data, determinism check, training, uploads and shutdown in the background. The batch file (`configs/batches/*.toml`) names sweep specs and sets `runs_per_machine`. `instab/batch.py` holds the logic and `scripts/batch.py` the commands (`plan`, `status`, `release`).

- **Runs are chosen by claiming, not by fixed shards.** A machine takes the next run nobody has finished or is training, by creating a claim object with a conditional write (S3 `If-None-Match: *`, atomic). Fixed shards ("machine 3 does runs 10-14") would need a different command per machine and would lose runs when a machine dies. With claims, every machine runs the same command, and a dead machine's run is retrained elsewhere: claims carry a heartbeat (5 min) and expire after `claim_timeout_minutes` (60). Retraining from step 0 gives the same result, since runs are deterministic. The S3 layout is in `instab/batch.py`; claim folders start with `_`, so `analysis/` never mistakes them for runs.
- **Crashed runs are not retried by other machines**, only once locally (resume from the last checkpoint, as `sweep.py run` does). A crash is usually a bug, which would crash on every machine; `batch.py release --crashed` re-queues them once fixed.
- **Each run is uploaded as it ends**, checkpoints and dense dumps included (`upload_snapshots`), with `aws s3 sync --delete`, so the store mirrors the machine exactly. Its local snapshots are then deleted, so disk does not limit `runs_per_machine`. Telemetry is also uploaded every 15 min during a run, so `analysis/plot_run.py` can follow it. The machine shuts down when the batch ends, also after errors, so a broken machine does not keep charging. It never shuts down a machine that is not on EC2.
- **Determinism is checked automatically**, once per GPU type and code commit (`determinism_check_steps`; about 0.5 h on an A10G). The report is stored in `<upload_to>/_determinism/`. If the check fails, every machine stops, as RUNBOOK section 4 requires ("do not start sweeps until it passes"). This also settles the open item "determinism not yet verified on a GPU" on the first machine.
- **Datasets come from `data_from`** (`s3://<bucket>/data`, where the manual walkthrough, RUNBOOK section 2 step 4, puts them). A missing one is prepared by the first machine that needs it, under a lock object, and the others wait for it. Its `meta.json` is uploaded last, so its presence means the upload is complete.
- **The AWS CLI, not boto3.** It is what the README and `analysis/` already use, and AWS AMIs ship it. If it is missing or too old for conditional writes, the command installs a current one into `.venv`; it is never added to the project's dependencies, because a v1 `aws` in the laptop venv would shadow the user's v2 (`aws login`).
- **The checks run before the venv exists**, so the user sees a mistake (no GPU, old driver, no S3 access, a typo in the batch file) while still logged in. `instab/batch.py` therefore imports only the standard library and `instab.config` at the top.
- **Rehearsal.** A local folder works as the store (`configs/batches/tiny_cpu.toml`), so the whole pipeline, including the shell script, runs on a laptop and in the tests.

## D17. Derived buffers are computed on CPU, then moved

The first GPU determinism check (L4, commit eca2990) passed run-to-run but failed checkpoint replay at the first replayed step, with a loss off by about 1e-6. Cause: the rotary `cos`/`sin` tables are non-persistent buffers, recomputed by `GPT.restore_buffers()`. A fresh run computes them on CPU (`build_model` initialises on CPU), but after `load_state_dict` the model is already on the GPU, so they were recomputed there, and CUDA's `pow`/`cos`/`sin` differ from CPU's in the last bit. Resuming a preempted run had the same flaw. Now `restore_buffers()` always computes on CPU and moves the result. Fresh runs are unchanged (same tables as before), so no trajectory hash or old checkpoint is affected. CPU tests could not catch this; `test_rotary_tables_are_computed_on_cpu_whatever_the_weight_device` pins the rule and a `gpu`-marked test checks the tables bit for bit across a load. Rule for the future: anything recomputed on load (rather than stored in the checkpoint) must be computed on the same device as at init.

## D18. The dataset is one prioritised batch for 24-hour machines of whatever type is free

The user asked for every planned run at once. AWS capacity is tight (whichever of g6.xlarge, g6.2xlarge and g5.xlarge is available), and a machine is cut off 24 h after launch, losing whatever is not uploaded. `configs/batches/dataset.toml` trains `configs/sweeps/dataset.toml` (289 runs, depth 8) and then `configs/sweeps/transfer_d10.toml` (14 runs, depth 10).

- **No separate pilot.** The pilot (PLAN.md Phase 0) was never run, and a stop-and-re-plan stage would idle scarce machines. Instead the batch trains in **waves** (`order = "by_seed"`): every seed-0 run of a sweep, then seed 1, then seed 2. Wave 0 is a pilot of every family. The grids are wide because both ways of missing a band are cheap: a run that fails at once is stopped early by the trainer, and one that never fails is a healthy control, which the dataset needs anyway (a third of the runs). Inside a wave the order is a fixed hash shuffle of run ids, so neither family nor GPU type follows the order of the file or of machine arrival. Wherever money or machines run out, what is done is a balanced sample. Narrowing a grid after wave 0 needs no change to the batch: done runs keep their results, and new grid points get new run ids.
- **Severity design.** Each family has groups for its mechanisms (table in PLAN.md Phase 1, *Update*). Most groups step `optim.lr_scale` (1–6) as an amplifier, which spreads failure times; by convention such runs keep the family of their mechanism, not "A". Combined runs pair two non-LR mechanisms at `lr_scale` 1.5. bf16 runs (`A-bf16`, `H-bf16`) carry the tag `bf16` so they can be left out of an FP8-only training set. Gradient clipping and z-loss are already off in the base config, so family C removes QK-norm and the softcap, and raises `qk_scale`.
- **Deadline** (`deadline_hours = 23`, counted from boot; `aws_batch.sh` passes the boot time). Before claiming, a machine estimates the run's worst-case length: steps × the base config's s/step on this GPU × `relative_step_cost(cfg)` (FLOPs ratio from the config alone, e.g. 1.8× at depth 10) × 1.2, plus 0.15 h. It claims the first run in batch order that fits, so long `Dlong` runs (9000 steps) go early in a machine's day and short runs fill the end. The s/step starts from the determinism check (stored per GPU type, so even later machines start from a measurement), and is raised to the median of what the machine's own runs took (runs of ≥ 1000 steps, wall time). If a run is still training at the deadline anyway, the watchdog stops it and deletes its claim, so the next machine retrains it at once from step 0. *Rejected:* pausing at the deadline and resuming elsewhere. That saves a few hours per miss, but a run resumed on another GPU type would no longer replay on either type. One hour of margin to the cut-off covers stopping, the final upload and shutdown.
- **Budget** (`budget_gbp = 800`, `instance_prices`). Machine summaries already record their times. `batch_spend` adds up (last update − boot) × the instance type's price over every machine of the batch, and a machine stops claiming when that plus the next run's estimate would exceed the budget. In-flight runs finish, so the overshoot is at most one run per machine. £800 leaves about £200 of the £1000 for replays, twins and the `scaled_mm` cross-check. `batch.py status` and `plan` show the spend.
- **Mixed GPU types.** Determinism is checked per GPU type and commit, as before. A run replays bitwise only on its own type, so `runs.parquet` gains a `gpu` column (from `env.json`). It is for checking confounds and choosing the replay machine, never a feature.
- **Settings.** `order`, `deadline_hours`, `budget_gbp` and `instance_prices` are new batch settings. Their defaults (`listed`, 0, 0, none) keep the old behaviour. `dataset.toml` replaces `pilot.toml` as the file that lists and explains every setting. `pilot.toml` is kept, short, for a separate calibration.

## D19. Cleanup: less code, same behaviour (Dec 2026)

The code was trimmed by about 7% (instab/, analysis/ and scripts/: 6,832 to 6,406 lines) without changing what any of it does. Duplicates were merged: one compile switch for the FP8 quantiser and the optimizer (`common.set_compile` / `maybe_compiled`, was a copy in each module); one helper for the claim state of every run (`batch.claims_of` / `claimable`, was four copies); one definition of how many steps a run trains (`config.run_steps`, was in the trainer and in batch.py); `CUBLAS_WORKSPACE_CONFIG` is set once, in `instab/__init__.py`, instead of in each script and in `configure_determinism`. The allowed-values table (`config.ALLOWED`) gives settings that share a rule one entry, and takes the true/false rule from the type. Module docstrings that repeated the docs now point to them.

**Nothing changed in numerics, outputs or messages.** Besides the tests, a comparison script ran the old and the new code on the same inputs and compared the results bit for bit: seven tiny runs covering every FP8 recipe, bf16, shocks, a NaN and a divergence; their replays, dense dumps, plots, labels and dataset tables; a whole batch against a fake S3, with `plan`, `status`, `release` and `publish-log`; every setting's allowed values and error messages; `prepare_data.py --files`; and `check_determinism.py`. Trajectory hashes and checkpoints are unchanged, so runs already trained resume and replay as before.

The README is now the starting point: what to read for each task, the whole workflow at a glance, and a map of the code with links. The manual first-run walkthrough on AWS moved from the README to RUNBOOK section 2, which it overlapped.

