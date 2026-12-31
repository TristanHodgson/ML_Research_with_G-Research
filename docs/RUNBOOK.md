# Runbook

Commands assume the repo root and an activated venv (`source .venv/bin/activate`). How to change training settings is in the [README](../README.md#3-train-a-model); every setting is in [configs/base.toml](../configs/base.toml).

## 1. Local setup (laptop, CPU)

```bash
./setup.sh cpu && source .venv/bin/activate
python -m pytest -q                   # 1-2 min; -m "not slow" skips the slower end-to-end tests
```

Tiny training runs on a laptop, and setup on Windows and macOS: [LOCAL_TRAINING.md](LOCAL_TRAINING.md).

## 2. First run on an AWS GPU box

This is the manual, step-by-step way, useful the first time or for a single run. To generate the dataset, use the one command in the README's [section 6](../README.md#6-generate-the-dataset-on-aws-one-command-per-machine) (details in [section 5b](#5b-batches-sweeps-on-many-aws-machines-one-command-each)).

Start from a new AWS instance with the NVIDIA driver installed (≥ 570) and a terminal that may be plain `sh`. The GPU must support bf16 (compute capability ≥ 8.0). A T4 or V100 stops at start-up with `bf16 needs an Ampere or newer GPU`. We use **g6.xlarge (NVIDIA L4, 24 GB)**, which also has FP8 hardware, so the `scaled_mm` cross-check runs. Create the instance with a **root volume of about 100 GB**. Training reads the data and writes checkpoints on local disk, so an S3 bucket is only for copying results off.

**0. Switch to bash and check the machine**

```bash
bash                      # plain sh has no `source`
nvidia-smi                # shows the GPU and a driver version >= 570
python3 --version         # needs >= 3.11; otherwise install python3.12 and use PYTHON=python3.12 below
df -h ~                   # at least 30 GB free for one run
aws --version             # the AWS CLI is needed for step 7
```

**1. Work inside tmux**, so a dropped SSH connection doesn't kill the run. Detach with `Ctrl-b d`; reattach with `tmux attach -t instab`.

```bash
tmux new -s instab bash
```

**2. Get the code and install** (a few minutes; uses CUDA 12.8 PyTorch)

```bash
git clone https://github.com/TristanHodgson/ML_Research_with_G-Research.git instab && cd instab
./setup.sh gpu            # or: PYTHON=python3.12 ./setup.sh gpu
source .venv/bin/activate
```

Setup ends with `cuda available: True`. If it says `False`, stop and fix the driver. If the repo is private, `git clone` asks for a GitHub username and a personal access token as the password.

**3. Test the setup** (about 2 minutes)

```bash
python -m pytest -q -m "not slow"
python -m pytest -q -m gpu -rs      # on an L4: 2 passed. 2 skipped means the GPU has no FP8 hardware (fine for training)
```

**4. Prepare the data** (once; 15–30+ min, CPU-bound, so slower on 4 vCPUs)

```bash
BUCKET=<your-bucket-name>           # your S3 bucket, in the region below
REGION=eu-west-2
# If you already uploaded a prepared dataset, skip the preparation:
#   aws s3 sync s3://$BUCKET/data/climbmix ~/.cache/instab/climbmix --region $REGION
python scripts/prepare_data.py
rm -rf ~/.cache/instab/raw          # the downloaded shards; training only needs climbmix/ (about 2 GB)
aws s3 sync ~/.cache/instab/climbmix s3://$BUCKET/data/climbmix --region $REGION    # keep it for the next box
```

**5. Check the plan, then train one model**

```bash
python scripts/train.py --run-id first-base --dry-run     # prints the plan: CUDA, FP8 on, ~50M parameters, 3000 steps
python scripts/train.py --run-id first-base
```

This uses [configs/base.toml](../configs/base.toml) unchanged. Add `section.key=value` overrides to change settings; for a run likely to fail, try `optim.lr_scale=4`. Progress goes to the console and `runs/first-base/train.log`. In a second tmux pane (`Ctrl-b %`), `nvidia-smi` shows GPU use. If it is interrupted, `python scripts/train.py --resume runs/first-base` continues from the last checkpoint.

| Problem | Fix |
| --- | --- |
| CUDA out of memory | add `data.device_batch_size=16` (same result, less memory) |
| crash in `torch.compile` or attention | add `runtime.compile=false` and/or `runtime.attn_backend=sdpa_math` |
| the disk fills up | add `checkpoint.every=500` (does not change the numerics; replay later has to start earlier) |

**6. Label the run and look at it**

```bash
python analysis/label_runs.py runs/first-base --out datasets/first
python -c "import pandas as pd; print(pd.read_parquet('datasets/first/runs.parquet').T)"
```

**7. Copy the results to S3.** The instance needs credentials for the bucket (usually an IAM role). Check with `aws s3 ls s3://$BUCKET --region $REGION`.

```bash
# Telemetry, config and labels: small, and this is the dataset
aws s3 sync runs/first-base s3://$BUCKET/runs/first-base --exclude 'checkpoints/*' --exclude 'dense/*' --region $REGION
aws s3 sync datasets/first s3://$BUCKET/datasets/first --region $REGION
# Full snapshots (checkpoints, and dense dumps if the run failed): large; for replay and analysis/plot_updates.py
aws s3 sync runs/first-base s3://$BUCKET/runs/first-base --region $REGION
```

`sync` skips files that are already uploaded, so it is safe to re-run. To fetch results elsewhere, run the same command with source and destination swapped.

**Analyse a run on your laptop.** `analysis/plot_run.py` downloads a run's telemetry from S3 (no checkpoints) and writes validation loss, amax and the other candidate signals over time to `plots/<run>/`, plus `signals.csv` with one column per signal. `analysis/plot_updates.py` also downloads the run's full snapshots and plots *update coherence*: how directly each weight matrix moved between them. Choose the run in [analysis/settings.toml](../analysis/settings.toml) or on the command line. Laptop setup from scratch (Windows, macOS or Linux): [docs/ANALYSIS.md](ANALYSIS.md).

```bash
python analysis/plot_run.py --list                 # runs in the bucket
python analysis/plot_run.py first-base             # or pilot_lr/r007, s3://..., or a local runs/ directory
python analysis/plot_run.py first-base --steps 1500 2200   # zoom in
python analysis/plot_updates.py first-base         # downloads its checkpoints (~0.36 GB each)
```

**8. Stop the instance** once the uploads have finished, so it stops charging. Local disk is lost if you terminate it.

**Before the first sweep: check determinism and measure the cost.** Bitwise replay has not been verified on a GPU yet, and step time has only been measured once (on an A10G: about 2.9 s per step, so 2.5 h for the base run; see [docs/BUDGET.md](BUDGET.md)). This takes a few minutes and has to pass before any sweep:

```bash
python scripts/check_determinism.py --price-per-hour 0.79      # g6.xlarge; use your instance's £/h
```

Sweeps need more disk (about 11 GB per run in flight) and should upload to S3 as runs finish; see [section 5b](#5b-batches-sweeps-on-many-aws-machines-one-command-each) and [section 8](#8-syncing-results). Bitwise replay only holds on the same GPU type, so replay a run on the type it was trained on.

**Environment variables.** Prepared datasets go to `$INSTAB_DATA_DIR` (default `~/.cache/instab`) and runs to `$INSTAB_RUNS_DIR` (default `./runs`); the commands below use `$INSTAB_RUNS_DIR`. If the instance has a separate large data disk, point both at it. `setup.sh` installs torch first, from the PyTorch index that matches the machine: a plain `pip install torch` would fetch PyPI's default CUDA 13 build, which needs a newer driver than most rented GPUs have. Any GPU type with bf16 works, and one dataset can mix them, but replay each run on the type it was trained on ([DECISIONS D18](DECISIONS.md)).

## 3. Data (once per dataset, ~15–30 min, CPU-bound)

```bash
python scripts/prepare_data.py                        # climbmix: 8k vocab, 1B train + 10M val tokens
python scripts/prepare_data.py --dataset fineweb-edu --tokenizer climbmix   # same vocab, other corpus
python scripts/prepare_data.py --list
```

This downloads the shards, trains a BPE tokenizer on about 2B characters (or reuses one with `--tokenizer`), then tokenises into `$INSTAB_DATA_DIR/<name>/{train,val}.bin`. That folder also gets `tokenizer.pkl` and `meta.json`. Re-running is safe: downloaded shards and an existing tokenizer are reused (`--retrain-tokenizer` forces a new one). Copy the folder between machines rather than re-preparing it. A run records the data's `meta.json` in `env.json`, and a checkpoint refuses to resume on different data.

## 4. Pilot: is it deterministic, and what does a run cost?

```bash
python scripts/check_determinism.py --price-per-hour 2.0     # 300 steps of configs/base.toml
```

This checks run-to-run determinism and checkpoint-replay determinism, then prints the step time and projected £ per run. **Do not start sweeps until it passes.**

If it fails, narrow it down, one change at a time:

1. `runtime.attn_backend=sdpa_math`. FA3 / flash backward can be non-deterministic.
2. `runtime.compile=false`. Inductor autotuning can pick different kernels between processes.
3. `fp8.pow2_scales=true` (the default). Non-pow2 scales use TF32 GEMMs.
4. Check that `CUBLAS_WORKSPACE_CONFIG=:4096:8` is set *before* torch initialises CUDA. Importing `instab` sets it (`instab/__init__.py`), so code that uses CUDA before importing `instab` must set it itself.

If run-to-run passes but replay fails, the replayed state differs from the recorded one. Two causes so far:

- State not captured in the checkpoint. Look at `compare_state` output for the first differing tensor. Add the missing state to `Trainer.state_dict` and add a test variant in `tests/test_train_replay.py`.
- Something recomputed on load on a different device than at init (init runs on CPU). Symptom: the very first replayed step already differs, by a tiny amount. The rotary tables were one such case ([DECISIONS D17](DECISIONS.md)).

Then try the throughput with several runs per GPU:

```bash
python scripts/sweep.py make configs/sweeps/pilot_lr.toml
python scripts/sweep.py run $INSTAB_RUNS_DIR/pilot_lr --gpus 0 --per-gpu 2 --only '^A-1'
```

## 5. Sweeps

```bash
python scripts/sweep.py list   configs/sweeps/pilot_fp8.toml     # preview run ids, no files written
python scripts/sweep.py make   configs/sweeps/pilot_fp8.toml     # writes manifest + configs
python scripts/sweep.py run    $INSTAB_RUNS_DIR/pilot_fp8 --gpus 0,1 --per-gpu 2 --max-hours 5
python scripts/sweep.py status $INSTAB_RUNS_DIR/pilot_fp8
```

- **Interrupt and restart freely.** Ctrl-C, preemption and reboots are all fine. Re-running `sweep run` skips finished runs (`completed`/`stopped`), resumes interrupted ones from their last checkpoint and retries crashes (`--retry`).
- **Use tmux.** Run `sweep run` inside `tmux`; logs are in each run's `train.log`.
- **Long runs in chunks.** `runtime.max_steps=N` pauses a run at step N; it resumes later with `--resume`.
- **Spec format.** See the existing specs and `instab/sweep.py`. The run ID is `<group>-<grid values>-s<seed>`. `experiment.severity` records the grid values; don't use them as features.

A single run by hand:

```bash
python scripts/train.py --config configs/base.toml --run-id try1 optim.lr_scale=3 fp8.scaling=delayed
python scripts/train.py --resume $INSTAB_RUNS_DIR/try1                    # continue
```

## 5b. Batches: sweeps on many AWS machines, one command each

`sweep.py run` keeps one machine busy while you look after it. A **batch** is how to run sweeps on many rented machines without staying logged in. The batch file (`configs/batches/*.toml`, every setting explained in `dataset.toml`) names the sweep specs and how many runs each machine trains. `dataset.toml` is the whole Phase 1 dataset. Usage is in the README, [section 6](../README.md#6-generate-the-dataset-on-aws-one-command-per-machine). In short:

```bash
python scripts/batch.py plan   configs/batches/dataset.toml --profile research-edge    # laptop: cost, and what is done
instab/scripts/aws_batch.sh    configs/batches/dataset.toml                            # each machine, then log out
python scripts/batch.py status configs/batches/dataset.toml --profile research-edge    # progress and £ spent
```

**How machines share the work.** Each machine claims one run at a time by creating `<upload_to>/<sweep>/_claims/<run_id>/attempt-<k>.json` with a conditional write (S3 `If-None-Match: *`). Only one machine can create a given file, so two machines never get the same run. The machine rewrites its claim every 5 minutes. A claim not rewritten for `claim_timeout_minutes` (60) belongs to a dead machine, and the next machine claims `attempt-<k+1>` and retrains the run from step 0. When a run ends, its directory is synced to `<upload_to>/<sweep>/<run_id>/` (with `--delete`, so files left by a dead attempt go), then `result-<state>.json` marks it done. The local checkpoints are deleted after a successful upload, to free the disk.

**Where to look.** Each machine writes `<upload_to>/_batches/<batch>/<machine>/summary.json` (state, runs, current step) and `batch.log` (the whole console output: setup, data, determinism check, every run). `batch.py status` reads them. Each run's own `train.log` and `stdout.log` are in its run directory.

```bash
aws s3 cp s3://$BUCKET/runs/_batches/dataset/<machine>/batch.log - --profile research-edge | tail -50
```

| Symptom (in `status` or `batch.log`) | What to do |
| --- | --- |
| A run is `crashed` | Read its `stdout.log` (traceback) in S3. Fix the cause, then `batch.py release <batch> --crashed`; the next machine retrains it. Machines do not retry it on their own, so a bug cannot burn money on every machine. |
| A run is `stale` | Its machine stopped (spot reclaim, crash, manual stop). Nothing to do: the next machine started takes it over. |
| A machine `stopped`: determinism check failed | Every machine stops, because the dataset would not replay. The report is in `<upload_to>/_determinism/<gpu>/<commit>.json`. Follow section 4, fix, commit, then start machines again (a new commit gets a new check). |
| `UPLOAD FAILED` in a machine's reason | The run is still on that machine's disk (if its shutdown behaviour is *Stop*): start it, then `aws s3 sync` the run directory by hand. With *Terminate* it is gone: release it and let a machine retrain it. |
| A machine waits for a dataset "another machine is preparing" | Normal for the first ~30 min on a new dataset. If no machine is preparing it (the one that was died), delete `<data_from>/<dataset>/_preparing.json`. |
| The command stops at a check | It says why (no GPU, old driver, no Python ≥ 3.11, < 30 GB free, no S3 access). Nothing has started, and the machine stays on. |
| `this AWS CLI is too old for conditional writes` | Handled automatically: the command installs a current AWS CLI into `.venv` and retries. |
| A machine `finished` with `deadline: none of the N runs left fits` | Normal near the end of a machine's 24 h: it had less time left than the next run needs, so it shut down early instead of starting a run it would lose. Start a fresh machine. |
| `deadline_hours = 23 reached: stopped and gave back N unfinished runs` | A run was slower than estimated. It was released and the next machine retrains it from step 0; only that machine's hours on it are lost. If it keeps happening, lower `deadline_hours` or look at the step times in the machines' `summary.json` (`base_step_s`, `observed_step_s`). |
| `budget: the batch's machines have cost about £X` | `budget_gbp` was reached. Raise it in the batch file (or `budget_gbp=...` on the command) if you mean to spend more. |
| The command stops with `only X h are left before deadline_hours` | The machine has been up too long (deadline_hours counts from boot). Use a freshly launched machine. |

Notes:

- **Same code on every machine.** Each machine clones `main` when you start it, and every run records its commit (`env.json`; `status` shows each machine's). Don't push changes that affect numerics while a batch is running.
- **Several GPU types are fine, but replay a run on its own type.** We take whichever of L4 (g6.xlarge, g6.2xlarge) and A10G (g5.xlarge) AWS has free. Determinism is checked per GPU type, and bitwise replay only holds on the type a run was trained on: `env.json` and the `gpu` column of `runs.parquet` say which ([DECISIONS D18](DECISIONS.md)).
- **24 h per machine.** Our machines are cut off 24 h after launch. `deadline_hours = 23` makes each machine start only runs it can finish and upload in time, so the cut-off never costs a run.
- **Spot instances** work, because a dead machine's run is retrained elsewhere; an interruption costs the hours that run had already trained.

## 6. Labels and the dataset

```bash
python analysis/label_runs.py $INSTAB_RUNS_DIR/pilot_lr $INSTAB_RUNS_DIR/pilot_fp8 --out datasets/pilot
python analysis/label_runs.py ... --reference --set spike_k=5           # stricter labels, use healthy curve
```

Labelling is cheap and idempotent. Re-run it whenever `analysis/labels.py` changes. See [DATASET.md](DATASET.md) for the schema, and [ANALYSIS.md](ANALYSIS.md) for the plotting and snapshot tools (they run on a laptop too).

Quick look at a pilot:

```python
import pandas as pd
r = pd.read_parquet("datasets/pilot/runs.parquet")
r.groupby(["sweep", "family", "severity"])[["failed", "t_fail"]].agg(["mean", "min", "max"])
```

The pilot is looking for groups where `failed` is mixed or high **and** `t_fail` is late and spread out. Narrow the grids of the next sweep to those severities.

## 7. Replay (dense data around a failure)

```bash
python scripts/replay.py $INSTAB_RUNS_DIR/pilot_lr/A-4-s0 --start 1400 --end 1500 --dump-dense                 # params, grads, optimizer
python scripts/replay.py $INSTAB_RUNS_DIR/pilot_lr/A-4-s0 --start 1400 --end 1500 --dump-dense --params-only   # weights only
```

This retrains from the nearest checkpoint ≤ start and checks every step against the record (`--no-verify` to skip). With `--dump-dense` it saves the state after every step from `--start` to `--end` to `<run>/dense/replay/dense_XXXXXX.pt` (or `--dump-dense DIR`), in the same layout as the ring-buffer dump. That is about 0.7 GB per step, or 0.16 GB with `--params-only`, so keep the window short. Sync the run afterwards (§8): `analysis/plot_updates.py` picks these files up as snapshots ([ANALYSIS.md](ANALYSIS.md#9-full-snapshots-how-the-weights-moved)). For custom captures, call `instab.replay.replay(run_dir, start, end, hooks=[...])` from Python. See `dense_dump_hook` for the hook signature.

## 8. Syncing results

Telemetry is small and is the dataset; checkpoints are large and only make replay cheaper. `BUCKET` and `REGION` are set as in [section 2](#2-first-run-on-an-aws-gpu-box), step 4.

```bash
aws s3 sync $INSTAB_RUNS_DIR s3://$BUCKET/runs --exclude '*/checkpoints/*' --exclude '*/dense/*' --region $REGION   # often
aws s3 sync $INSTAB_RUNS_DIR s3://$BUCKET/runs --region $REGION      # when runs finish: adds checkpoints and dense dumps
```

Before shutting a rented box down: `sweep status` should show nothing `running`, and both syncs should be done. (Batches do both on their own and shut the machine down; see section 5b.)

## Troubleshooting

| Symptom | Likely cause |
| --- | --- |
| Every run fails in the first ~100 steps | Severity too high. The pilot wants the band where runs fail *late*. Also check `failure.loss_ceiling` isn't hit by a normal start (it defaults to ln V + 2). |
| `crashed` with CUDA OOM | Lower `data.device_batch_size` (gradient accumulation keeps `total_batch_size`), or lower `--per-gpu`. |
| `KeyError: unknown config key` | A typo in an override or spec. Config keys are strict on purpose. |
| `checkpoint was produced by a different trajectory config` on resume | The config changed in a way that affects numerics. Start a new run instead. |
| `checkpoint was trained on different data` | `data.dataset` now points at a different prepared dataset than the run started with. |
| `no prepared dataset at ...` | Run `scripts/prepare_data.py` for that name, or check `INSTAB_DATA_DIR` (`prepare_data.py --list`). |
| Many `torch._dynamo` recompiles | Expected once per FP8 layer shape; the limit is raised to 64 in `instab/common.py:set_compile`. |
| Replay mismatches only on a different machine | Expected. Replay needs the same GPU type and software stack (`env.json`). |
