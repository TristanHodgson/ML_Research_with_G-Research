# ML_Research_with_G-Research

Research project on predicting numerical instability when training ML models in low precision. Supervised and sponsored by G-Research, hosted at Oxford Edge.

**This README is the starting point.** It says what the project is, how to run every part of it, and where each part lives, with links to the detailed docs and to the code, so you can drill down on anything you don't understand.

## Project Plan

We want to develop a way of predicting numerical instability when training Machine Learning Models (specifically LLMs) in low precision.

1. Train lots of NanoChat models at low precision. We want to tune our training parameters so that a relatively large proportion of our training runs fail due to numerical instability. We will record all of the model tensors and weight updates at each step and the cause of the failure.
2. We will train some classifiers to predict numerical instability $n$ steps in advance. This will be trained on the training runs from step one, using relevant statistics derived from the tensors and updates.
3. We will use this classifier to understand the reasons for failure and then develop either a simple heuristic or a much simpler model. We do this step so that our method of detecting instability is much faster to run, we hope that this means we will not increase total training time by too much.
4. We will integrate the model from step three into an automatic wrapper in PyTorch so that numerical instability can be detected in advance and the user alerted that they may need to make adjustments.
5. We want to build a live dashboard of training progress that shows probabilities of training instability as they appear.
6. We want to use existing methods to mitigate detected numerical instability (e.g. loss scaling or applying rotations).

The detailed plan is in [PLAN.md](PLAN.md).

## Start here

| I want to... | Read | Then look at |
| --- | --- | --- |
| understand the research and its goals | [PLAN.md](PLAN.md) | [docs/DECISIONS.md](docs/DECISIONS.md): where and why we differ from the plan |
| understand the model we train | [docs/MODEL.md](docs/MODEL.md), [docs/model.svg](docs/model.svg) | [instab/model.py](instab/model.py), [instab/fp8.py](instab/fp8.py) |
| understand how the code fits together | [How the code fits together](#how-the-code-fits-together) below, then [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | [instab/trainer.py](instab/trainer.py) (the training loop) |
| train a model, or change a setting | [Run it](#run-it), step 3 | [configs/base.toml](configs/base.toml): every setting, explained |
| try things on a laptop (no GPU) | [docs/LOCAL_TRAINING.md](docs/LOCAL_TRAINING.md) | [configs/tiny_cpu.toml](configs/tiny_cpu.toml) |
| generate the dataset on AWS | [Run it](#run-it), step 6, then [docs/RUNBOOK.md](docs/RUNBOOK.md#5b-batches-sweeps-on-many-aws-machines-one-command-each) | [configs/batches/dataset.toml](configs/batches/dataset.toml), [configs/sweeps/dataset.toml](configs/sweeps/dataset.toml) |
| look at runs, plot or label them | [docs/ANALYSIS.md](docs/ANALYSIS.md) (laptop setup from scratch included) | [analysis/](analysis/) |
| know what a run writes, and how labels are defined | [docs/DATASET.md](docs/DATASET.md) | [analysis/labels.py](analysis/labels.py) |
| build a classifier without leaking the answer | [docs/DATASET.md#leakage-rules](docs/DATASET.md#leakage-rules) | [analysis/dataset.py](analysis/dataset.py) (`load_stats`) |
| know what things cost | [docs/BUDGET.md](docs/BUDGET.md) | `python scripts/batch.py plan configs/batches/dataset.toml --offline` |
| fix something that went wrong | [docs/RUNBOOK.md#troubleshooting](docs/RUNBOOK.md#troubleshooting) | the run's `train.log` and `events.jsonl` |

## Run it

The code trains small nanoChat language models (about 50M parameters) in FP8 and records everything needed for step 1 of the plan: per-step statistics of every tensor (Parquet), checkpoints that replay bit for bit, and, after the fact, a label saying whether the run failed, how and when.

The whole workflow at a glance. Each step is explained below, and links to the doc that covers it in depth:

| Step | Command | Where | In depth |
| --- | --- | --- | --- |
| 1. Install | `./setup.sh cpu` (or `gpu`) | any machine | [setup.sh](setup.sh) |
| 2. Get data | `python scripts/prepare_data.py` | once per dataset | [RUNBOOK §3](docs/RUNBOOK.md#3-data-once-per-dataset-1530-min-cpu-bound), [scripts/prepare_data.py](scripts/prepare_data.py) |
| 3. Train one model | `python scripts/train.py --run-id my-run` | GPU (laptop: tiny models) | [configs/base.toml](configs/base.toml), [RUNBOOK §2](docs/RUNBOOK.md#2-first-run-on-an-aws-gpu-box) (first run on AWS, step by step) |
| 4. Look at it | `python analysis/plot_run.py runs/my-run` | laptop | [docs/ANALYSIS.md](docs/ANALYSIS.md) |
| 5. Many runs on one machine | `python scripts/sweep.py run ...` | GPU | [RUNBOOK §5](docs/RUNBOOK.md#5-sweeps) |
| 6. The dataset, on many AWS machines | `scripts/aws_batch.sh configs/batches/dataset.toml` | each AWS machine | [RUNBOOK §5b](docs/RUNBOOK.md#5b-batches-sweeps-on-many-aws-machines-one-command-each) |
| 7. Label runs, build the tables | `python analysis/label_runs.py RUNS --out datasets/x` | laptop | [docs/DATASET.md](docs/DATASET.md) |

Before the first sweep on a new GPU type, `python scripts/check_determinism.py` checks that replay is exact and measures the cost ([RUNBOOK §4](docs/RUNBOOK.md#4-pilot-is-it-deterministic-and-what-does-a-run-cost); batch machines run it themselves).

### 1. Install (once per machine)

You need Python ≥ 3.11 and nothing else.

```bash
./setup.sh cpu          # laptop: creates .venv with CPU-only PyTorch
./setup.sh gpu          # GPU machine: PyTorch for CUDA 12.8 instead
source .venv/bin/activate
python -m pytest -q     # optional: 1-2 minutes of tests
```

`setup.sh` is just `python -m venv` plus `pip install`. It installs PyTorch from the right index for the machine, then this package.

### 2. Get training data (once per dataset)

```bash
python scripts/prepare_data.py                          # ClimbMix: download, train an 8k tokenizer, tokenise 1B tokens
python scripts/prepare_data.py --dataset fineweb-edu    # another built-in dataset
python scripts/prepare_data.py --files my/*.jsonl --name mydata    # your own text
python scripts/prepare_data.py --list                   # what exists and what is prepared
```

Each prepared dataset is a folder, `~/.cache/instab/<name>/` (set `INSTAB_DATA_DIR` to put them elsewhere). A run picks one with `data.dataset=<name>`.

### 3. Train a model

```bash
python scripts/train.py --run-id my-run
```

This trains with the settings in [configs/base.toml](configs/base.toml) and writes everything to `runs/my-run/`.

**[configs/base.toml](configs/base.toml) lists every setting, with an explanation and its default.** To change any of them, add `section.key=value` to the command:

| To change... | setting | default | allowed values | e.g. |
| --- | --- | --- | --- | --- |
| **learning rate** (all of them, proportionally) | `optim.lr_scale` | `1` | $(0, \infty)$ | `optim.lr_scale=4` |
| Muon learning rate (block matrices) | `optim.matrix_lr` | `0.01` | $[0, \infty)$; 0 freezes them | `optim.matrix_lr=0.02` |
| embedding learning rate | `optim.embedding_lr` | `0.15` | $[0, \infty)$ | `optim.embedding_lr=0.3` |
| output-layer learning rate | `optim.unembedding_lr` | `0.004` | $[0, \infty)$ | `optim.unembedding_lr=0.008` |
| **optimiser** for the block matrices | `optim.matrix_optimizer` | `muon` | `muon`, `adamw` | `optim.matrix_optimizer=adamw` |
| AdamW learning rate for those (when `adamw`) | `optim.adamw_matrix_lr` | `0.002` | $[0, \infty)$ | `optim.adamw_matrix_lr=0.003` |
| weight decay (Muon; with `adamw` use `optim.adamw_matrix_wd`) | `optim.weight_decay` | `0.39` | $[0, \infty)$; 0 = off | `optim.weight_decay=0` |
| Adam ε | `optim.adam_eps` | `1e-10` | $(0, \infty)$ | `optim.adam_eps=1e-6` |
| Adam β₂ | `optim.adam_beta2` | `0` = nanoChat's per-group values | `0`, or $(0, 1)$ | `optim.adam_beta2=0.99` |
| gradient clipping (max global norm) | `optim.grad_clip` | `0` = off | $[0, \infty)$ | `optim.grad_clip=1.0` |
| z-loss (penalises large output logits) | `optim.z_loss` | `0` = off | $[0, \infty)$ | `optim.z_loss=1e-4` |
| **how long to train**, in tokens | `schedule.train_tokens` | `0` = use `num_steps` | integer ≥ 0 | `schedule.train_tokens=200M` |
| how long to train, in steps | `schedule.num_steps` | `3000` (= 393M tokens) | integer ≥ 1 | `schedule.num_steps=5000` |
| learning-rate warmup | `schedule.warmup_steps` | `40` | integer ≥ 0 | `schedule.warmup_steps=200` |
| **dataset** | `data.dataset` | `climbmix` | `climbmix`, `fineweb-edu` (built in), the `--name` of a dataset you prepared from your own files, `synthetic` (tiny test data), or a path. Prepare it first: `scripts/prepare_data.py --list` | `data.dataset=fineweb-edu` |
| **how much unique data** (the rest repeats) | `data.subset_tokens` | `0` = all | `0`, or an integer > `device_batch_size` × `seq_len` (32,768) | `data.subset_tokens=50M` |
| batch size (tokens per optimiser step) | `data.total_batch_size` | `131072` (2¹⁷) | a multiple of `device_batch_size` × `seq_len` (32,768) | `data.total_batch_size=2**18` |
| sequences per micro-step (GPU memory only; same result) | `data.device_batch_size` | `32` | integer ≥ 1 such that `total_batch_size` is a multiple of it × `seq_len` | `data.device_batch_size=16` |
| **model depth** (number of blocks; sets the size, see below) | `model.depth` | `8` | integer ≥ 1 | `model.depth=10` |
| context length (tokens) | `model.seq_len` | `1024` | integer ≥ 16 | `model.seq_len=512` |
| **precision** | `fp8.enabled` | `true` | `true` (FP8), `false` (plain bf16) | `fp8.enabled=false` |
| FP8 scaling recipe | `fp8.scaling` | `current` | `current`, `delayed` (needs `fp8.granularity=tensor`) | `fp8.scaling=delayed` |
| FP8 scale granularity | `fp8.granularity` | `tensor` | `tensor`, `row`, `block` | `fp8.granularity=row` |
| FP8 formats (activations+weights / gradients) | `fp8.fwd_format`, `fp8.bwd_format` | `e4m3`, `e5m2` | `e4m3`, `e5m2` | `fp8.bwd_format=e4m3` |
| FP8 headroom | `fp8.margin` | `0` | any integer; negative = deliberately saturate | `fp8.margin=-2` |
| MLP type | `model.mlp` | `relu2` | `relu2`, `swiglu`, `gelu` | `model.mlp=swiglu` |
| QK-norm (attention stabiliser) | `model.qk_norm` | `true` | `true`, `false` | `model.qk_norm=false` |
| output-logit soft cap | `model.logit_softcap` | `15` | $[0, \infty)$; 0 = off | `model.logit_softcap=0` |
| initialisation scale | `model.init_scale` | `1` | $(0, \infty)$ | `model.init_scale=3` |
| random seed | `seed` | `0` | integer ≥ 0 | `seed=3` |

The table shows the settings you are most likely to change. `python scripts/train.py --show-config` prints **every** setting with its current value and allowed values. A value outside its allowed range stops the run before it starts, with a message naming the setting.

**Model size by depth** (8k vocab; width = 64 × depth, rounded up to a multiple of 128):

| `model.depth` | 2 | 4 | 6 | **8** (default) | 10 | 12 | 16 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| width / heads | 128 / 1 | 256 / 2 | 384 / 3 | **512 / 4** | 640 / 5 | 768 / 6 | 1024 / 8 |
| parameters | 3.5M | 11.5M | 26.3M | **50.3M** | 85.9M | 135M | 285M |
| of which in FP8 blocks | 0.4M | 3.1M | 10.6M | **25.2M** | 49.2M | 84.9M | 201M |

What each part of the model is, and where every recorded tensor sits in it, is explained in [docs/MODEL.md](docs/MODEL.md) (diagram: [docs/model.svg](docs/model.svg)).

For example:

```bash
python scripts/train.py --run-id lr4-adamw optim.lr_scale=4 optim.matrix_optimizer=adamw schedule.train_tokens=200M
```

Numbers can be written `200M`, `1.5B`, `1e8` or `2**17`. Unknown setting names are an error, so a typo can't silently do nothing.

**Check before you spend GPU time.** `--dry-run` builds everything and prints the run plan (model size, dataset, tokens, epochs, learning rates, precision) without training. Every run also prints this plan at the start:

```bash
python scripts/train.py optim.lr_scale=4 schedule.train_tokens=200M --dry-run
python scripts/train.py --show-config        # every setting and its value
```

**Settings you reuse go in a file.** Write a small TOML file that inherits the base and sets only what differs; [configs/example.toml](configs/example.toml) is one to copy. Command-line overrides still apply on top:

```bash
python scripts/train.py --config configs/example.toml --run-id ex1 seed=1
```

**Interrupted runs** continue where they left off: `python scripts/train.py --resume runs/my-run`.

### 4. Look at the results

```bash
python analysis/label_runs.py runs/my-run --out datasets/mine    # labels: failed? how? when? which tensor?
python analysis/plot_run.py runs/my-run                          # plots of every recorded signal
python analysis/plot_updates.py runs/my-run                      # update coherence, from the full snapshots
```

```python
import pandas as pd
from analysis.dataset import load_stats
scalars, tensors = load_stats("runs/my-run")      # per-step loss, grad norm, ...; per-tensor statistics
pd.read_parquet("datasets/mine/runs.parquet")     # one row per run: outcome, failure mode, t_fail, ...
```

[docs/DATASET.md](docs/DATASET.md) describes every file and column, and [docs/ANALYSIS.md](docs/ANALYSIS.md) the analysis tools.

### 5. Many runs at once (sweeps)

A sweep file lists groups of settings to try. [configs/sweeps/pilot_lr.toml](configs/sweeps/pilot_lr.toml) is a short, readable example.

```bash
python scripts/sweep.py list configs/sweeps/pilot_lr.toml           # preview the runs
python scripts/sweep.py make configs/sweeps/pilot_lr.toml
python scripts/sweep.py run runs/pilot_lr --gpus 0 --per-gpu 2 --max-hours 6   # safe to stop and restart
python scripts/sweep.py status runs/pilot_lr
python analysis/label_runs.py runs/pilot_lr --out datasets/pilot_lr
```

Before the first sweep on a new GPU, run `python scripts/check_determinism.py --price-per-hour 2.0`. It checks that replay is exact and measures the cost per run. See [docs/RUNBOOK.md](docs/RUNBOOK.md).

### 6. Generate the dataset on AWS: one command per machine

A **batch file** says which runs to train (sweep specs), how many runs each machine trains and where the results go. [configs/batches/dataset.toml](configs/batches/dataset.toml) is **the whole Phase 1 dataset** and explains every setting: about 290 runs of the 50M model across every failure family ([configs/sweeps/dataset.toml](configs/sweeps/dataset.toml)), then 14 runs of the larger depth-10 model for the transfer question ([configs/sweeps/transfer_d10.toml](configs/sweeps/transfer_d10.toml)). Runs are trained in **waves**: one seed of every setting first (in effect the pilot), then the second seed, then the third. Wherever the batch stops, what is done is a balanced sample. First, on your laptop, see what it will do and what it will cost:

```bash
python scripts/batch.py plan configs/batches/dataset.toml --profile research-edge   # runs, GPU-hours, £, machines, what is done
```

Then, **on every GPU machine you can get**, log in and run **one command**. Any of g6.xlarge, g6.2xlarge (L4) or g5.xlarge (A10G) will do, in any mix ([what the machine needs](#what-the-machine-needs)):

```bash
git clone https://github.com/TristanHodgson/ML_Research_with_G-Research.git instab && instab/scripts/aws_batch.sh configs/batches/dataset.toml
```

Within a minute, it checks the machine (GPU and driver, Python, disk, S3 access, time left, budget left) and stops with a message if something is wrong. Then it carries on in the background, and **you can log out**. The machine then:

1. installs the environment (`setup.sh gpu`) and downloads the prepared data from `s3://<bucket>/data/` (about 2 GB). The data is never rebuilt, unless a dataset is missing from S3: then the first machine that needs it prepares and uploads it (15–30+ min), and the other machines wait for it;
2. checks determinism (`check_determinism.py`), once per GPU type and code commit (later machines reuse the result; if it fails, every machine of that type stops). The check also measures the GPU's step time;
3. trains the next runs no other machine has, one after another, uploading each one as it ends to `s3://<bucket>/runs/<sweep>/<run_id>/` (telemetry, checkpoints and dense dumps; telemetry also every 15 minutes while it trains);
4. stops when the next run would not finish before its **deadline** (`deadline_hours = 23` after the machine booted, an hour inside AWS's 24 h cut-off), or when the batch's **budget** (`budget_gbp = 800`) is spent, or when no runs are left. Then it uploads its log and shuts itself down, after errors too.

**The 24 h cut-off never costs a run.** Before claiming a run, a machine estimates how long it takes, at most: its steps × the step time measured on that GPU (then the real step times of the runs it has trained) × 1.2. It only claims a run that will be finished and uploaded by the deadline. A 3000-step run takes about 2.5 h on an A10G; the 9000-step `Dlong` runs about 7.5 h, so machines start them early in their day. If a run is still training at the deadline anyway, the machine stops it and gives it back, and the next machine retrains it. Every finished run is already in S3, so a machine that is cut off loses at most the run it was training.

**Start as many machines as you like, whenever you get them, with the same command.** Each claims its runs in S3, so no run is trained twice, and the order does not depend on which machines you get. A machine that dies (a reclaimed spot instance, for example) gives its run back after an hour, and the next machine retrains it from step 0, with the same result. When a machine shuts down, start another until `status` shows nothing left to do.

```bash
python scripts/batch.py status configs/batches/dataset.toml --profile research-edge    # every sweep and machine, £ spent
python scripts/batch.py release configs/batches/dataset.toml --crashed --profile research-edge   # retrain crashed runs
tail -f ~/instab-batch.log                                                              # on the machine itself
```

If the machine already has a clone (you are re-running it), update it and start from the folder above it, so the command is the same:

```bash
cd ~/instab && git pull && cd ~ && instab/scripts/aws_batch.sh configs/batches/dataset.toml
```

**Connected through Session Manager (`ssm-user`)?** The batch runs in its own session, so it should survive disconnecting, but this has not been checked with SSM yet. The first time, disconnect, reconnect after a minute, and check that `tail ~/instab-batch.log` is still moving.

**After the first wave.** Once `status` shows the seed-0 runs done (about 100 runs, at most about £260), it is worth labelling them (`python analysis/label_runs.py <downloaded runs>/dataset --out datasets/wave0`) and checking each family's band (docs/RUNBOOK.md section 6). If a family never fails, or always fails at once, narrow its grid in `configs/sweeps/dataset.toml` and push. Runs already done keep their results, and new grid points get new run ids. Nothing needs to change for the batch to carry on.

The results are in the same place and layout as any other run, so the analysis tools read them directly: `python analysis/plot_run.py dataset/A-8-s0`.

| To change... | batch setting | e.g. |
| --- | --- | --- |
| **how many runs one machine trains** | `runs_per_machine` (0 = until none are left or the deadline) | `runs_per_machine=3` |
| **which runs** | `sweeps` (spec files in [configs/sweeps/](configs/sweeps)), `only` (regex on run ids) | `only='^A-'` |
| **how long a machine may live** | `deadline_hours` (hours after boot; 0 = no limit) | `deadline_hours=20` |
| **the most the batch may cost** | `budget_gbp` (0 = no limit), priced with `instance_prices` | `budget_gbp=600` |
| which runs come first | `order` (`by_seed`: waves of seeds; `listed`: file order) | `order=listed` |
| runs at the same time per GPU | `runs_per_gpu` | `runs_per_gpu=2` |
| upload checkpoints and dense dumps too | `upload_snapshots` | `upload_snapshots=false` |
| stop starting runs after a time | `max_hours` (0 = no limit) | `max_hours=10` |
| leave the machine on at the end | `shutdown` | `--no-shutdown` |
| skip the determinism check | `determinism_check_steps` | `determinism_check_steps=0` |

To change a setting for one machine, add it to the command (`... dataset.toml deadline_hours=20`); `batch.py plan` takes the same. To change it for every machine, edit the batch file and push. For a new set of runs, write a sweep spec and copy the batch file to point at it. To rehearse the whole thing on a laptop, with a local folder instead of S3: `scripts/aws_batch.sh configs/batches/tiny_cpu.toml --foreground`.

#### What the machine needs

- **A GPU instance and an AMI with the NVIDIA driver ≥ 570**: g6.xlarge or g6.2xlarge (L4), or g5.xlarge (A10G), with an AWS Deep Learning Base GPU AMI (Ubuntu 24.04). Take whichever is available; one dataset can mix them. Bitwise replay only holds on the GPU type a run was trained on, so replay each run on its own type (`env.json`, or the `gpu` column of `runs.parquet`, says which). g6.xlarge and g6.2xlarge have the same GPU.
- **A freshly launched machine.** `deadline_hours` counts from boot, so a machine that has been up for a while has less of its 24 h left (the command refuses one with under 2 h).
- **A root volume of about 100 GB** (the command needs at least 30 GB free).
- **An IAM role** (instance profile) that can `s3:ListBucket`, `s3:GetObject`, `s3:PutObject` and `s3:DeleteObject` on the bucket. No keys are stored on the machine.
- **Shutdown behaviour.** *Stop* (the EC2 default) keeps the disk, which is charged until you terminate the instance. *Terminate* deletes everything. Every run is in S3 before the machine shuts down, so *Terminate* is fine once a first machine has worked. `status` reports any upload that failed.
- If the repository is private, `git clone` asks for a GitHub username and a personal access token. That happens before anything is detached.

### One run by hand on a GPU machine

The batch above is how the dataset is made. To train a single run on an AWS machine yourself (useful the first time), follow the step-by-step walkthrough in [RUNBOOK §2](docs/RUNBOOK.md#2-first-run-on-an-aws-gpu-box): bash and tmux, install, test, prepare the data, train, label, copy the results to S3, stop the instance. In short:

```bash
./setup.sh gpu && source .venv/bin/activate
python -m pytest -q -m "not slow"                      # about 2 minutes
python scripts/prepare_data.py                         # or download a prepared copy from s3://<bucket>/data/
python scripts/train.py --run-id first-base --dry-run  # check the plan, then drop --dry-run
aws s3 sync runs/first-base s3://<bucket>/runs/first-base
```

### Try everything on a laptop first

Setup and details for Windows, macOS and Linux: [docs/LOCAL_TRAINING.md](docs/LOCAL_TRAINING.md).

```bash
python scripts/make_synthetic_data.py                                       # a tiny fake dataset
python scripts/train.py --config configs/tiny_cpu.toml --run-id hello       # ~30 s on a CPU
python analysis/label_runs.py runs/hello --out datasets/hello
```

## How the code fits together

Two halves meet only at the **run directory** ([layout](docs/DATASET.md#run-directory)): training writes it, analysis only reads it, so work on the analysis never needs changes to training. The design rules (a run is a pure function of its config, telemetry never changes numerics, labels are computed offline) are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#design-principles).

```text
configs/*.toml ─► instab/config.py ─► instab/trainer.py ─┬─► runs/<run>/stats/*.parquet   per-step telemetry (the dataset)
                                        │                ├─► runs/<run>/checkpoints/*.pt  for resume and bitwise replay
  data.py: batch(step) ─────────────────┤                └─► runs/<run>/status.json, events.jsonl, train.log
  model.py + fp8.py + optim.py ─────────┘                              │
  sweep.py / batch.py: many runs, many machines                        ▼
                                              analysis/: labels.json, runs.parquet, plots, snapshot metrics
```

**Training library** ([instab/](instab/); one module per concern, more in [ARCHITECTURE.md](docs/ARCHITECTURE.md#modules)):

| File | What it does |
| --- | --- |
| [config.py](instab/config.py) | The settings: dataclasses, TOML files with `inherit`, `section.key=value` overrides, allowed values (`ALLOWED`), `trajectory_hash` |
| [trainer.py](instab/trainer.py) | The training loop: schedules, one host sync per step, online stop conditions, resume, hooks, `Trainer.plan()` |
| [model.py](instab/model.py) | nanoChat GPT with switches for the failure families and telemetry taps ([MODEL.md](docs/MODEL.md)) |
| [fp8.py](instab/fp8.py) | Emulated (or hardware) FP8 linear layers; telemetry from inside the quantiser ([ARCHITECTURE.md#fp8](docs/ARCHITECTURE.md#fp8)) |
| [optim.py](instab/optim.py) | nanoChat's Muon + AdamW, single GPU |
| [attention.py](instab/attention.py) | Attention backends (FA3, SDPA) and attention-logit statistics |
| [data.py](instab/data.py) | Memory-mapped tokens; `batch(step, micro)` is a pure function of the step; data shocks; synthetic data |
| [telemetry.py](instab/telemetry.py) | The per-tensor statistics (`STAT_COLS`), the collector and the Parquet writer/reader |
| [checkpoint.py](instab/checkpoint.py) | Checkpoints, retention, fingerprints, the pre-failure ring buffer |
| [replay.py](instab/replay.py) | Re-run any window from a checkpoint, check it bit for bit, attach hooks, dump full tensors |
| [sweep.py](instab/sweep.py) | Expand a sweep spec into run configs; a restart-safe queue for one machine |
| [batch.py](instab/batch.py) | Many AWS machines: claim runs in S3, train, upload, report progress and spend ([DECISIONS D16](docs/DECISIONS.md)) |
| [common.py](instab/common.py), [tokenizer.py](instab/tokenizer.py) | Paths, devices, determinism, environment capture; the BPE tokenizer |

**Command-line tools** ([scripts/](scripts/); each one's `--help` repeats its docstring): [train.py](scripts/train.py) (one run), [prepare_data.py](scripts/prepare_data.py) (datasets), [sweep.py](scripts/sweep.py) (many runs on one machine), [batch.py](scripts/batch.py) and [aws_batch.sh](scripts/aws_batch.sh) (many machines), [check_determinism.py](scripts/check_determinism.py), [replay.py](scripts/replay.py), [make_synthetic_data.py](scripts/make_synthetic_data.py).

**Settings** ([configs/](configs/)): [base.toml](configs/base.toml) lists every training setting; [example.toml](configs/example.toml) is one to copy; [sweeps/](configs/sweeps/) say which runs exist (start with [pilot_lr.toml](configs/sweeps/pilot_lr.toml), a short example); [batches/](configs/batches/) say which machines train them ([dataset.toml](configs/batches/dataset.toml) explains every batch setting).

**Analysis** ([analysis/](analysis/); laptop only, details in [ANALYSIS.md](docs/ANALYSIS.md#11-writing-your-own-analysis)): [labels.py](analysis/labels.py) (did a run fail, how, when), [dataset.py](analysis/dataset.py) (the run-level tables), [snapshots.py](analysis/snapshots.py) (metrics from full weight snapshots), [common.py](analysis/common.py) and [settings.toml](analysis/settings.toml) (S3 access, figure helpers), and the tools [label_runs.py](analysis/label_runs.py), [plot_run.py](analysis/plot_run.py), [plot_updates.py](analysis/plot_updates.py).

**Tests** ([tests/](tests/)): `python -m pytest -q` (1-2 minutes on a CPU). [test_train_replay.py](tests/test_train_replay.py) holds the invariants: bitwise replay, resume equals uninterrupted, telemetry does not change numerics.

## Documentation

| Doc | What it covers |
| --- | --- |
| [PLAN.md](PLAN.md) | The research plan: goals, research questions, phases (written by the project lead; updates marked) |
| [configs/base.toml](configs/base.toml) | Every training setting, explained |
| [configs/batches/dataset.toml](configs/batches/dataset.toml) | The whole dataset, and every batch setting (many runs on AWS machines, one command each), explained |
| [docs/MODEL.md](docs/MODEL.md) | The model explained from scratch, with a diagram showing where every recorded tensor sits |
| [docs/ANALYSIS.md](docs/ANALYSIS.md) | Laptop setup from scratch (Windows, macOS, Linux; AWS sign-in) and the analysis tools: fetching, plotting and labelling runs, metrics from full snapshots |
| [docs/LOCAL_TRAINING.md](docs/LOCAL_TRAINING.md) | Tiny training runs and the tests on a laptop |
| [docs/RUNBOOK.md](docs/RUNBOOK.md) | The first run on an AWS GPU box step by step, data, the determinism check, sweeps, batches on AWS, replay, syncing, troubleshooting |
| [docs/DATASET.md](docs/DATASET.md) | What a run writes, the label definitions, how not to leak the answer into features |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | How the code fits together |
| [docs/BUDGET.md](docs/BUDGET.md) | Compute and storage estimates against the £1000 budget |
| [docs/DECISIONS.md](docs/DECISIONS.md) | Engineering decisions, and where and why we differ from PLAN.md |
| [docs/UPSTREAM.md](docs/UPSTREAM.md) | The nanoChat version we started from and what we changed |
