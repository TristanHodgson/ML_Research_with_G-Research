# Analysing runs on your laptop

This guide sets up a laptop to look at the runs we train on AWS: fetching them from the team bucket, plotting validation loss, amax and the other signals, computing metrics from the full weight snapshots, and labelling runs. It works on **Windows, macOS and Linux** and starts from nothing. It needs no GPU.

All the analysis code is in the `analysis/` folder. Nothing there changes how a model trains, so working on it never needs changes to the training code (`instab/`, `scripts/`, `configs/`); [step 11](#11-writing-your-own-analysis) shows how it fits together.

Training is covered elsewhere: tiny test runs on a laptop in [LOCAL_TRAINING.md](LOCAL_TRAINING.md), and the real runs on an AWS GPU machine in the [README](../README.md#6-generate-the-dataset-on-aws-one-command-per-machine) and [RUNBOOK.md](RUNBOOK.md).

| Step | What | Time |
| --- | --- | --- |
| [1](#1-what-you-need) | What you need | – |
| [2](#2-sign-in-to-aws-and-set-up-mfa) | Sign in to AWS and set up MFA (once) | 10 min |
| [3](#3-open-a-terminal) | Open a terminal | 1 min |
| [4](#4-install-the-aws-cli-python-and-git) | Install the AWS CLI, Python and Git | 10 min |
| [5](#5-log-in-from-the-command-line) | Log in from the command line | 5 min |
| [6](#6-get-the-code-and-install-it) | Get the code and install it | 5 min |
| [7](#7-check-the-scripts-can-reach-the-bucket) | Check the scripts can reach the bucket | 1 min |
| [8](#8-plot-a-run) | Plot a run | – |
| [9](#9-full-snapshots-how-the-weights-moved) | Full snapshots: how the weights moved | – |
| [10](#10-label-runs) | Label runs | – |
| [11](#11-writing-your-own-analysis) | Writing your own analysis | – |
| [12](#12-every-day) | Every day | – |
| [13](#13-troubleshooting) | Troubleshooting | – |

Each step ends with ✅ **Check**. If you've already done a step (for example while following the AWS lab's getting-started guide), check it and move on.

## 1. What you need

- Your **AWS username** from your mentor (e.g. `jane.doe.ext`) and a **one-time password**, sent to you separately.
- Nothing to look up about the team: we are team **t05**, and the scripts already point at our bucket, `research-edge-t05-data-157970769766`.
- An **authenticator app** on your phone: Microsoft Authenticator, Google Authenticator, Authy or 1Password.
- A laptop you can install software on:
  - **Windows** 10 or 11 (64-bit);
  - **macOS** 12 or newer on **Apple silicon** (M1 or later). Intel Macs can't run it: PyTorch no longer makes builds for them;
  - **Linux**, 64-bit (x86_64).
- About 3 GB of free disk space.

> 🔒 You will **never** be sent AWS access keys, and you never need them. If anyone sends you keys or a file with secrets, don't use it, and tell the platform contact (Peter Wianecki).

## 2. Sign in to AWS and set up MFA

MFA (multi-factor authentication) means signing in needs your password **and** a 6-digit code from your phone. Nothing works without it, including the command-line login in step 5.

1. Open **https://157970769766.signin.aws.amazon.com/console**.
2. "Sign in as IAM user": the account ID `157970769766` is filled in. Enter your **username** and **one-time password**.
3. Choose a new password: at least 15 characters, with upper and lower case, a number and a symbol. Keep it in a password manager. It expires every 90 days, and AWS asks for a new one at sign-in.
4. The console home page opens. "Access denied" panels are normal: you can only use a few services.
5. Set up MFA:
   1. Click your **username** (top right), then **Security credentials**.
   2. Under **Multi-factor authentication (MFA)**, click **Assign MFA device**.
   3. **Device name:** type **exactly your username** (e.g. `jane.doe.ext`). Any other name is refused.
   4. Choose **Authenticator app**, then **Next**.
   5. Click **Show QR code** and scan it with your phone app.
   6. Type two codes in a row from the app (code 1, wait for it to change, code 2), then **Add MFA**.
6. **Sign out** (top right menu) and sign in again, this time with an MFA code.
7. Set the Region (top right) to **Europe (London) eu-west-2**.

✅ **Check:** after signing in again with your MFA code, the top bar shows your username and **London**.

## 3. Open a terminal

| Laptop | How | Notes |
| --- | --- | --- |
| **Windows** | Press **Start**, type **PowerShell**, open **Windows PowerShell** (or **Terminal**) | Use PowerShell for every Windows command in this guide |
| **macOS** | Press **⌘ + Space**, type **Terminal**, press Enter | |
| **Linux** | **Ctrl + Alt + T**, or open "Terminal" from your apps | |

Commands are given for macOS/Linux and Windows where they differ. Paste with Ctrl+Shift+V (Linux), ⌘V (macOS), or right-click / Ctrl+V (Windows).

## 4. Install the AWS CLI, Python and Git

You need:

- the **AWS CLI**, version **2.32 or newer** (older versions don't have `aws login`);
- **Python 3.11 or newer** (3.13 recommended);
- **Git**.

### Windows

Run in PowerShell, and accept the installer windows that appear:

```powershell
# AWS CLI
msiexec.exe /i https://awscli.amazonaws.com/AWSCLIV2.msi
# Python 3.13 and Git
winget install -e --id Python.Python.3.13
winget install -e --id Git.Git
# Allow scripts for your user (needed to activate the Python environment in step 6), once
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

No `winget`? Download Python from https://www.python.org/downloads/windows/ (tick **Add python.exe to PATH** in the installer) and Git from https://git-scm.com/downloads/win.

### macOS

```bash
# AWS CLI (asks for your Mac password)
curl -o AWSCLIV2.pkg https://awscli.amazonaws.com/AWSCLIV2.pkg && sudo installer -pkg AWSCLIV2.pkg -target /
# Git (choose Install in the pop-up)
xcode-select --install
```

Python: download the macOS installer for Python 3.13 from https://www.python.org/downloads/macos/ and run it. If you use [Homebrew](https://brew.sh), `brew install python@3.13` works too.

### Linux

```bash
# AWS CLI (AWS's install script; installs for your user into ~/.local/bin)
curl -fsSL https://awscli.amazonaws.com/v2/install.sh | bash
```

If `aws` isn't found in a new terminal, run `export PATH="$HOME/.local/bin:$PATH"` and add that line to your `~/.bashrc` (or `~/.zshrc`). For other installers and ARM laptops, see https://docs.aws.amazon.com/cli/latest/userguide/getting-started-install.html.

Python and Git come from your distribution's package manager:

| Distribution | Command |
| --- | --- |
| Ubuntu / Debian | `sudo apt update && sudo apt install -y python3 python3-venv python3-pip git` |
| Fedora | `sudo dnf install -y python3 python3-pip git` |
| Arch / Manjaro | `sudo pacman -S --needed python python-pip git` |

If your distribution's Python is older than 3.11 (`python3 --version`; Ubuntu 22.04 has 3.10), install a newer one alongside it (Ubuntu: `sudo apt install python3.12 python3.12-venv`) and use it in step 6.

### Check

**Close the terminal and open a new one** so it finds the new tools, then:

```bash
aws --version          # aws-cli/2.32 or higher
python3 --version      # Windows: python --version. 3.11 or newer
git --version
```

✅ **Check:** each command prints a version, and the AWS CLI's starts with `aws-cli/2.` followed by **32 or higher**.

## 5. Log in from the command line

This creates an AWS profile called `research-edge` and logs it in through your browser. Nothing secret is stored: the login expires after at most 12 hours.

```bash
aws configure set region eu-west-2 --profile research-edge
aws login --profile research-edge
```

A browser window opens. If it asks how to sign in, choose IAM user. Enter account **157970769766**, your username, password and **MFA code**, approve the request, and go back to the terminal.

> If you have already run the AWS lab's setup script (`setup-research-edge.sh` / `.ps1`), the profile exists: just run `aws login --profile research-edge`.

✅ **Check:**

```bash
aws sts get-caller-identity --profile research-edge
aws s3 ls s3://research-edge-t05-data-157970769766/ --profile research-edge
```

The first prints your user (its `Arn` ends with your username). The second lists your team's bucket, or prints nothing if it's still empty. An error means a problem: see [Troubleshooting](#13-troubleshooting).

## 6. Get the code and install it

Get the code:

```bash
git clone https://github.com/TristanHodgson/ML_Research_with_G-Research.git instab
cd instab
```

If the repository is private, `git clone` asks for your GitHub username and a personal access token as the password (GitHub: Settings → Developer settings → Personal access tokens).

Create a Python **virtual environment** (a private folder of packages, `.venv`, inside the project) and install into it. torch is installed first, from PyTorch's CPU-only index: a plain `pip install torch` would download a 3 GB build for NVIDIA GPUs.

**macOS / Linux**

```bash
./setup.sh cpu                       # or, for a specific Python: PYTHON=python3.12 ./setup.sh cpu
source .venv/bin/activate
```

**Windows (PowerShell)**

```powershell
py -3.13 -m venv .venv               # or: python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev,analysis]"
```

This takes a few minutes. After activation your prompt starts with `(.venv)`.

**Activate the environment in every new terminal**, from the `instab` folder, before running the scripts: `source .venv/bin/activate` (macOS/Linux) or `.\.venv\Scripts\Activate.ps1` (Windows). `deactivate` leaves it. Editors like VS Code pick up `.venv` automatically.

✅ **Check:**

```bash
python -c "import torch, pandas, matplotlib, instab, analysis; print('ok', torch.__version__)"
```

prints `ok 2.11.0` (with `+cpu` on Windows and Linux).

## 7. Check the scripts can reach the bucket

The scripts already point at our team's bucket (`bucket` in `analysis/settings.toml`), so there is nothing to set up:

```bash
python analysis/plot_run.py --list
```

✅ **Check:** it lists the runs in `s3://research-edge-t05-data-157970769766/runs/` (or says there are none yet).

## 8. Plot a run

```bash
python analysis/plot_run.py --list                          # which runs the bucket holds
python analysis/plot_run.py first-base                      # one run; sweeps look like pilot_lr/r007
python analysis/plot_run.py first-base --steps 1500 2200    # zoom to a step range
python analysis/plot_run.py first-base --no-sync            # use the copy already downloaded (no AWS needed)
python analysis/plot_run.py first-base --dpi 300            # sharper PNGs; --format svg or pdf for vector files
python analysis/plot_run.py first-base --show               # also open the figures in a window
```

On Windows, `python analysis\plot_run.py ...` works the same way.

**Choosing the run.** Pass it as above, or set `run = "..."` in `analysis/settings.toml` and run `python analysis/plot_run.py` alone. Every setting in that file (bucket, AWS profile, folders, resolution, zoom) can be overridden with the matching flag; `python analysis/plot_run.py --help` lists them. All the analysis scripts share these settings and flags.

**What it does:**

1. It downloads the run from `s3://research-edge-t05-data-157970769766/runs/<run>/` to `runs/from_s3/`, **without** the checkpoints and dense dumps, which are gigabytes (step 9 uses them). Later calls fetch only new files, so re-running it while a job is still training updates the plots.
2. It finds loss spikes, divergence and the first NaN, using the same labeller as the dataset (`analysis/labels.py`).
3. It writes the figures to `plots/<run>/`:

| File | Shows |
| --- | --- |
| `overview.png` | Every candidate signal on one time axis, with failure events marked |
| `val_loss.png` | Validation loss against the training loss; minimum and last value labelled |
| `amax.png` | absmax of every FP8 quantiser input (activations, weights, gradients): each tensor faintly, plus the max and median |
| `amax_heatmap.png` | The same as tensor × step, in execution order: which layer grows first |
| `fp8.png` | Saturated fraction, underflow fraction and quantisation error (FP8 runs only) |
| `attention.png` | Attention logit max and entropy, residual RMS and channel ratio, per layer |
| `optimizer.png` | Grad norm, update ratio, parameter norm, worst-micro-batch loss gap, learning rate |
| `signals.csv` | The numbers behind the plots: one row per step, one column per signal |

Open them with your file browser, or `open plots/first-base/overview.png` (macOS), `start plots\first-base\overview.png` (Windows), `xdg-open plots/first-base/overview.png` (Linux).

**Event markers:** orange band = loss spike, purple dashed = divergence, red = first NaN, black dotted = `t_fail` (the failure onset, which is what we want to predict). Spikes and divergence in the first 100 steps are deliberately ignored (`warmup_ignore` in `analysis/labels.py`).

You can also plot a run directory you already have locally: `python analysis/plot_run.py path/to/run`.

### Looking at the bucket in a browser

The S3 console's bucket list shows an error ("You don't have permission to list buckets"): listing all buckets is blocked in the shared account. Open your bucket directly instead, signed in as in step 2:

`https://s3.console.aws.amazon.com/s3/buckets/research-edge-t05-data-157970769766?region=eu-west-2`

Good to know about the bucket:

- Everyone in your team shares it, so use a folder per person or per experiment.
- It keeps old versions of files for **30 days**, so overwritten or deleted files can be recovered within that time.
- Storage costs about 2–3 US cents per GB per month, from the team budget.

## 9. Full snapshots: how the weights moved

The telemetry behind step 8 is a dozen summary numbers per tensor per step. A run also keeps **full snapshots**: every weight, saved at a few points in training. Anything that needs whole tensors (how a matrix moved, its shape, its spectrum) can be computed from them afterwards, without re-training.

| Snapshot | When | File in the run folder |
| --- | --- | --- |
| Checkpoint | step 0, every 1000 steps, the last step, and every 100 steps in the 500 before a failure | `checkpoints/ckpt_SSSSSS.pt` (~0.36 GB each) |
| Ring buffer | the last few steps before a NaN (failed runs only) | `dense/dense_TTTTTT.pt` |
| Replay | any window you ask for, recreated on the GPU machine (below) | `dense/replay/dense_TTTTTT.pt` |

```bash
python analysis/plot_updates.py first-base                      # also downloads the snapshots: ~1.4 GB for a healthy run
python analysis/plot_updates.py first-base --steps 1000 2000    # only the snapshots in a step range
python analysis/plot_updates.py first-base --no-sync            # use what is already downloaded
```

It writes `update_coherence.png` and `update_coherence.csv` (one row per interval and tensor) to `plots/<run>/`.

**Update coherence** compares two snapshots, at steps a and b, of the same weight matrix W:

$$\text{coherence} = \frac{\lVert W_b - W_a \rVert}{\lVert \Delta W_a \rVert + \lVert \Delta W_{a+1} \rVert + \dots + \lVert \Delta W_{b-1} \rVert}$$

The top is how far the matrix ended up from where it was, which needs both snapshots. The bottom is how far it travelled to get there: the sum of every step's update size, from the telemetry. Neither source gives the ratio on its own. It lies between 0 and 1:

| Coherence | Means |
| --- | --- |
| near 1 (dotted line) | every step pushed the same way: steady drift, e.g. weights growing without limit |
| near 1/√n over n steps (dashed line) | the steps were as uncorrelated as a random walk: noise |
| well below the dashed line | successive updates cancelled out: oscillation, as when the learning rate is too high |

The figure shows all parameters together, then each kind of block matrix (one line per layer), then the embeddings and output layer, with step 8's event markers. Each value is drawn across the interval it covers.

What it looks like before a real failure is still an open question. On tiny CPU runs, Muon's momentum keeps 10-step coherence around 0.6–0.7, and AdamW's block matrices sit higher, around 0.8–0.9. The pilot runs can answer it: every failed run keeps checkpoints 100 steps apart for the 500 steps before it stopped.

**Finer snapshots.** A healthy run keeps checkpoints 1000 steps apart. To see a window in more detail, recreate it on the GPU machine. This needs the training data and the same GPU type as the run, and checks every step against the record as it goes:

```bash
python scripts/replay.py runs/first-base --start 1500 --end 1600 --dump-dense --params-only   # ~0.16 GB per step
aws s3 sync runs/first-base s3://$BUCKET/runs/first-base --region $REGION                      # as in RUNBOOK.md section 2
```

Then, on the laptop, `python analysis/plot_updates.py first-base --steps 1500 1600` gives 10-step intervals. `--min-steps` (default 10) merges snapshots closer together than that, because over a single step coherence is 1 by definition.

## 10. Label runs

`label_runs.py` labels a set of runs (outcome, failure mode, `t_fail`, spikes, mechanism scores) and builds the dataset tables. Give it run folders, or folders that **directly** contain run folders (it doesn't search deeper). Downloaded runs are in `runs/from_s3/research-edge-t05-data-157970769766/runs/`, where `plot_run.py` prints the exact path on its `run` line:

```bash
B=runs/from_s3/research-edge-t05-data-157970769766/runs
python analysis/label_runs.py $B --out datasets/mine                 # every downloaded top-level run
python analysis/label_runs.py $B/pilot_lr --out datasets/pilot_lr    # every run of one sweep
python -c "import pandas as pd; print(pd.read_parquet('datasets/mine/runs.parquet').T)"
```

On Windows, set the folder with `$B = "runs\from_s3\research-edge-t05-data-157970769766\runs"` and use `$B` the same way. To download every run of a sweep first, plot one of them, or sync the sweep folder: `aws s3 sync s3://research-edge-t05-data-157970769766/runs/pilot_lr runs/from_s3/research-edge-t05-data-157970769766/runs/pilot_lr --exclude "*/checkpoints/*" --exclude "*/dense/*" --profile research-edge`.

It writes `labels.json` into each run folder, and `runs.parquet`, `events.parquet`, `mechanisms.parquet` and `label_config.json` into `--out`. The columns are explained in [DATASET.md](DATASET.md). It runs offline in seconds, so rerun it whenever the label definitions change.

To fetch a dataset someone already built on AWS (replace `first` with its name):

```bash
aws s3 sync s3://research-edge-t05-data-157970769766/datasets/first datasets/first --profile research-edge
```

`runs/`, `datasets/` and `plots/` are ignored by git: nothing you download or plot gets committed.

## 11. Writing your own analysis

| In `analysis/` | What it holds |
| --- | --- |
| `labels.py` | the label definitions: spikes, divergence, NaN, `t_fail`, mechanism scores |
| `dataset.py` | labels many runs and builds the run-level tables; `load_stats(run)` reads one run's telemetry |
| `snapshots.py` | finds and loads full snapshots; `update_coherence` is a worked example of a snapshot metric |
| `common.py` | settings, fetching runs from S3, and figure helpers shared by the scripts |
| `plot_run.py`, `plot_updates.py`, `label_runs.py` | the command-line tools in steps 8–10 |
| `settings.toml` | bucket, AWS profile, folders, figure format |

The same code works in Python or a notebook, once the environment is active:

```python
import torch
from analysis.dataset import load_stats
from analysis.snapshots import find_snapshots, load_params

run = "runs/from_s3/research-edge-t05-data-157970769766/runs/first-base"
scalars, tensors = load_stats(run)                  # per-step telemetry; DATASET.md lists the columns
snaps = find_snapshots(run)                         # [Snapshot(step=0, ...), Snapshot(step=1000, ...), ...]
w = load_params(snaps[-1])["transformer.h.3.attn.c_q.weight"]
torch.linalg.matrix_norm(w.float(), ord=2)          # e.g. its largest singular value at the last snapshot
```

- **A new snapshot metric:** follow `update_coherence` in `snapshots.py`. Walk through the snapshots in step order, load each one's parameters and compare them.
- **A new command-line tool:** start from `common.parser()`, so that it takes the same settings and flags as the others.
- **New label definitions:** change `labels.py`, then rerun `label_runs.py` (step 10). Labels are computed from what the runs recorded, so nothing needs re-training.
- **Tests:** add them to `tests/test_analysis.py`; `python -m pytest -q tests/test_analysis.py` takes about 20 seconds.
- Classifier features must follow the [leakage rules](DATASET.md#leakage-rules).

## 12. Every day

```bash
cd instab                                  # wherever you cloned it
source .venv/bin/activate                  # Windows: .\.venv\Scripts\Activate.ps1
aws login --profile research-edge          # a browser opens: password and MFA code; lasts up to 12 hours
git pull                                   # the latest code
```

If `git pull` brought new dependencies or a new package folder (as when `analysis/` arrived), reinstall once with `python -m pip install -e ".[dev,analysis]"`. Without it you get `No module named 'analysis'`.

**Rules** (from the AWS lab):

- 🔒 Never share your password or MFA codes, never put secrets in files, never ask for or use access keys.
- 🗂️ Keep data in your team bucket. Personal, confidential or licensed data needs your team mentor's approval first.
- 🚫 "Access denied" means a guardrail. Don't try to get around it: ask your team's mentor if you need more.
- 🤝 Don't touch, or try to look at, anything that isn't your team's.

**Help:** project questions and approvals go to your team's mentor. Sign-in and platform problems go to Peter Wianecki: include the command you ran, the full error (no secrets) and the time.

## 13. Troubleshooting

**AWS**

| Problem | Fix |
| --- | --- |
| Browser shows **"400 Bad Request"** during `aws login` | MFA isn't set up, or you signed in to the console without it. Set up MFA (step 2, device name = your username), **sign out of the console**, sign in again with your MFA code, then retry |
| `aws login`: unknown command | Your AWS CLI is older than 2.32: reinstall it (step 4) |
| `aws: command not found` / `The AWS CLI isn't installed` | Open a new terminal after installing. Linux: add `~/.local/bin` to your PATH (step 4) |
| `ExpiredToken`, "credentials expired", `Unable to locate credentials` | `aws login --profile research-edge` |
| "this is not a research-edge user", or the wrong account | You signed in with a different AWS login in the browser. Sign out of the AWS console, then `aws login --profile research-edge` again |
| `AccessDenied` on the bucket | You can only read your own team's bucket: check `bucket` in `analysis/settings.toml` is the t05 bucket and that you used `--profile research-edge` |
| S3 console: "You don't have permission to list buckets" | Expected: use the direct bucket link (step 8) |

**Python and the scripts**

| Problem | Fix |
| --- | --- |
| `No module named instab` / `torch` / `matplotlib` | The environment isn't active: activate it (step 6) from the `instab` folder |
| `No module named 'analysis'` | The environment predates the `analysis/` folder: `python -m pip install -e ".[dev,analysis]"`, once |
| Windows: `Activate.ps1 cannot be loaded because running scripts is disabled` | `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned`, once |
| Windows: `py` or `python` not found, or opens the Microsoft Store | Reinstall Python with **Add python.exe to PATH** ticked, open a new terminal |
| `./setup.sh: Permission denied` | `bash setup.sh cpu` |
| `need Python >= 3.11` | Install a newer Python (step 4) and run `PYTHON=python3.12 ./setup.sh cpu` (Windows: `py -3.13 -m venv .venv`) |
| Ubuntu/Debian: `ensurepip is not available` | `sudo apt install python3-venv` (or `python3.12-venv`), delete `.venv` and redo step 6 |
| pip tries to download a ~3 GB torch, or `No matching distribution found for torch==2.11.0` | The torch line didn't use the CPU index, or the machine is an Intel Mac / 32-bit (not supported). Delete `.venv` and redo step 6 |
| `No bucket set` | `bucket` in `analysis/settings.toml` was emptied: set it back to `"research-edge-t05-data-157970769766"` |
| `No telemetry (stats/) at s3://...` | Wrong run name: check with `--list`. A run that has only just started has no data until its first checkpoint is uploaded |
| `--show` opens no window | Open the files in `plots/<run>/` instead. On Linux, installing `python3-tk` adds window support |
| `... has 1 snapshot(s) in range; at least two are needed` | The run (or the `--steps` range) has fewer than two snapshots: widen the range, or make more with `scripts/replay.py` (step 9) |
| The downloads fill your disk | `runs/from_s3/` is only a cache: delete any run folder in it, and it is fetched again when needed. Snapshots are the big part: use `--steps` with `plot_updates.py` |

For anything else, the AWS lab's `docs/troubleshooting.md` covers sign-in and platform problems.
