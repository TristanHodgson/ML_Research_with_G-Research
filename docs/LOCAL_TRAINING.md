# Training and testing on your laptop

A laptop can't train the real models (about 50M parameters on ClimbMix, which needs an AWS GPU machine: see the README's "First run on an AWS GPU box" and [RUNBOOK.md](RUNBOOK.md)). It can train **tiny models on a synthetic dataset** in seconds. Use them to check that a code or config change works before paying for GPU time, and to run the tests.

Works on Windows, macOS (Apple silicon) and Linux.

## Setup

Follow [ANALYSIS.md](ANALYSIS.md) steps 3, 4 and 6: a terminal, Python 3.11+ and Git, then the code and its environment. You don't need AWS for anything here.

Then, in every new terminal, from the project folder:

```bash
source .venv/bin/activate            # Windows: .\.venv\Scripts\Activate.ps1
```

✅ **Check:** `python -c "import torch, instab, pytest; print('ok')"` prints `ok`.

## 1. Make the synthetic dataset (once)

```bash
python scripts/make_synthetic_data.py
```

This writes a tiny fake token dataset (500k tokens, 512-token vocabulary) to `~/.cache/instab/synthetic` (Windows: `C:\Users\<you>\.cache\instab\synthetic`). To put it somewhere else, set `INSTAB_DATA_DIR` first (`export INSTAB_DATA_DIR=/path` on macOS/Linux, `$env:INSTAB_DATA_DIR = "D:\data"` in PowerShell), in every terminal you train from.

## 2. Train a tiny model

```bash
python scripts/train.py --config configs/tiny_cpu.toml --run-id hello
```

This takes about 30 seconds on a CPU: a 2-layer model, 200 steps, with the same FP8 emulation, telemetry and checkpoints as the real runs. Output goes to `runs/hello/` (layout in [DATASET.md](DATASET.md#run-directory)).

Change any setting with `section.key=value`:

```bash
python scripts/train.py --config configs/tiny_cpu.toml --run-id hot optim.lr_scale=30      # a run likely to spike
python scripts/train.py --config configs/tiny_cpu.toml --run-id x --dry-run                # print the plan, don't train
python scripts/train.py --config configs/tiny_cpu.toml --show-config                       # every setting and its allowed values
python scripts/train.py --resume runs/hello                                                # continue an interrupted run
```

Every setting is explained in [configs/base.toml](../configs/base.toml), and the README's "To change..." table lists the common ones.

## 3. Look at it

```bash
python analysis/plot_run.py runs/hello                 # plots in plots/hello/
python analysis/label_runs.py runs/hello --out datasets/hello
```

These are the same tools used for the AWS runs. [ANALYSIS.md](ANALYSIS.md#8-plot-a-run) explains the output.

`analysis/plot_updates.py` needs several full snapshots. A healthy run only keeps its first and last checkpoint, so keep them all for this:

```bash
python scripts/train.py --config configs/tiny_cpu.toml --run-id snaps checkpoint.every=10 checkpoint.retention=all
python analysis/plot_updates.py runs/snaps             # update coherence over 10-step intervals
```

[ANALYSIS.md](ANALYSIS.md#9-full-snapshots-how-the-weights-moved) explains what it shows.

## 4. Run the tests

```bash
python -m pytest -q -m "not slow"      # about a minute
python -m pytest -q                    # everything, a minute or two
```

Expect everything to pass, with a couple of tests skipped: they need an NVIDIA GPU with FP8 support.

## Notes

- Tiny runs are for checking that code works, not for results: the synthetic data has no structure worth learning, and a 2-layer model doesn't fail the way the real ones do.
- `runs/`, `datasets/` and `plots/` are ignored by git. Delete runs you don't need whenever you like.
- Before changing anything in `instab/`, read the design principles in [ARCHITECTURE.md](ARCHITECTURE.md#design-principles) (a run is a pure function of its config, telemetry must not change numerics, labels are offline). The tests check most of them.
