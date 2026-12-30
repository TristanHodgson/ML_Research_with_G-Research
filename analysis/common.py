"""
Shared helpers for the analysis scripts: settings, fetching a run from S3, and figure styling.

Settings live in analysis/settings.toml. Every script accepts the same flags to override them (`parser`),
and adds its own.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.labels import label_run
from analysis.snapshots import snapshot_step
from instab.common import REPO_ROOT

SETTINGS = Path(__file__).resolve().parent / "settings.toml"
DEFAULTS = {"run": "", "bucket": "", "prefix": "runs", "profile": "research-edge", "region": "eu-west-2",
            "cache_dir": "runs/from_s3", "out_dir": "plots", "format": "png", "dpi": 200, "steps": [],
            "mark_events": True}


# ----------------------------------------------------------------------------
# Settings

def parser(doc: str) -> argparse.ArgumentParser:
    """The flags every analysis script shares. A script adds its own, then passes the result to load_settings."""
    ap = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", nargs="?", help="run id under the bucket prefix, s3:// path or local run dir")
    ap.add_argument("--config", default=str(SETTINGS), help="settings file (default: analysis/settings.toml)")
    ap.add_argument("--list", action="store_true", help="list the runs in the bucket and exit")
    ap.add_argument("--bucket")
    ap.add_argument("--prefix")
    ap.add_argument("--profile")
    ap.add_argument("--region")
    ap.add_argument("--cache-dir")
    ap.add_argument("--out-dir")
    ap.add_argument("--format")
    ap.add_argument("--dpi", type=int, help="resolution of png output (default 200)")
    ap.add_argument("--steps", nargs=2, type=int, metavar=("START", "END"), help="only this step range")
    ap.add_argument("--no-sync", action="store_true", help="use the cached copy, don't contact S3")
    ap.add_argument("--no-events", action="store_true", help="don't mark spikes / NaN / divergence")
    ap.add_argument("--show", action="store_true", help="also open the figures in a window")
    return ap


def load_settings(args: argparse.Namespace) -> dict:
    """analysis/settings.toml (or --config), with the command-line flags on top."""
    s = dict(DEFAULTS)
    path = Path(args.config)
    if path.exists():
        from_file = tomllib.loads(path.read_text(encoding="utf-8"))
        unknown = set(from_file) - set(s)
        if unknown:
            raise SystemExit(f"{path}: unknown settings {sorted(unknown)}; known: {sorted(s)}")
        s.update(from_file)
    elif args.config != str(SETTINGS):
        raise SystemExit(f"settings file not found: {path}")
    for k in ("run", "bucket", "prefix", "profile", "region", "cache_dir", "out_dir", "format", "dpi", "steps"):
        if getattr(args, k) is not None:
            s[k] = getattr(args, k)
    if args.no_events:
        s["mark_events"] = False
    s["list"], s["no_sync"], s["show"] = args.list, args.no_sync, args.show
    s["bucket"] = s["bucket"] or os.environ.get("RESEARCH_EDGE_BUCKET", "")
    s["prefix"] = s["prefix"].strip("/")
    if s["steps"] and len(s["steps"]) != 2:
        raise SystemExit("steps must be [] or [start, end]")
    return s


def _abs(p: str) -> Path:
    p = Path(p).expanduser()
    return p if p.is_absolute() else REPO_ROOT / p


def out_dir(s: dict, name: str) -> Path:
    """plots/<run>/, or plots/<run>_stepsA-B/ when zoomed to a step range."""
    d = _abs(s["out_dir"]) / (name + (f"_steps{s['steps'][0]}-{s['steps'][1]}" if s["steps"] else ""))
    d.mkdir(parents=True, exist_ok=True)
    return d


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


# ----------------------------------------------------------------------------
# S3

def aws(s: dict, *args: str) -> str:
    if shutil.which("aws") is None:
        raise SystemExit("The AWS CLI isn't installed (or this terminal was opened before it was). Install AWS CLI "
                         "v2.32+ (docs/ANALYSIS.md, step 4), open a new terminal, then "
                         "`aws login --profile research-edge`. Or analyse a local run directory.")
    cmd = ["aws", *args, "--region", s["region"]]
    if s["profile"]:
        cmd += ["--profile", s["profile"]]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        err = r.stderr.strip()
        hint = ""
        if any(w in err for w in ("expired", "Unable to locate credentials", "login", "SSO", "Token")):
            hint = f"\nYour AWS login has probably expired: run `aws login --profile {s['profile'] or 'default'}`."
        elif "AccessDenied" in err:
            hint = "\nAccess denied: check the bucket name (your team's bucket only) and the profile."
        raise SystemExit(f"`{' '.join(cmd)}` failed:\n{err}{hint}")
    return r.stdout


def _need_bucket(s: dict) -> None:
    if not s["bucket"]:
        raise SystemExit(f"No bucket set: put it in {SETTINGS.relative_to(REPO_ROOT)}, pass --bucket, "
                         "or set RESEARCH_EDGE_BUCKET.")


def _ls(s: dict, url: str) -> list[tuple[str, int, str]]:
    """(last modified, size in bytes, key) of every object under an s3:// prefix."""
    out = []
    for line in aws(s, "s3", "ls", url, "--recursive").splitlines():
        parts = line.split(maxsplit=3)
        if len(parts) == 4:
            out.append((f"{parts[0]} {parts[1]}", int(parts[2]), parts[3]))
    return out


def list_runs(s: dict) -> None:
    _need_bucket(s)
    base = f"s3://{s['bucket']}/{s['prefix']}/"
    runs = [(when, key[len(s["prefix"]) + 1:] if s["prefix"] else key)
            for when, _, key in _ls(s, base) if key.endswith("/status.json")]
    if not runs:
        print(f"No runs (no status.json files) under {base}")
        return
    print(f"Runs under {base}  (last status update, run):")
    for when, run in sorted(runs):
        print(f"  {when}  {run[:-len('/status.json')]}")


def resolve_run(s: dict, snapshots: bool = False) -> tuple[Path, str]:
    """(local run directory, short name for the output folder). A run in the bucket is downloaded to the cache
    first, telemetry only; with `snapshots`, also its checkpoints and dense dumps (within s["steps"], if set)."""
    run = str(s["run"]).strip()
    if not run:
        raise SystemExit("No run given: pass one, or set `run` in analysis/settings.toml. `--list` shows them.")
    local = Path(run).expanduser()
    for cand in (local, REPO_ROOT / local):
        if (cand / "stats").is_dir() or (cand / "config.json").exists():
            return cand.resolve(), cand.resolve().name
    if local.is_absolute() or run.startswith(("~", ".")):  # a path, so never a run name in the bucket
        raise SystemExit(f"No run directory at {run}.")
    if run.startswith("s3://"):
        bucket, _, key = run[5:].partition("/")
    else:
        _need_bucket(s)
        bucket, key = s["bucket"], f"{s['prefix']}/{run}" if s["prefix"] else run
    key = key.strip("/")
    dest = _abs(s["cache_dir"]) / bucket / key
    if not s["no_sync"]:
        filters, what = ["--exclude", "checkpoints/*", "--exclude", "dense/*"], "telemetry only"
        if snapshots:
            files = []
            for _, size, k in _ls(s, f"s3://{bucket}/{key}/"):
                rel = k[len(key) + 1:]
                found = snapshot_step(rel)
                if found and (not s["steps"] or s["steps"][0] <= found[0] <= s["steps"][1]):
                    files.append((rel, size))
            filters += [x for rel, _ in files for x in ("--include", rel)]
            what = f"telemetry and {len(files)} snapshots, {sum(n for _, n in files) / 1e9:.1f} GB"
        print(f"Syncing s3://{bucket}/{key} -> {dest} ({what})")
        dest.mkdir(parents=True, exist_ok=True)
        aws(s, "s3", "sync", f"s3://{bucket}/{key}", str(dest), *filters, "--only-show-errors")
    if not (dest / "stats").is_dir():
        where = "in the cache" if s["no_sync"] else f"at s3://{bucket}/{key}"
        raise SystemExit(f"No telemetry (stats/) {where}. Check the name with --list.")
    return dest, (key if run.startswith("s3://") else run.strip("/")).replace("/", "__")


def find_events(run_dir: Path):
    """The run's labels (spikes, divergence, NaN, t_fail) for marking plots, or None if they can't be computed."""
    try:
        return label_run(run_dir)
    except Exception as e:  # labels are a nicety for plotting; never block the plots on them
        print(f"(could not compute events: {type(e).__name__}: {e})")
        return None


# ----------------------------------------------------------------------------
# Figures

def pyplot(show: bool):
    """matplotlib.pyplot, drawing off-screen unless the figures are to be shown."""
    try:
        import matplotlib
        if not show:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        raise SystemExit('matplotlib is missing: python -m pip install -e ".[analysis]"') from None
    return plt


def clean(x: pd.Series) -> pd.Series:
    return x.replace([np.inf, -np.inf], np.nan)


def mark_events(ax, lab, label=False) -> None:
    """Orange band = loss spike, purple dashed = divergence, red = first NaN, black dotted = t_fail."""
    if lab is None:
        return
    for ev in lab.events:
        if ev.type == "loss_spike":
            ax.axvspan(ev.start, ev.end if ev.end is not None else ev.start + 1, color="orange", alpha=0.25, lw=0,
                       label="loss spike" if label else None)
        elif ev.type == "divergence":
            ax.axvline(ev.start, color="purple", ls="--", lw=1, label="divergence" if label else None)
    if lab.t_nan is not None:
        ax.axvline(lab.t_nan, color="red", lw=1.2, label="first NaN" if label else None)
    if lab.t_fail is not None:
        ax.axvline(lab.t_fail, color="black", ls=":", lw=1.2, label="t_fail (onset)" if label else None)


def stacked(n: int, row_height: float, width: float = 12, extra_height: float = 0, sharex: bool = True, **kw):
    """A figure of n stacked panels (sharing the step axis by default). Returns (fig, list of axes)."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(n, 1, layout="constrained", figsize=(width, row_height * n + extra_height), sharex=sharex,
                             squeeze=False, **kw)
    return fig, list(axes[:, 0])


def style_panel(ax, lab, ylabel=None, log=False, legend=None, mark_label=False) -> None:
    """Shared panel styling: y label, optional log scale, grid, failure events, legend."""
    if log:
        ax.set_yscale("log")
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=8)
    ax.grid(alpha=0.3)
    mark_events(ax, lab, label=mark_label)
    if legend:
        ax.legend(loc="upper left", **legend)


def finish(fig, axes, title):
    axes[-1].set_xlabel("step")
    fig.suptitle(title)
    return fig


def figure_title(name: str, run_dir: Path, lab, first: int, last: int) -> str:
    """'<run>  [state, steps a-b] | outcome', then the run's FP8 setting and learning-rate scale."""
    status, cfg = read_json(run_dir / "status.json"), read_json(run_dir / "config.json")
    desc = ", ".join(f"{k}={v}" for k, v in (("fp8", cfg.get("fp8", {}).get("enabled")),
                                               ("lr_scale", cfg.get("optim", {}).get("lr_scale"))) if v is not None)
    outcome = (f" | {lab.outcome}" + (f" ({lab.failure_mode}, t_fail={lab.t_fail})" if lab.failed else "")) if lab else ""
    return f"{name}  [{status.get('state', '?')}, steps {first}-{last}]{outcome}" + (f"\n{desc}" if desc else "")


def save(figs: dict, out: Path, s: dict) -> list[str]:
    """Write each figure to out/<name>.<format>; returns the file names. Closes them unless they are to be shown."""
    import matplotlib.pyplot as plt
    written = []
    for name, fig in figs.items():
        if fig is None:
            continue
        p = out / f"{name}.{s['format']}"
        fig.savefig(p, dpi=s["dpi"])
        written.append(p.name)
        if not s["show"]:
            plt.close(fig)
    return written
