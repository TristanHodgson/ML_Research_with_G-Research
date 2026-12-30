"""
Plot how directly the weights moved between a run's full snapshots: the update coherence of every weight
matrix, interval by interval.

    python analysis/plot_updates.py                          # the run named in analysis/settings.toml
    python analysis/plot_updates.py first-base               # also downloads its checkpoints (~0.36 GB each)
    python analysis/plot_updates.py first-base --steps 1000 2000    # only the snapshots in a step range
    python analysis/plot_updates.py runs/hello --min-steps 20       # a local run directory

The telemetry keeps a dozen summary numbers per tensor per step; snapshots (checkpoints and dense dumps)
keep the tensors themselves. Update coherence needs both:

    coherence = |W(b) - W(a)| / (the sum of the per-step update sizes from step a to b)

the distance the weights ended up from where they were, over the distance they travelled to get there.
Near 1, every step pushed the same way; near 1/sqrt(n) (dashed grey), the n steps were as uncorrelated
as a random walk; well below, successive updates cancelled out, as when the learning rate is too high.
Definition and caveats: analysis/snapshots.py and docs/ANALYSIS.md.

More snapshots give finer intervals. A run keeps checkpoints at step 0, every 1000 steps, at the end and
every 100 steps in the 500 before a failure; any other window can be recreated on the GPU machine with
scripts/replay.py --dump-dense --params-only (docs/ANALYSIS.md).

Output in plots/<run>/:
  update_coherence.png   all parameters together, then each kind of block matrix by layer, then the
                         embeddings and output layer
  update_coherence.csv   one row per (interval, tensor): displacement, path length, coherence
"""

from __future__ import annotations

import sys

import numpy as np

from analysis import common
from analysis.snapshots import ALL, find_snapshots, update_coherence

BLOCK_MATRICES = ("attn.c_q", "attn.c_k", "attn.c_v", "attn.c_proj", "mlp.c_fc", "mlp.c_proj")
OUTER = ("wte", "value_embeds", "lm_head")


def plot_coherence(df, lab, title):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    ticks = FuncFormatter(lambda v, _: f"{v:g}" if f"{v:.0e}"[0] in "125" else "")  # 0.1 0.2 0.5 1, not 6x10^-1
    iv = df[["start", "end"]].drop_duplicates().sort_values("start")
    edges = np.append(iv["start"].to_numpy(), iv["end"].iloc[-1])
    panels = [("all parameters", df[df["name"] == ALL], "name")]
    panels += [(m, df[df["module"] == m], "layer") for m in BLOCK_MATRICES if (df["module"] == m).any()]
    panels.append(("embeddings and output layer", df[df["module"].isin(OUTER)], "name"))
    fig, axes = common.stacked(len(panels), 2.1, extra_height=0.8)
    for i, (ax, (ylabel, sub, by)) in enumerate(zip(axes, panels)):
        wide = sub.pivot(index="start", columns=by, values="coherence").reindex(iv["start"])
        cmap = plt.get_cmap("viridis", max(len(wide.columns), 2))
        for j, col in enumerate(wide.columns):
            label = f"layer {col}" if by == "layer" else str(col).replace("transformer.", "").removesuffix(".weight")
            color = "black" if col == ALL else cmap(j)
            ax.stairs(wide[col].to_numpy(), edges, baseline=None, color=color, lw=1.3, label=label)
        ax.stairs(1 / np.sqrt(np.diff(edges)), edges, baseline=None, color="grey", ls="--", lw=1,
                  label="random walk (1/√steps)" if i == 0 else None)
        ax.axhline(1, color="grey", ls=":", lw=1)
        common.style_panel(ax, lab, f"coherence: {ylabel}", log=True, mark_label=(i == 0),
                           legend=dict(fontsize=6, ncol=8, framealpha=0.7))
        ax.yaxis.set_major_formatter(ticks)
        ax.yaxis.set_minor_formatter(ticks)
    axes[0].set_title("|W(b) − W(a)| / Σ|ΔW|  per interval: 1 = straight-line drift, "
                      "dashed = random walk, below = oscillation", fontsize=9)
    return common.finish(fig, axes, title)


def main(argv=None) -> int:
    ap = common.parser(__doc__)
    ap.add_argument("--min-steps", type=int, default=10,
                    help="merge snapshots closer than this into one interval (default 10)")
    args = ap.parse_args(argv)
    s = common.load_settings(args)
    if s["list"]:
        common.list_runs(s)
        return 0
    plt = common.pyplot(s["show"])
    run_dir, name = common.resolve_run(s, snapshots=True)
    snaps = find_snapshots(run_dir, s["steps"])
    try:
        df = update_coherence(run_dir, args.min_steps, s["steps"])
    except ValueError as e:
        raise SystemExit(f"{e}. Checkpoints are kept at step 0, every 1000 steps and at the end (docs/ANALYSIS.md "
                         "explains how to make more with scripts/replay.py).") from None
    lab = common.find_events(run_dir) if s["mark_events"] else None
    out = common.out_dir(s, name)
    df.to_csv(out / "update_coherence.csv", index=False)
    title = common.figure_title(name, run_dir, lab, int(df["start"].min()), int(df["end"].max()))
    written = common.save({"update_coherence": plot_coherence(df, lab, title)}, out, s)

    kinds = {k: [x.step for x in snaps if x.kind == k] for k in ("checkpoint", "dense")}
    allp = df[df["name"] == ALL]
    print(f"run        {run_dir}")
    print("snapshots  " + "; ".join(f"{len(v)} {k} ({v[0]}-{v[-1]})" for k, v in kinds.items() if v))
    print(f"intervals  {len(allp)}   coherence of all parameters (random walk would give):")
    for r in allp.itertuples():
        print(f"  steps {r.start:>6}-{r.end:<6} {r.coherence:8.4f}   ({r.random_walk:.4f})")
    print(f"wrote      {out}/  ({', '.join(written + ['update_coherence.csv'])})")
    if s["show"]:
        plt.show()
    return 0


if __name__ == "__main__":
    sys.exit(main())
