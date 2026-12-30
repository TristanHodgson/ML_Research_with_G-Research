"""
Everything for looking at runs after they are trained: no GPU needed, and nothing here changes how a
model trains (that is instab/, scripts/ and configs/).

  labels.py         offline labels: did a run fail, how, when, where (labels.json)
  dataset.py        label many runs and build the run-level tables (runs/events/mechanisms.parquet)
  snapshots.py      full snapshots (checkpoints, dense dumps) and metrics computed from them
  common.py         settings (settings.toml), fetching runs from S3, figure helpers

  label_runs.py     CLI: label runs and build the dataset tables
  plot_run.py       CLI: plot one run's per-step telemetry
  plot_updates.py   CLI: plot update coherence from full snapshots

Run the CLIs as `python analysis/<name>.py`. The run data they read (stats/*.parquet, checkpoints,
dense dumps) is written by the training code; its format is described in docs/DATASET.md.
"""
