# Project Plan: Predicting Low-Precision Training Instability

## Goal

Build a detector that reads live telemetry from an LLM training run in low precision and estimates the probability that the run will fail (diverge, spike or hit NaN/Inf) within the next $n$ steps. It must warn early enough to act on, and cost no more than about 1–2% of step time.

### Research questions

1. Do FP8 training failures have measurable warning signs, and how far ahead do they appear?
2. Which signals carry that information, and do they match known failure mechanisms (attention logit growth, outlier features, optimizer state underflow, ...)?
3. Does a detector trained on small models transfer to other model sizes, configs and number formats?
4. Can acting on a warning rescue a run more cheaply than the alternatives (training in higher precision throughout, or restarting from a checkpoint after the run fails)?

> **Changes to this plan.** Implementation has started (Phase 1 tooling). Where it changed a decision below, the text is edited in place and marked **Update (Dec 2026)**, with the reason. The full engineering rationale is in [docs/DECISIONS.md](docs/DECISIONS.md). In summary:
>
> - FP8 is our own emulation rather than torchao/TE.
> - The model is depth 8 (50M parameters) rather than depth 10.
> - The budget is now known (about £1000).
> - Checkpoints are thinned after each run.
> - $t_\text{fail}$ means the *onset* of a failure.
> - The pilot is not a separate stage: it is the first wave (seed 0) of one prioritised dataset batch.
> - Machines are whichever of L4 and A10G AWS has free; each run is replayed on its own GPU type.

---

## Setup

**Decided**

- **Model:** small nanoChat models of about 50M parameters, **pretraining only**. We do not use nanoChat's SFT or RL stages.
- **Tokenizer:** a smaller vocab, so that more of the parameter budget goes into the transformer blocks, which run in FP8 (see below).
- **Checkpointing:** a full checkpoint every 100 steps, with replay from checkpoints (see "What to log").
- **Format:** FP8 (E4M3/E5M2) for the linear layers in the transformer blocks. ~~via `torchao` or Transformer Engine~~
  **Update (Dec 2026):** we use **our own emulated FP8** (`instab/fp8.py`, grown from nanoChat's minimal FP8 module). Values are really rounded to FP8, with saturation, then multiplied in bf16/fp32. *Why:*
  - Family B needs recipes those libraries don't fully offer: delayed scaling, row/block scales, per-role formats, deliberate over-scaling and an FP8 LM head.
  - Emulation lets us measure saturation, underflow and quantisation error inside the quantiser, which are likely the best FP8-specific precursors.
  - It is deterministic and testable on CPU, and it runs on any GPU.

  A hardware FP8 path (`torch._scaled_mm`) is kept so that we can check that failures reproduce on real FP8 kernels.
- **No high-precision twin runs in the initial setup.** Every run is recorded in enough detail that its bf16 twin could be run later if we need one (see Phase 1, "Labels").
- **Ways to produce failures:** several **failure families**, each tied to a known mechanism (see Phase 1). The learning rate is one family; Wortsman et al. 2023 show that a too-high learning rate reproduces the instabilities seen in large models.
- **Output:** a competition presentation, so the dashboard is a required deliverable (Phase 6).

**Still open**

- **Hardware.** FP8 matmuls need Ada (e.g. RTX 4090), Hopper (H100) or Blackwell GPUs.
  **Update (Dec 2026):** because FP8 is emulated (see Format), any recent GPU works, including the A100. FP8 hardware is only needed for the cross-check. Choose the GPU by measured cost per run (`scripts/check_determinism.py`), then keep the same type throughout, since exact replay needs identical hardware and software.
  **Update (Dec 2026):** we cannot keep one type: AWS capacity is tight, so the dataset is trained on whichever of g6.xlarge / g6.2xlarge (L4) and g5.xlarge (A10G) is free, and each machine is cut off after 24 h. *Why this is acceptable:* exact replay only needs the run's *own* GPU type, which `env.json` records; determinism is checked per GPU type. The run order is shuffled so GPU type does not line up with family, and `runs.parquet` has a `gpu` column to check for a confound. Machines only start runs they can finish and upload before the cut-off (DECISIONS.md D18).
- ~~**Compute and storage budget**, which sets how many runs we can afford.~~
  **Update (Dec 2026):** **decided: about £1000 of GPU credit in total** (first set at £300; the run counts in this paragraph were estimated for £300). At an estimated 6–15 H100-minutes per run, that is roughly 500–800 runs after the pilot. Storage (mostly checkpoints, ~1.5–2 TB) is the larger practical constraint. See [docs/BUDGET.md](docs/BUDGET.md).
  **Update (Dec 2026):** the first measured run (base config on an AWS A10G) took 2.5 GPU-hours, about £2. On that GPU £1000 covers about 400–500 runs in total, pilot included (BUDGET.md).
- **Timeline.**

> **Watch the parameter count.** nanoChat sizes models by depth (width = 64 × depth, 65,536-token vocab, untied embeddings; check this against the commit we pin). At ~50M total parameters, roughly **80% of the parameters are in the embedding and unembedding matrices**, which normally stay out of FP8. Only about 5–10M parameters would actually run in FP8.
>
> | depth | width | transformer blocks | embeddings | total |
> |---|---|---|---|---|
> | 4 | 256 | 3.1M | 33.6M | 36.7M |
> | 6 | 384 | 10.6M | 50.3M | 60.9M |
> | 10 | 640 | 49.2M | 83.9M | 133M |
>
> **Decision:** train a smaller tokenizer with nanoChat's own tokenizer-training script, and spend the saved parameters on depth. Width grows with depth, so a deeper model is also wider:
>
> | vocab | depth | width | transformer blocks | embeddings | total | share in FP8 blocks |
> |---|---|---|---|---|---|---|
> | 8,192 | 8 | 512 | 25.2M | 8.4M | 33.6M | 75% |
> | **8,192** | **10** | **640** | **49.2M** | **10.5M** | **59.6M** | **82%** |
> | 16,384 | 8 | 512 | 25.2M | 16.8M | 41.9M | 60% |
> | 16,384 | 9 | 576 | 35.8M | 18.9M | 54.7M | 65% |
>
> Suggested setup: **8k vocab at depth 10** (~60M total parameters, ~49M of them in FP8), with depth 8 as a cheaper fallback or a second size. Prefer even depths: as far as I recall, nanoChat uses a 128-wide attention head, and 576 (depth 9) does not divide by 128 (check in code). All of these widths are multiples of 16, which FP8 kernels require.
>
> At this size, FP8 will probably be no faster than bf16. That is fine, because we care about the numerics, not speed.
>
> **Update (Dec 2026):** **we use 8k vocab at depth 8 (50.3M parameters), not depth 10.** The tables above leave out nanoChat's *value embeddings*: one vocab × width table on every other layer. They add 16.8M parameters at depth 8 and about 26M at depth 10, which puts depth 10 at about 86M. Depth 8 meets the ~50M target. All 25.2M block parameters run in FP8, about 86% of matmul FLOPs; value embeddings are lookups, not matmuls. It is also the cheaper option. Depth 10 stays available as the held-out larger size (`model.depth=10`). The head width is 128, as recalled.

---

## Phase 0: Literature review and pilot (go/no-go)

**Pilot.** Get nanoChat running at a small depth on a single GPU (pin the commit), then show that we can produce failures that:

- happen **after a healthy stretch of training**, not within the first few hundred steps, and
- vary in timing from run to run.

If every failure is immediate, there is nothing to predict. This pilot is the main go/no-go point for the project.

In practice, the pilot **calibrates each failure family** (Phase 1) by sweeping its severity setting in FP8. For each family we are looking for the **band of settings where runs fail after a healthy stretch**, without failing at once or never failing. Start with the learning rate, then the FP8 scaling recipe. Drop any family that has no usable band.

The pilot should also **check that replay is deterministic** (see "What to log").

**Update (Dec 2026):** the pilot is **not a separate stage**. It is the first wave of the dataset batch (`configs/batches/dataset.toml`): one seed of every grid point of every family (about 100 runs), trained before any second seed. *Why:* machines are scarce and short-lived (24 h, whatever type is free), so a stop-and-re-plan stage would idle them. Overshooting a band is cheap (an immediately failing run is stopped within a few hundred steps) and undershooting gives a healthy run, which we need anyway, so the grids are deliberately wide. After wave 0, the bands can still be read off and the later waves' grids narrowed without stopping the batch. The determinism check runs automatically on the first machine of each GPU type.

**Suggested reading** (check the details before citing):

- Wortsman et al. 2023, *Small-scale proxies for large-scale Transformer training instabilities*. Reproduces large-model instabilities in small models by raising the learning rate, which is close to what step 1 needs.
- Dehghani et al. 2023, *Scaling Vision Transformers to 22B parameters*. Attention logit growth and QK-norm.
- Fishman et al. 2024, *Scaling FP8 training to trillion-token LLMs*. FP8 divergence that only appears late in training, caused by SwiGLU outliers.
- Sun et al. 2024, *Massive activations in LLMs*. Outlier features.
- Molybog et al. 2023, *A theory on Adam instability in large-scale ML*.
- Micikevicius et al. 2018 (mixed precision and loss scaling) and 2022 (FP8 formats). Rouhani et al. 2023 (microscaling formats).
- Blake et al. 2023/2024, *Unit Scaling* and *u-μP*. Designing models to train well in low precision.
- QuaRot (2024) and Quartet (2025). Hadamard rotations for low-precision inference and training.

---

## Phase 1: Dataset of training runs

### Producing failures

We produce failures from several **families**, each driven by a different mechanism. This matters for three reasons:

- **The classifier has to learn the dynamics, not one setting.** With one family it can just learn "the learning rate is high".
- **Generalisation becomes testable.** We can hold out a whole family and ask whether the detector catches a cause it never saw in training (see Phase 2). This is the strongest result we could show.
- **Different causes need different fixes.** Knowing the cause tells Phase 5 which mitigation to apply.

| # | Family | Severity setting | Expected mechanism | FP8-specific? |
|---|---|---|---|---|
| A | **Learning rate** | Peak LR, warmup length | Attention-logit growth and output-logit divergence (Wortsman et al. 2023) | Partly: high LR breaks bf16 too |
| B | **FP8 scaling recipe** | Delayed vs current scaling; amax history length; per-tensor vs row/block-wise scales; E4M3 instead of E5M2 for gradients; which layers run in FP8 (e.g. include attention projections or the LM head) | Stale or too-coarse scales, so values saturate or underflow once their range shifts | **Yes, by construction.** bf16 has no scaling recipe to get wrong |
| C | **Remove stabilisers** | Turn off QK-norm, logit softcap, z-loss or gradient clipping | Attention-logit growth (Dehghani et al. 2023); output-logit divergence | Partly: removal makes FP8 overflow likely sooner |
| D | **Outlier activations** | Switch the MLP to SwiGLU; train past the Chinchilla point (longer runs) | Outlier features grow late in training and saturate the FP8 range (Fishman et al. 2024; Sun et al. 2024) | Mostly. This family gives **late-onset** failures, which are the most realistic to predict |
| E | **Optimizer** | Adam ε, β₂; weight decay off; Muon vs AdamW | Adam update spikes (Molybog et al. 2023); without weight decay, weights and activations grow until they overflow | Partly |
| F | **Initialisation** | Initial weight scale, residual-branch scaling | Activations start large and overflow early | Partly. Failures tend to be early, so use mildly |
| G | **Data shocks** (optional) | Inject corrupted or repetitive batches at a random step | Sudden gradient spike with little warning | Partly. A hard case: it tells us **what the detector can't predict**, which is worth reporting |

(From memory, nanoChat uses QK-norm, logit softcapping, ReLU² MLPs and Muon. Check against the pinned commit.)

**Design:**

- **Calibrate each family in the pilot.** Sweep its severity setting in FP8, and keep the band where the failure comes after a healthy stretch.
- **Budget split.** Spread runs across families rather than piling into one, e.g. ~20–25% A, ~20% B, and the rest over C–F. Within each family, vary seed and severity so that failure times vary.
- **Combined runs.** A small share of runs should turn on two families at mild settings, since real failures usually have more than one cause.
- **Healthy runs.** About a third of all runs should not fail, drawn from every family at safe settings. Without them we cannot measure false alarms.
- **Recording.** Save each run's family and severity in the config table, for analysis and held-out splits. **Never give either to the classifier as an input.**

Choose a model size where one run takes **minutes** on one GPU, so that we can afford hundreds of runs. Hold back one larger size for testing transfer.

**Update (Dec 2026): the dataset as planned** (`configs/sweeps/dataset.toml`, 289 runs of the 50M model, seeds 0–2 in waves; DECISIONS.md D18). Runs per family: A 62 (8 of them bf16 controls), B 78, C 39, D 21 (9 of them 9000-step late-onset runs), E 39, F 12, G 12, combined pairs (B+C, B+D, B+E, C+E, C+F, D+E) 18, and 8 healthy controls of the base config. Most groups step `lr_scale` as an amplifier, so a mechanism fails at different times; the mild end of every grid supplies the healthy third. A further 14 runs of the depth-10 model (`configs/sweeps/transfer_d10.toml`) are the held-out size, trained last. At most about £810 if every run trained to the end (A10G prices); failing runs stop early, and the batch stops claiming runs at £800 (`budget_gbp`), so the remaining £200 or so covers replays, twins and the `scaled_mm` cross-check.

### Labels

Label each run with:

- **Hard failure**: NaN/Inf in the loss, gradients or weights
- **Loss spike**: loss above $\mu + k\sigma$ of a trailing window, marked as recovered or not recovered
- **Divergence**: loss stays above the run's own trailing minimum, or above the median healthy run at the same step, by more than some margin

Also record the failure step $t_\text{fail}$, and where possible the first tensor or layer to overflow, as a cause annotation.

**Update (Dec 2026):** $t_\text{fail}$ is defined as the **onset** of the failure: the start of the spike or divergence that ends in failure, or the NaN step if nothing preceded it. *Why:* when a visible divergence precedes the NaN, predicting the NaN step is trivially easy. We also record:

- a `failure_mode` (`sudden_nan`, `spike_then_nan`, `divergence_then_nan`, `divergence`, `unrecovered_spike`);
- whether the first non-finite tensor appeared in the forward pass, backward pass or optimizer;
- mechanism scores, such as attention-logit growth and FP8 saturation.

All labels are computed offline from the logged statistics, so the definitions can change without re-running anything (definitions: [docs/DATASET.md](docs/DATASET.md)).

**Recording enough to add twins later.** We don't run high-precision twins for now. Each run stores enough that its bf16 twin can be re-run exactly if we change our minds (for example, to show that a particular failure was caused by FP8):

- code commit and full config, including the FP8 recipe as a flag that can be switched to bf16
- seed, and the data order or dataloader state
- the step-0 checkpoint (initial weights), so the twin starts from identical weights

Because training is deterministic, a twin is then just the same run with the precision flag switched. One caveat: without twins, our claim is "predicts **FP8 training failures**", not "predicts failures **caused by** FP8". Family B is FP8-only by construction, so it supports the stronger claim on its own. If a reviewer or the judges push on this point, twins for a sample of runs (say 10–20) would answer it cheaply.

### What to log: keep all tensor data, but store it as checkpoints plus replay

We want to be able to change which features we use without retraining. Writing every tensor to disk at every step is too expensive, even at 50M parameters:

| Strategy | Per run | 200 runs |
|---|---|---|
| Full state every step (fp32 weights, grads, optimizer; ~0.6 GB/step × ~1,900 steps) | ~1.1 TB | ~230 TB |
| Full checkpoint every 100 steps | ~11 GB | ~2.3 TB |

(Assumes Chinchilla-style 1B tokens and nanoChat's default 0.5M-token batch. Activations, which are larger still, are not included.)

The fix is to **make training deterministic and store checkpoints instead of every step.** A run is a deterministic function of (code commit, config, seed, data order). Given a checkpoint from every $N$ steps, we can therefore recreate **any tensor at any step, activations included**, by replaying at most $N$ steps from the nearest checkpoint. For a 50M model that takes seconds to minutes. Replay is cheaper than retraining and gives us everything a full dump would.

1. **Full checkpoint every 100 steps.** The classifier works from per-step summary statistics, so checkpoints are only needed to compute new features after the fact. Replaying at most 100 steps is cheap at this model size. It must hold weights, optimizer state, **FP8 scaling state and amax history**, RNG states and the dataloader position. Without the FP8 scaling state, a replay will not reproduce the run.
   **Update (Dec 2026):** RNG and dataloader state turned out to be unnecessary: every batch is a pure function of (seed, step), so a checkpoint is just weights, optimizer and FP8 state. Checkpoints are written every 100 steps, but each one is ~360 MB, and keeping all of them would cost ~11 GB per run. So when a run ends we keep only step 0, every 1000th step, the last one and every checkpoint in the 500 steps before a failure. Any other state can be rebuilt by a longer replay.
2. **Dense dump just before failure.** Keep a ring buffer of the last $K$ full states in memory and write it to disk when a run fails. These are the steps we will inspect most, so they are worth having without replay.
3. **Summary statistics at every step** (cheap, a few MB per run; **Update (Dec 2026):** ~30–50 MB per 3000-step run, since we record 12 statistics for each of 475 tensor×role pairs per step). Most analysis and all of the predictor training run on these, so day-to-day work never needs replay:
   - RMS, max |x|, kurtosis of weights, gradients, activations, updates and optimizer state, per layer
   - **FP8-aware statistics:** fraction of values saturating at the E4M3/E5M2 maximum after scaling, fraction underflowing, amax history
   - Maximum attention logit, output logit magnitude
   - Update-to-weight ratio, global gradient norm, loss

To add a new feature later, write a feature function, replay the windows needed (usually the few hundred steps before each failure, plus a sample of healthy windows), and append the results to the statistics table.
**Update (Dec 2026):** the first such feature is *update coherence* (`analysis/snapshots.py`, plotted by `analysis/plot_updates.py`): how far each weight matrix moved between two snapshots, divided by the summed per-step update sizes from the telemetry. It needs no replay for the checkpoints every run keeps, and is meant to show oscillation (too high a learning rate) and runaway drift. Details in [docs/ANALYSIS.md](docs/ANALYSIS.md) and DECISIONS.md D15.

**Determinism has to be tested, not assumed.** Set `torch.use_deterministic_algorithms(True)` and `CUBLAS_WORKSPACE_CONFIG`, use a fixed data order, and pin the hardware and library versions. Some FP8 and compiled kernels may still be nondeterministic. In the pilot, replay a run from a checkpoint and **check it matches the original bit for bit** at the next checkpoint. Failures are chaotic, so "close" is not good enough. If exact replay turns out to be impossible, increase checkpoint frequency inside the pre-failure window instead.

Store the statistics as Parquet with one row per (run, step, tensor), and keep run configs in a separate table. **Do not give the config to the predictor**, or it will learn the knobs rather than the dynamics.

---

## Phase 2: Predictor

**Framing.** At step $t$, predict $P(\text{failure in } (t, t+n])$ for a range of $n$. Alternatively, treat it as a survival/hazard problem, which handles every horizon at once. Different horizons support different actions: about 10 steps ahead is enough to skip a step or roll back; about 1000 steps ahead is enough to change the recipe.

**Baselines the predictor must beat:**

- Gradient-norm threshold
- Loss-spike detector
- Threshold on the maximum attention or output logit
- Overflow/skip counts from the AMP `GradScaler` (fp16)

**Models, in increasing complexity:**

1. **Logistic regression on the baseline signals and their recent trends** (gradient norm, loss spikes, maximum logits, FP8 saturation fractions). This is the **minimum acceptable result**. It is interpretable, cheap to run live, and gives the wrapper and dashboard a model to use early on.
2. Gradient-boosted trees on the full feature set.
3. A sequence model (1D CNN or GRU) over a window of recent statistics.

Steps 2–3 are improvements on step 1, not requirements. Report how much each adds over step 1.

**Evaluation:**

- Split into train and test **by run, never by step**, because steps within a run are highly correlated.
- **Leave-one-family-out:** train on all failure families but one, test on that one, and repeat for each family. This is the headline generalisation result. Also hold out one model size.
- Optional extension: also predict *which* family is responsible (multi-class). Phase 5 can use this to choose a mitigation.
- Metrics: PR-AUC at each $n$, and the distribution of warning lead times at a fixed false-alarm rate (false alarms per 1000 steps on healthy runs).
- Failure steps are rare, so account for class imbalance.

---

## Phase 3: Explain and distil

- Use permutation importance, SHAP and ablations by feature group to find which signals matter, and compare them with the mechanisms from the literature.
- Distil the predictor into a **cheap detector**: a handful of statistics, possibly computed every $k$ steps, fed into thresholds or a small linear model.
- Set an overhead budget (e.g. <1% of step time) and measure the detector against it.
- If a simple baseline already comes close to the full classifier, that is a useful finding in its own right.

---

## Phase 4: PyTorch wrapper

A sketch of the interface:

```python
monitor = InstabilityMonitor(model, optimizer, fmt="fp8_e4m3", every=10)
for batch in loader:
    loss = model(batch); loss.backward(); optimizer.step()
    risk = monitor.step(loss)          # returns probability and the tensors flagged
    if risk.p > 0.8: handle(risk)      # warn, log or mitigate (Phase 5)
```

Engineering pitfalls:

- **`torch.compile`:** nanoChat compiles the model, and Python hooks cause graph breaks. Compute the statistics inside compiled code or with fused reductions.
- **Host syncs:** calling `.item()` every step stalls the GPU. Keep the statistics on the device and read them back asynchronously or occasionally.
- **Distributed training:** statistics need an all-reduce across ranks under DDP/FSDP.
- **Existing instrumentation:** FP8 libraries already track amax, so reuse those values instead of recomputing them.

---

## Phase 5: Mitigation

Interventions, roughly from most to least precision-specific:

- **Temporarily up-cast flagged layers** to bf16 (selective precision)
- Change the scaling recipe (current instead of delayed scaling, finer granularity), or apply loss scaling for fp16
- Hadamard rotations on the flagged tensors
- Skip the step, or roll back and lower the learning rate

**Experiment.** Replay a known failure from a checkpoint taken before it, and apply the intervention when the detector fires. Compare rescue rate and compute cost against:

- (a) training in higher precision throughout,
- (b) keeping the mitigation switched on throughout, and
- (c) rolling back after a NaN appears.

---

## Phase 6: Dashboard (required for the presentation)

The dashboard is how the work will be shown in the competition, so it is a required deliverable even though it is not the research focus.

- **Build it with a replay mode.** It should play back a recorded run (the per-step statistics plus the predictor's outputs) as if the run were live. A real training run might not fail on cue during a talk, and the venue might not have a GPU. Replay makes the demo reliable. Live mode can then use the same code, fed by the wrapper.
- **Views:**
  - Loss curve of the run, against a healthy run's loss curve
  - The predictor's failure probability over time, with the alert threshold and the actual failure step marked
  - A per-layer heatmap of the most important signals (e.g. FP8 saturation)
  - If Phase 5 is done: the same run with and without mitigation
- **Tooling:** Streamlit, Dash or Plotly are quick to build with and look good on a projector. W&B custom panels work if the team already uses W&B.
- **Pick 2–3 example runs early** for the talk: a clean failure caught well in advance, a healthy run with no false alarms, and ideally a run rescued by mitigation.

---

## Priorities

| Priority | Phases |
|---|---|
| Must | 0 (pilot), 1 (dataset), 2 (logistic-regression predictor), 6 (dashboard, replay mode) |
| Should | 3 (cheap detector; mostly covered if the logistic model wins), 4 (wrapper) |
| Could | 2 (stronger models), 5 (mitigation), 6 (live mode) |

A rescued run (Phase 5) makes the strongest moment in the presentation. If time allows, it is the best "could" item to do.

## Risks

| Risk | Mitigation |
|---|---|
| Can't show that failures were caused by FP8 | Family B is FP8-only by construction; runs are recorded so bf16 twins can be added for a sample later |
| Failures are too sudden to predict | Report lead times honestly; short horizons still allow skipping a step or rolling back |
| Classifier learns the knobs, not the dynamics | Use diverse knobs, keep config out of the features, evaluate on held-out groups |
| Transfer from small to large models is unknown | Test on at least one larger held-out size |
| Not enough compute or storage | Use small models; store checkpoints and replay instead of every tensor; settle the budget early |
| Replay is not bitwise deterministic | Test it in the pilot; if it fails, take denser checkpoints near failures |
| Most of a 50M model is embeddings, which stay out of FP8 | Use a smaller vocab, or count 50M non-embedding parameters. **Done:** 8k vocab; all block parameters (~86% of matmul FLOPs) run in FP8 |
| nanoChat changes upstream | Pin a commit and fork the repo |

## Open questions for G-Research

- Which number format(s) and hardware do they care about most?
- What compute budget is available?
- Do they have telemetry from real failed runs that we could use for validation?
- What is the timeline, and what deliverables do they expect?
- Can the code and results be open-sourced or published?
