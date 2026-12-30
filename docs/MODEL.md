# The model

This page explains the model we train and where each tensor recorded in `stats/tensors_*.parquet` sits in it. It assumes no prior knowledge of transformers or nanoChat.

![Model diagram](model.svg)

The diagram ([model.svg](model.svg)) shows the default configuration: depth 8, width 512, 4 attention heads, MLP width 2048, vocab 8192 and a context of 1024 tokens. `docs/make_model_diagram.py` regenerates it. A test fails if a tensor the telemetry records is missing from it.

## Transformers in ten minutes

A language model reads a sequence of tokens and, at every position, predicts the next token. Training shows it a lot of text and adjusts its weights so that the true next token gets a higher probability.

1. **Tokens.**
   - The tokenizer cuts text into sub-word pieces ("tokens") and gives each one an integer id; we have 8192 possible tokens.
   - A training example is a sequence of T = 1024 ids, and the target is the same sequence shifted by one, so each position's target is the next token.
2. **Embedding.**
   - Each id selects one row of a learned table (`transformer.wte.weight`, 8192 × 512).
   - From here on, every token is a vector of 512 numbers, so the whole sequence is a T × 512 matrix.
3. **Residual stream.**
   - These vectors pass down through 8 identical **blocks**.
   - A block doesn't replace the vectors: it computes a correction and adds it (`x = x + f(x)`). The running sum is called the residual stream; it's the thick line in the diagram.
   - Because each block only adds to it, a block can learn to do very little, which makes deep networks trainable.
4. **Attention** (first half of each block) is the only place where tokens exchange information.
   - Every token makes three vectors from its own: a **query** (what am I looking for?), a **key** (what do I contain?) and a **value** (what do I pass on?). These are the three matrix multiplies `c_q`, `c_k` and `c_v`.
   - A token's **score** for each earlier token is the dot product of its query with that token's key. Later tokens are masked out ("causal"), so the model can't see the answer.
   - A softmax turns the scores into weights that sum to 1, and the token receives the weighted sum of the earlier tokens' values.
   - This happens independently in 4 **heads** of 128 numbers each, so a token can look for 4 different things at once. `c_proj` then merges the heads back into one vector.
   - **Very large scores** make the softmax saturate (all weight on one token). This *attention logit growth* is a classic cause of instability, so we record the maximum score per block (`attn.i`, statistic `absmax`).
5. **MLP** (second half of each block) works on each token separately.
   - `c_fc` widens the vector from 512 to 2048 numbers. A non-linearity (relu², i.e. max(0, x)²) is applied, and `c_proj` maps it back to 512.
   - Most of the model's "knowledge" is thought to live here.
   - Large outlier values tend to appear in the MLP's inputs and outputs as training goes on, which is a known problem for FP8.
6. **Normalisation.**
   - Before each attention and MLP, the vector is rescaled to unit root-mean-square (RMSNorm), which keeps magnitudes under control.
   - In this model the norms have no learned weights.
7. **Output.**
   - After the last block, `lm_head` (512 → 8192) turns each vector into a score (**logit**) for every possible next token.
   - The **loss** is the cross-entropy: −log of the probability given to the true next token, averaged over the T positions.
   - A model that guesses uniformly has loss ln 8192 ≈ 9.0, which is where training starts. A healthy run falls far below that; a run whose loss climbs back towards it is failing.
8. **Training step.** One step has three parts:
   - The **forward pass** computes the loss (top to bottom in the diagram).
   - The **backward pass** computes, for every weight, the gradient: how the loss would change if that weight changed (bottom to top).
   - The **optimiser step** moves every weight a little against its gradient. The size of the move is set by the learning rate.

   We use two optimisers: **Muon** for the big block matrices and **AdamW** for everything else. Both keep running averages of past gradients (their *state*: `opt_m`, `opt_v`).
9. **Where FP8 comes in.**
   - Almost all of the arithmetic is in the six matrix multiplies of each block (the orange boxes). Those are the ones that run in FP8.
   - FP8 has 8 bits: E4M3 for weights and activations, E5M2 for gradients. Its range is tiny: the largest E4M3 value is 448, and anything much smaller than about 2⁻⁹ becomes zero.
   - So each tensor is multiplied by a **scale** before rounding. If the scale is wrong, or a few outlier values are far larger than the rest, values **saturate** (clip at the maximum) or **underflow** (round to zero). We record both fractions for every FP8 matrix multiply.

## What nanoChat adds to a textbook GPT

nanoChat is Andrej Karpathy's small, modern GPT. It differs from the textbook (GPT-2) design in several ways. Each difference is visible in the diagram, and several can be switched off, which is how failure families C and D are made.

| Feature | What it does | Tensors | Setting |
| --- | --- | --- | --- |
| Rotary position encoding (RoPE) | Encodes each token's position by rotating q and k, instead of adding a position vector | none (fixed) | – |
| QK-norm | Normalises q and k before the scores (then × 1.2), which caps attention scores | none | `model.qk_norm`, `model.qk_scale` |
| Logit soft cap | `15·tanh(logits/15)` keeps output scores in (−15, 15) | none | `model.logit_softcap` (0 = off) |
| relu² MLP | `max(0, x)²` instead of GELU | none | `model.mlp` = relu2, swiglu, gelu |
| Parameter-free RMSNorm, no biases | Fewer, simpler parameters | none | – |
| Untied embeddings | Input table `wte` and output layer `lm_head` are separate matrices | `transformer.wte`, `lm_head` | – |
| Value embeddings | On every other block (1, 3, 5, 7 at depth 8), a second token lookup is added to v, scaled by a learned gate | `value_embeds.i`, `transformer.h.i.attn.ve_gate` | `model.value_embeds` |
| Smear | Adds a gated fraction of the previous token's embedding to each token | `smear_gate`, `smear_lambda` | `model.smear` |
| x0 mixing | Before each block: `x = resid_lambdas[i]·x + x0_lambdas[i]·x0`, re-injecting the original embedding x0 | `resid_lambdas`, `x0_lambdas` | – |
| Backout | Before the output layer, subtracts a learned fraction of the stream as it was after block depth/2 | `backout_lambda` | `model.backout` |
| Zero-initialised output projections | Both `c_proj` matrices start at 0, so each block starts as "do nothing" | – | `model.zero_init_proj` |
| Muon optimiser | Orthogonalised-momentum updates for the block matrices; AdamW for the rest | `opt_m`, `opt_v` | `optim.matrix_optimizer` |

**Watch out at step 0.** The `c_proj` weights are zero at initialisation, so their `w_q` statistics on the first step are degenerate (absmax 0, and a huge scale, because amax is floored at 10⁻¹²). Their `act_in` and the attention statistics are also unusual until the blocks start contributing.

## Every recorded tensor

`i` is the block index, which is the `layer` column of `tensors_*.parquet`; −1 means "not in a block". The shapes are for the default config, with N = device_batch_size × seq_len = 32,768 token positions per micro-step.

| `name` | `kind`s | Where | Shape | Typical thing to watch |
| --- | --- | --- | --- | --- |
| `transformer.h.i.attn.c_q`, `c_k`, `c_v` | `act_in`, `w_q`, `grad_out` | inputs / weight / output gradient of the q, k, v matrix multiplies | act_in [N × 512], w_q [512 × 512], grad_out [N × 512] | saturation and underflow (family B) |
| `transformer.h.i.attn.c_proj` | `act_in`, `w_q`, `grad_out` | attention output projection | [N × 512], [512 × 512], [N × 512] | |
| `transformer.h.i.mlp.c_fc` | `act_in`, `w_q`, `grad_out` | MLP up-projection | [N × 512], [2048 × 512], [N × 2048] | |
| `transformer.h.i.mlp.c_proj` | `act_in`, `w_q`, `grad_out` | MLP down-projection; its input is the relu² output | [N × 2048], [512 × 2048], [N × 512] | `kurt`, `chan_ratio` of act_in: outlier features (family D) |
| `attn.i` | `attn` | attention scores of block i (first `telemetry.attention_rows` sequences) | [heads × T × T] | `absmax` = max score; `entropy` collapse (families A, C) |
| `resid.i` | `resid` | residual stream after block i | [N × 512] | `rms` growth, `chan_ratio` (massive activations) |
| `<any of the above>.weight` | `weight`, `grad`, `update`, `opt_m`, `opt_v` | the parameter of that layer, its gradient, the step's change, optimiser state | as w_q | update/weight ratio (family E) |
| `transformer.h.i.attn.ve_gate.weight` | parameter kinds | value-embedding gate (odd blocks) | [4 × 12] | |
| `value_embeds.i.weight` | parameter kinds | value-embedding table (odd blocks) | [8192 × 512] | |
| `transformer.wte.weight` | parameter kinds | token embedding table | [8192 × 512] | |
| `lm_head.weight` | parameter kinds (plus `act_in`, `w_q`, `grad_out` if `lm_head` is in FP8) | output layer | [8192 × 512] | |
| `smear_gate.weight`, `smear_lambda` | parameter kinds | smear | [1 × 24], [1] | |
| `resid_lambdas`, `x0_lambdas` | parameter kinds | x0 mixing, one entry per block | [depth] | |
| `backout_lambda` | parameter kinds | backout | [1] | |

What each of the 12 statistics means (rms, absmax, kurt, sat_frac, ...) is listed in [DATASET.md](DATASET.md#tensors_parquet-long-format). Output-logit and loss statistics (`logits_absmax`, `logits_rms`, `z_max`, `z_mean`, `loss`) are per-step **scalars**, in `scalars_*.parquet`.

**Execution order.** Within a step, `idx` follows execution order:

1. the forward pass, block 0 → 7 (within a block: c_q, c_k, c_v, attn, c_proj, c_fc, c_proj, resid);
2. the backward pass, block 7 → 0 (`grad_out` rows);
3. the parameter rows (`weight`, `grad`, `update`, `opt_m`, `opt_v`).

So when a run first produces a NaN, the lowest-`idx` row with `nonfinite > 0` is where it started. `labels.json` reports this row as `nan.first_tensor`.

## Changing the model

- **Size.** `model.depth` (default 8) sets the size; width = 64 × depth (rounded up to a multiple of 128) and heads = width / 128. The README has a [table of sizes by depth](../README.md#3-train-a-model). Everything in the diagram stays the same except the number of blocks, which blocks have value embeddings (every other one, always including the last), and the backout block (depth/2).
- **Other architecture settings** are under `[model]` in [configs/base.toml](../configs/base.toml).
- **Code.** The model is [instab/model.py](../instab/model.py), about 300 lines, and the FP8 layer is [instab/fp8.py](../instab/fp8.py).
