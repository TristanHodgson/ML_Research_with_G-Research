# Upstream: nanoChat

- **Repository:** https://github.com/karpathy/nanochat
- **Pinned commit:** `92d63d4e8bb4df75c3b71618f31ddde2378b2bcd` (2026-07-03, "clean up fragile code")

We **vendored and trimmed** nanoChat rather than depending on it. Upstream changes often and runs 8-GPU DDP pipelines through SFT/RL; we need a stable, single-GPU, pretraining-only model whose numerics we control. Do not try to stay in sync with upstream. Port specific fixes deliberately and note them here.

| Upstream file | Ours | Status |
| --- | --- | --- |
| `nanochat/gpt.py` | `instab/model.py` | Ported. Same architecture and init; added stabiliser switches, init knobs, MLP variants, z-loss, telemetry taps. Removed KV cache / generation. |
| `nanochat/optim.py` | `instab/optim.py` | Ported, single rank. Muon (Polar Express, NorMuon, cautious WD) and fused AdamW math unchanged. Added `matrix_optimizer = adamw` and Adam overrides for family E. |
| `nanochat/fp8.py` | `instab/fp8.py` | Rewritten (see DECISIONS.md D1). Upstream does tensorwise dynamic scaling with `_scaled_mm` only. |
| `nanochat/flash_attention.py` | `instab/attention.py` | Ported training path (FA3 / SDPA); added attention-logit statistics. |
| `nanochat/tokenizer.py` | `instab/tokenizer.py` | Ported (rustbpe train, tiktoken encode, same special tokens). |
| `nanochat/dataset.py`, `dataloader.py` | `instab/data.py`, `scripts/prepare_data.py` | Rewritten (DECISIONS.md D3). Same ClimbMix and FineWeb-Edu shard URLs; also accepts local text files. |
| `scripts/base_train.py` | `instab/trainer.py` | Rewritten. Same schedules (warmup / warmdown LR, Muon momentum ramp, cosine WD) and LR/WD scaling rules, baked into config defaults (D5). |
| `checkpoint_manager.py`, `engine.py`, `core_eval.py`, `loss_eval.py`, `execution.py`, `chat_*`, `tok_*`, `base_eval.py` | – | Not used (no inference, SFT, RL or CORE eval). |

To compare against upstream when porting a fix:

```bash
git clone https://github.com/karpathy/nanochat /tmp/nanochat && git -C /tmp/nanochat checkout 92d63d4
diff <(sed -n '/class MLP/,/^class /p' /tmp/nanochat/nanochat/gpt.py) <(sed -n '/class MLP/,/^class /p' instab/model.py)
```
