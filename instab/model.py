"""
GPT model, ported from nanoChat's nanochat/gpt.py (pinned commit: see docs/UPSTREAM.md).

Kept from nanoChat: rotary embeddings, QK-norm, untied embeddings, relu^2 MLP, parameter-free
RMSNorm, no biases, value embeddings (ResFormer), smear gate, backout, per-layer residual/x0
scalars, logit softcap, fp32 master weights with bf16 compute.

Added for this project:
  * switches for the stabilisers and architecture used by the failure families
    (qk_norm, logit_softcap, mlp = relu2|swiglu|gelu, value_embeds, smear, backout, z-loss)
  * initialisation knobs (init_scale, embed/lm_head std, zero-init projections)
  * telemetry taps: residual stream after each block, attention logits/entropy, output logits
  * device-independent initialisation from an explicit seed (init on CPU, then move)

Removed: KV-cache inference, generation, FLOP/bandwidth helpers.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from instab.attention import attention_logit_stats, causal_attention
from instab.config import ModelConfig
from instab.telemetry import act_stats


def norm(x):
    return F.rms_norm(x, (x.size(-1),))


class Linear(nn.Linear):
    """nn.Linear that casts its (fp32 master) weight to the input dtype: bf16 compute, fp32 optimizer state."""

    def forward(self, x):
        return F.linear(x, self.weight.to(dtype=x.dtype))


def has_ve(layer_idx: int, n_layer: int) -> bool:
    """Value embeddings on alternating layers, always including the last (nanoChat)."""
    return layer_idx % 2 == (n_layer - 1) % 2


def apply_rotary_emb(x, cos, sin):
    d = x.shape[3] // 2
    x1, x2 = x[..., :d], x[..., d:]
    return torch.cat([x1 * cos + x2 * sin, x1 * (-sin) + x2 * cos], 3)


@dataclass
class Dims:
    n_layer: int
    n_embd: int
    n_head: int
    n_kv_head: int
    head_dim: int
    mlp_hidden: int
    vocab_size: int
    padded_vocab: int
    seq_len: int


def model_dims(cfg: ModelConfig, vocab_size: int) -> Dims:
    base = cfg.depth * cfg.aspect_ratio
    n_embd = -(-base // cfg.head_dim) * cfg.head_dim  # round up to a multiple of head_dim
    n_head = n_embd // cfg.head_dim
    n_kv = cfg.n_kv_head or n_head
    assert n_head % n_kv == 0
    hidden = int(round(cfg.mlp_hidden_mult * n_embd / 64)) * 64
    padded = -(-vocab_size // 64) * 64
    return Dims(cfg.depth, n_embd, n_head, n_kv, cfg.head_dim, hidden, vocab_size, padded, cfg.seq_len)


@dataclass(eq=False)  # compared and hashed by identity, like the modules that share it
class RuntimeCtx:
    """Mutable per-model runtime settings that are not part of the architecture."""
    telemetry: object = None
    attn_backend: str = "sdpa"
    deterministic: bool = True


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: ModelConfig, dims: Dims, layer_idx: int, ctx: RuntimeCtx):
        super().__init__()
        self.cfg, self.layer_idx, self.ctx = cfg, layer_idx, ctx
        self.n_head, self.n_kv_head, self.head_dim = dims.n_head, dims.n_kv_head, dims.head_dim
        d = dims.n_embd
        self.c_q = Linear(d, self.n_head * self.head_dim, bias=False)
        self.c_k = Linear(d, self.n_kv_head * self.head_dim, bias=False)
        self.c_v = Linear(d, self.n_kv_head * self.head_dim, bias=False)
        self.c_proj = Linear(d, d, bias=False)
        self.ve_gate_channels = 12
        use_ve = cfg.value_embeds and has_ve(layer_idx, dims.n_layer)
        self.ve_gate = Linear(self.ve_gate_channels, self.n_kv_head, bias=False) if use_ve else None

    def forward(self, x, ve, cos_sin, window):
        B, T, C = x.size()
        q = self.c_q(x).view(B, T, self.n_head, self.head_dim)
        k = self.c_k(x).view(B, T, self.n_kv_head, self.head_dim)
        v = self.c_v(x).view(B, T, self.n_kv_head, self.head_dim)
        if ve is not None:
            ve = ve.view(B, T, self.n_kv_head, self.head_dim)
            gate = 3 * torch.sigmoid(self.ve_gate(x[..., :self.ve_gate_channels]))
            v = v + gate.unsqueeze(-1) * ve
        cos, sin = cos_sin
        q, k = apply_rotary_emb(q, cos, sin), apply_rotary_emb(k, cos, sin)
        if self.cfg.qk_norm:
            q, k = norm(q) * self.cfg.qk_scale, norm(k) * self.cfg.qk_scale
        tel = self.ctx.telemetry
        if tel is not None and tel.wants("attention"):
            tel.record(f"attn.{self.layer_idx}", "attn", attention_logit_stats(q, k, window, tel.attention_rows))
        y = causal_attention(q, k, v, window, self.ctx.attn_backend, self.ctx.deterministic)
        return self.c_proj(y.contiguous().view(B, T, -1))


class MLP(nn.Module):
    def __init__(self, cfg: ModelConfig, dims: Dims):
        super().__init__()
        self.kind = cfg.mlp
        h = dims.mlp_hidden
        self.c_fc = Linear(dims.n_embd, 2 * h if self.kind == "swiglu" else h, bias=False)
        self.c_proj = Linear(h, dims.n_embd, bias=False)

    def forward(self, x):
        x = self.c_fc(x)
        if self.kind == "relu2":
            x = F.relu(x).square()
        elif self.kind == "gelu":
            x = F.gelu(x)
        else:  # swiglu
            gate, up = x.chunk(2, dim=-1)
            x = F.silu(gate) * up
        return self.c_proj(x)


class Block(nn.Module):
    def __init__(self, cfg, dims, layer_idx, ctx):
        super().__init__()
        self.attn = CausalSelfAttention(cfg, dims, layer_idx, ctx)
        self.mlp = MLP(cfg, dims)

    def forward(self, x, ve, cos_sin, window):
        x = x + self.attn(norm(x), ve, cos_sin, window)
        x = x + self.mlp(norm(x))
        return x


class GPT(nn.Module):
    """Construct on the meta device, then call materialize(seed) (see build_model)."""

    def __init__(self, cfg: ModelConfig, vocab_size: int, compute_dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        self.cfg = cfg
        self.dims = dims = model_dims(cfg, vocab_size)
        self.compute_dtype = compute_dtype
        self.ctx = RuntimeCtx()
        self.windows = self._compute_windows()
        self.transformer = nn.ModuleDict({
            "wte": nn.Embedding(dims.padded_vocab, dims.n_embd),
            "h": nn.ModuleList([Block(cfg, dims, i, self.ctx) for i in range(dims.n_layer)]),
        })
        self.lm_head = Linear(dims.n_embd, dims.padded_vocab, bias=False)
        self.resid_lambdas = nn.Parameter(torch.ones(dims.n_layer))
        self.x0_lambdas = nn.Parameter(torch.zeros(dims.n_layer))
        if cfg.smear:
            self.smear_gate = Linear(24, 1, bias=False)
            self.smear_lambda = nn.Parameter(torch.zeros(1))
        if cfg.backout:
            self.backout_lambda = nn.Parameter(0.2 * torch.ones(1))
        kv_dim = dims.n_kv_head * dims.head_dim
        self.value_embeds = nn.ModuleDict({
            str(i): nn.Embedding(dims.padded_vocab, kv_dim)
            for i in range(dims.n_layer) if cfg.value_embeds and has_ve(i, dims.n_layer)
        })
        cos, sin = self._rotary(dims.seq_len, dims.head_dim, device="meta")
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        # Per-forward output-logit statistics (0-d tensors), read by the trainer.
        self.aux: dict[str, torch.Tensor] = {}

    # ------------------------------------------------------------------ init
    def _compute_windows(self) -> list[int]:
        T = self.dims.seq_len
        short = -(-T // 4 // 128) * 128
        pat = self.cfg.window_pattern.upper()
        w = [T if pat[i % len(pat)] == "L" else short for i in range(self.dims.n_layer)]
        w[-1] = T
        return w

    def _rotary(self, seq_len, head_dim, base=100000, device=None):
        ch = torch.arange(0, head_dim, 2, dtype=torch.float32, device=device)
        inv_freq = 1.0 / (base ** (ch / head_dim))
        t = torch.arange(seq_len, dtype=torch.float32, device=device)
        freqs = torch.outer(t, inv_freq)
        cos, sin = freqs.cos().to(self.compute_dtype), freqs.sin().to(self.compute_dtype)
        return cos[None, :, None, :], sin[None, :, None, :]

    @torch.no_grad()
    def init_weights(self, seed: int) -> None:
        """nanoChat initialisation, with knobs. Uses its own generator, so it is independent of global RNG state."""
        g = torch.Generator(device=self.lm_head.weight.device).manual_seed(seed)
        c = self.cfg
        d = self.dims.n_embd
        nn.init.normal_(self.transformer.wte.weight, 0.0, c.embed_init_std, generator=g)
        nn.init.normal_(self.lm_head.weight, 0.0, c.lm_head_init_std, generator=g)
        s = 3 ** 0.5 * d ** -0.5 * c.init_scale  # uniform bound with the same std as N(0, 1/d)
        for block in self.transformer.h:
            for lin in (block.attn.c_q, block.attn.c_k, block.attn.c_v):
                nn.init.uniform_(lin.weight, -s, s, generator=g)
            nn.init.uniform_(block.mlp.c_fc.weight, -0.4 * s, 0.4 * s, generator=g)
            for proj in (block.attn.c_proj, block.mlp.c_proj):
                if c.zero_init_proj:
                    nn.init.zeros_(proj.weight)
                else:
                    sp = 3 ** 0.5 * proj.in_features ** -0.5 * c.init_scale * c.proj_init_scale
                    nn.init.uniform_(proj.weight, -sp, sp, generator=g)
            if block.attn.ve_gate is not None:
                nn.init.uniform_(block.attn.ve_gate.weight, 0.0, 0.02, generator=g)
        n = self.dims.n_layer
        for i in range(n):
            self.resid_lambdas[i] = 1.15 - 0.10 * i / max(n - 1, 1)
            self.x0_lambdas[i] = 0.20 - 0.15 * i / max(n - 1, 1)
        if c.smear:
            nn.init.zeros_(self.smear_lambda)
            nn.init.uniform_(self.smear_gate.weight, 0.0, 0.02, generator=g)
        if c.backout:
            nn.init.constant_(self.backout_lambda, 0.2)
        for ve in self.value_embeds.values():
            nn.init.uniform_(ve.weight, -s, s, generator=g)
        self.restore_buffers()
        # Embedding tables in the compute dtype (as nanoChat): the optimizer tolerates it and it saves memory.
        self.transformer.wte.to(dtype=self.compute_dtype)
        for ve in self.value_embeds.values():
            ve.to(dtype=self.compute_dtype)

    def restore_buffers(self) -> None:
        """(Re)compute the non-persistent buffers (rotary tables): at init, and after load_state_dict.

        Always computed on CPU, then moved. Init runs on CPU (build_model), while a checkpoint is loaded into a
        model already on the GPU; CUDA's pow/cos/sin can differ from CPU's in the last bit, so recomputing the
        tables there broke bitwise replay and resume on GPU (first seen on an L4, DECISIONS D17)."""
        cos, sin = self._rotary(self.dims.seq_len, self.dims.head_dim, device="cpu")
        dev = self.lm_head.weight.device
        self.cos, self.sin = cos.to(dev), sin.to(dev)

    # --------------------------------------------------------------- forward
    def forward(self, idx: torch.Tensor, targets: torch.Tensor, z_loss: float = 0.0,
                reduction: str = "mean") -> torch.Tensor:
        """Returns the training loss (reduction="mean") or the per-token loss (B, T) (reduction="none").
        With reduction="mean", also sets self.aux to output-logit statistics."""
        B, T = idx.shape
        tel = self.ctx.telemetry
        cos_sin = self.cos[:, :T], self.sin[:, :T]
        x = norm(self.transformer.wte(idx).to(self.compute_dtype))
        if self.cfg.smear:
            gate = self.smear_lambda.to(x.dtype) * torch.sigmoid(self.smear_gate(x[:, 1:, :24]))
            x = torch.cat([x[:, :1], x[:, 1:] + gate * x[:, :-1]], dim=1)
        x0 = x
        backout_layer = self.dims.n_layer // 2
        x_backout = None
        for i, block in enumerate(self.transformer.h):
            x = self.resid_lambdas[i] * x + self.x0_lambdas[i] * x0
            ve = self.value_embeds[str(i)](idx).to(x.dtype) if str(i) in self.value_embeds else None
            x = block(x, ve, cos_sin, self.windows[i])
            if tel is not None and tel.wants("residual"):
                with torch.no_grad():
                    tel.record(f"resid.{i}", "resid", act_stats(x.reshape(-1, x.size(-1))))
            if i == backout_layer:
                x_backout = x
        if self.cfg.backout:
            x = x - self.backout_lambda.to(x.dtype) * x_backout
        x = norm(x)
        logits = self.lm_head(x)[..., :self.dims.vocab_size].float()
        with torch.no_grad():
            raw_absmax = logits.abs().amax()
            raw_rms = logits.pow(2).mean().sqrt()
        cap = self.cfg.logit_softcap
        if cap > 0:
            logits = cap * torch.tanh(logits / cap)
        flat = logits.view(-1, logits.size(-1))
        if reduction == "none":
            return F.cross_entropy(flat, targets.reshape(-1), reduction="none").view(B, T)
        loss = F.cross_entropy(flat, targets.reshape(-1))
        if z_loss > 0:
            lse = torch.logsumexp(flat, dim=-1)
            loss = loss + z_loss * lse.square().mean()
            lse = lse.detach()
        else:
            with torch.no_grad():
                lse = torch.logsumexp(flat, dim=-1)
        self.aux = {"logits_absmax": raw_absmax, "logits_rms": raw_rms, "z_mean": lse.mean(), "z_max": lse.amax()}
        return loss

    # ----------------------------------------------------------------- misc
    def param_counts(self) -> dict[str, int]:
        blocks = sum(p.numel() for p in self.transformer.h.parameters())
        emb = self.transformer.wte.weight.numel() + sum(p.numel() for p in self.value_embeds.parameters())
        head = self.lm_head.weight.numel()
        total = sum(p.numel() for p in self.parameters())
        return {"blocks": blocks, "embeddings": emb, "lm_head": head, "other": total - blocks - emb - head,
                "total": total}

    def flops_per_token(self) -> float:
        """6 * matmul params + attention (PaLM convention), as in nanoChat."""
        matmul = sum(m.weight.numel() for m in self.modules() if isinstance(m, nn.Linear))
        h, q = self.dims.n_head, self.dims.head_dim
        attn = sum(12 * h * q * min(w, self.dims.seq_len) for w in self.windows)
        return 6 * matmul + attn


def build_model(cfg: ModelConfig, vocab_size: int, seed: int, device: str | torch.device,
                compute_dtype: torch.dtype = torch.bfloat16) -> GPT:
    """Build on meta, materialise and initialise on CPU (device-independent weights), then move to `device`."""
    with torch.device("meta"):
        model = GPT(cfg, vocab_size, compute_dtype)
    model.to_empty(device="cpu")
    model.init_weights(seed)
    return model.to(device)

