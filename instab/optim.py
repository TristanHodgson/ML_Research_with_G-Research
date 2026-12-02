"""
Optimizer: nanoChat's combined Muon (2D block matrices) + AdamW (everything else).

Ported from nanoChat's nanochat/optim.py, simplified to a single rank (every run here fits on
one GPU; the ZeRO-2 sharding and async collectives were removed). The fused update kernels
are unchanged, so single-GPU numerics match upstream.

Additions:
  * matrix_optimizer = "adamw" option (failure family E)
  * global overrides for Adam eps / betas and a global lr_scale (families A and E)
  * the fused kernels are compiled only when enabled (CUDA), so CPU tests need no compiler
  * state_tensors(): per-parameter views of optimizer state for telemetry
"""

from __future__ import annotations

import torch
from torch import Tensor

from instab.config import OptimConfig

_COMPILE = False
_compiled: dict = {}


def set_compile(enabled: bool) -> None:
    global _COMPILE
    _COMPILE = enabled


def _maybe_compiled(fn, on_cuda: bool):
    if not (_COMPILE and on_cuda):
        return fn
    c = _compiled.get(fn.__name__)
    if c is None:
        c = _compiled[fn.__name__] = torch.compile(fn, dynamic=False, fullgraph=True)
    return c


def adamw_step_fused(p: Tensor, grad: Tensor, exp_avg: Tensor, exp_avg_sq: Tensor, step_t: Tensor, lr_t: Tensor,
                     beta1_t: Tensor, beta2_t: Tensor, eps_t: Tensor, wd_t: Tensor) -> None:
    """AdamW step (decoupled weight decay). Math in fp32, written back in the parameter's dtype."""
    p32, m32, v32, g32 = p.float(), exp_avg.float(), exp_avg_sq.float(), grad.float()
    p32.mul_(1 - lr_t * wd_t)
    m32.lerp_(g32, 1 - beta1_t)
    v32.lerp_(g32.square(), 1 - beta2_t)
    bias1 = 1 - beta1_t ** step_t
    bias2 = 1 - beta2_t ** step_t
    denom = (v32 / bias2).sqrt() + eps_t
    p32.add_(m32 / denom, alpha=-(lr_t / bias1))
    p.copy_(p32)
    exp_avg.copy_(m32)
    exp_avg_sq.copy_(v32)


# Polar Express coefficients (num_iters=5, safety_factor=2e-2, cushion=2), https://arxiv.org/pdf/2505.16932
polar_express_coeffs = [
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
]


def muon_step_fused(stacked_grads: Tensor, stacked_params: Tensor, momentum_buffer: Tensor,
                    second_momentum_buffer: Tensor, momentum_t: Tensor, lr_t: Tensor, wd_t: Tensor,
                    beta2_t: Tensor, ns_steps: int, red_dim: int) -> None:
    """Muon step: Nesterov momentum -> MuonEq row equilibration -> Polar Express orthogonalisation ->
    Muon+ renormalisation -> NorMuon variance reduction -> cautious weight decay + update. (Unchanged from nanoChat.)"""
    momentum = momentum_t.to(stacked_grads.dtype)
    momentum_buffer.lerp_(stacked_grads, 1 - momentum)
    g = stacked_grads.lerp_(momentum_buffer, momentum)
    X = g.bfloat16()
    target = X.float().norm(dim=(-2, -1), keepdim=True) / (X.size(-2) ** 0.5)
    row_norm = X.float().norm(dim=-1, keepdim=True).clamp_min(1e-6)
    X = X * (target / row_norm).to(X.dtype)
    X = X / (X.norm(dim=(-2, -1), keepdim=True) * 1.01 + 1e-6)
    if g.size(-2) > g.size(-1):
        for a, b, c in polar_express_coeffs[:ns_steps]:
            A = X.mT @ X
            B = b * A + c * (A @ A)
            X = a * X + X @ B
    else:
        for a, b, c in polar_express_coeffs[:ns_steps]:
            A = X @ X.mT
            B = b * A + c * (A @ A)
            X = a * X + B @ X
    g = X.to(stacked_params.dtype)
    target_norm = min(g.size(-2), g.size(-1)) ** 0.5
    current_norm = g.float().norm(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
    g = g * (target_norm / current_norm).to(g.dtype)
    beta2 = beta2_t.to(g.dtype)
    v_mean = g.float().square().mean(dim=red_dim, keepdim=True)
    red_dim_size = g.size(red_dim)
    v_norm = (v_mean.sum(dim=(-2, -1), keepdim=True) * red_dim_size).sqrt()
    second_momentum_buffer.lerp_(v_mean.to(dtype=second_momentum_buffer.dtype), 1 - beta2)
    step_size = second_momentum_buffer.clamp_min(1e-10).rsqrt()
    scaled_sq_sum = (v_mean * red_dim_size) * step_size.float().square()
    v_norm_new = scaled_sq_sum.sum(dim=(-2, -1), keepdim=True).sqrt()
    final_scale = step_size * (v_norm / v_norm_new.clamp_min(1e-10))
    g = g * final_scale.to(g.dtype)
    lr = lr_t.to(g.dtype)
    wd = wd_t.to(g.dtype)
    mask = (g * stacked_params) >= 0
    stacked_params.sub_(lr * g + lr * wd * stacked_params * mask)


class MuonAdamW(torch.optim.Optimizer):
    """Muon for groups with kind='muon' (all params in a group share a shape), AdamW for kind='adamw'."""

    def __init__(self, param_groups: list[dict]):
        super().__init__(param_groups, defaults={})
        # 0-D CPU tensors so that changing hyperparameters never triggers recompilation
        z = lambda: torch.tensor(0.0, dtype=torch.float32, device="cpu")  # noqa: E731
        self._a_step, self._a_lr, self._a_b1, self._a_b2, self._a_eps, self._a_wd = (z() for _ in range(6))
        self._m_mom, self._m_lr, self._m_wd, self._m_b2 = (z() for _ in range(4))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            if group["kind"] == "adamw":
                self._adamw(group)
            elif group["kind"] == "muon":
                self._muon(group)
            else:
                raise ValueError(f"unknown optimizer kind {group['kind']}")

    def _adamw(self, group):
        for p in group["params"]:
            if p.grad is None:
                continue
            state = self.state[p]
            if not state:
                state["step"] = 0
                state["exp_avg"] = torch.zeros_like(p)
                state["exp_avg_sq"] = torch.zeros_like(p)
            state["step"] += 1
            self._a_step.fill_(state["step"])
            self._a_lr.fill_(group["lr"])
            self._a_b1.fill_(group["betas"][0])
            self._a_b2.fill_(group["betas"][1])
            self._a_eps.fill_(group["eps"])
            self._a_wd.fill_(group["weight_decay"])
            fn = _maybe_compiled(adamw_step_fused, p.is_cuda)
            fn(p, p.grad, state["exp_avg"], state["exp_avg_sq"], self._a_step, self._a_lr, self._a_b1, self._a_b2,
               self._a_eps, self._a_wd)

    def _muon(self, group):
        params = group["params"]
        p0 = params[0]
        shape = p0.shape
        state = self.state[p0]
        if "momentum_buffer" not in state:
            state["momentum_buffer"] = torch.zeros(len(params), *shape, dtype=p0.dtype, device=p0.device)
            sshape = (len(params), shape[-2], 1) if shape[-2] >= shape[-1] else (len(params), 1, shape[-1])
            state["second_momentum_buffer"] = torch.zeros(sshape, dtype=p0.dtype, device=p0.device)
        red_dim = -1 if shape[-2] >= shape[-1] else -2
        grads = torch.stack([p.grad for p in params])
        stacked = torch.stack(params)
        self._m_mom.fill_(group["momentum"])
        self._m_b2.fill_(group["beta2"])
        self._m_lr.fill_(group["lr"] * max(1.0, shape[-2] / shape[-1]) ** 0.5)
        self._m_wd.fill_(group["weight_decay"])
        fn = _maybe_compiled(muon_step_fused, p0.is_cuda)
        fn(grads, stacked, state["momentum_buffer"], state["second_momentum_buffer"], self._m_mom, self._m_lr,
           self._m_wd, self._m_b2, group["ns_steps"], red_dim)
        torch._foreach_copy_(params, list(stacked.unbind(0)))

    def state_tensors(self, names: dict[Tensor, str]) -> list[tuple[str, str, Tensor]]:
        """(param name, 'opt_m' | 'opt_v', tensor) for every parameter with optimizer state.

        AdamW: exp_avg / exp_avg_sq. Muon: momentum buffer / factored second moment (one row/col vector)."""
        out = []
        for group in self.param_groups:
            if group["kind"] == "adamw":
                for p in group["params"]:
                    st = self.state.get(p)
                    if st:
                        out.append((names[p], "opt_m", st["exp_avg"]))
                        out.append((names[p], "opt_v", st["exp_avg_sq"]))
            else:
                st = self.state.get(group["params"][0])
                if st and "momentum_buffer" in st:
                    for i, p in enumerate(group["params"]):
                        out.append((names[p], "opt_m", st["momentum_buffer"][i]))
                        out.append((names[p], "opt_v", st["second_momentum_buffer"][i]))
        return out


def setup_optimizer(model, ocfg: OptimConfig) -> MuonAdamW:
    """nanoChat's parameter grouping and per-group hyperparameters, with the project's overrides applied."""
    d = model.dims.n_embd
    dmodel_lr_scale = (d / 768) ** -0.5  # AdamW lr ∝ 1/sqrt(d_model), tuned at d=768 (nanoChat)
    s = ocfg.lr_scale

    def adam(params, lr, betas, wd):
        b1 = ocfg.adam_beta1 if ocfg.adam_beta1 > 0 else betas[0]
        b2 = ocfg.adam_beta2 if ocfg.adam_beta2 > 0 else betas[1]
        return dict(kind="adamw", params=params, lr=lr * s, betas=(b1, b2), eps=ocfg.adam_eps, weight_decay=wd)

    matrix_params = list(model.transformer.h.parameters())
    groups = [
        adam([model.lm_head.weight], ocfg.unembedding_lr * dmodel_lr_scale, (0.8, 0.96), 0.01),
        adam([model.transformer.wte.weight], ocfg.embedding_lr * dmodel_lr_scale, (0.8, 0.995), 0.001),
        adam([model.resid_lambdas], ocfg.scalar_lr * 0.01, (0.8, 0.95), 0.05),
        adam([model.x0_lambdas], ocfg.scalar_lr, (0.96, 0.95), 0.0),
    ]
    ve = list(model.value_embeds.parameters())
    if ve:
        groups.append(adam(ve, ocfg.embedding_lr * dmodel_lr_scale * 0.5, (0.8, 0.995), 0.01))
    misc = [p for n in ("smear_lambda", "backout_lambda") if (p := getattr(model, n, None)) is not None]
    if getattr(model, "smear_gate", None) is not None:
        misc.insert(0, model.smear_gate.weight)
    if misc:
        groups.append(adam(misc, 0.2, (0.8, 0.95), 0.0))
    if ocfg.matrix_optimizer == "muon":
        for shape in sorted({p.shape for p in matrix_params}):
            groups.append(dict(kind="muon", params=[p for p in matrix_params if p.shape == shape],
                               lr=ocfg.matrix_lr * s, momentum=0.95, ns_steps=5, beta2=ocfg.muon_beta2,
                               weight_decay=ocfg.weight_decay))
    else:
        groups.append(adam(matrix_params, ocfg.adamw_matrix_lr, (0.9, 0.95), ocfg.adamw_matrix_wd))
    n_grouped = sum(len(g["params"]) for g in groups)
    assert n_grouped == len(list(model.parameters())), "every parameter must be in exactly one optimizer group"
    opt = MuonAdamW(groups)
    for g in opt.param_groups:
        g["initial_lr"] = g["lr"]
        g["initial_wd"] = g["weight_decay"]
    return opt
