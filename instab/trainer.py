"""
Training loop. One `Trainer` class serves three uses, so that they share the exact same step code:

  * fresh runs        Trainer(cfg, run_dir).run()
  * resumed runs      Trainer.from_run_dir(run_dir).run()   (after preemption; bitwise identical continuation)
  * replay            instab.replay (load a checkpoint, re-run steps, optionally with extra hooks)

Run directory layout (see docs/DATASET.md):
  config.json  env.json  git.diff  status.json  events.jsonl  train.log
  checkpoints/ckpt_XXXXXX.pt  stats/{tensors,scalars}_*.parquet  dense/dense_XXXXXX.pt
"""

from __future__ import annotations

import json
import logging
import math
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from instab import fp8 as fp8mod
from instab import optim as optmod
from instab.attention import resolve_backend
from instab.checkpoint import (RingBuffer, apply_retention, list_checkpoints, load_checkpoint, save_checkpoint)
from instab.common import (atomic_write_json, atomic_write_text, autodetect_device, compute_dtype_for,
                           configure_compile, configure_determinism, resolve_dataset, environment_info, git_diff,
                           runs_root, setup_logging)
from instab.config import RunConfig, config_from_json, save_config, to_dict, trajectory_hash
from instab.data import BatchSource, TokenFile, val_batches
from instab.model import build_model
from instab.telemetry import StatsWriter, Telemetry, foreach_stats, truncate_from

log = logging.getLogger("instab")

CHECKPOINT_FORMAT = 1


# ----------------------------------------------------------------------------
# Schedules (nanoChat)

def lr_multiplier(step: int, num_steps: int, warmup: int, warmdown_ratio: float, final_frac: float) -> float:
    warmdown = round(warmdown_ratio * num_steps)
    if step < warmup:
        return (step + 1) / warmup
    if step <= num_steps - warmdown:
        return 1.0
    progress = (num_steps - step) / warmdown
    return progress + (1 - progress) * final_frac


def muon_momentum(step: int, num_steps: int, warmdown_ratio: float) -> float:
    warmdown = round(warmdown_ratio * num_steps)
    start = num_steps - warmdown
    if step < 400:
        f = step / 400
        return (1 - f) * 0.85 + f * 0.97
    if step >= start:
        p = (step - start) / max(warmdown, 1)
        return 0.97 * (1 - p) + 0.90 * p
    return 0.97


def wd_multiplier(step: int, num_steps: int, kind: str) -> float:
    return 0.5 * (1 + math.cos(math.pi * step / num_steps)) if kind == "cosine" else 1.0


# ----------------------------------------------------------------------------
# Online failure monitor. Decides only when to stop; labels are computed offline (labels.py).

@dataclass
class FailureMonitor:
    delta: float
    patience: int
    ceiling: float
    min_steps: int
    ema: float = 0.0
    n: int = 0
    min_ema: float = math.inf
    above: int = 0
    stop_reason: str | None = None
    stop_step: int | None = None
    ema_beta: float = 0.9

    def update(self, step: int, loss: float, nonfinite: bool) -> str | None:
        if self.stop_reason is not None:
            return None
        if nonfinite or not math.isfinite(loss):
            return self._stop("nonfinite", step)
        self.ema = self.ema_beta * self.ema + (1 - self.ema_beta) * loss
        self.n += 1
        ema = self.ema / (1 - self.ema_beta ** self.n)
        if ema > self.ceiling and step >= self.min_steps:
            return self._stop("loss_ceiling", step)
        self.min_ema = min(self.min_ema, ema)
        self.above = self.above + 1 if ema - self.min_ema > self.delta else 0
        if self.above >= self.patience and step >= self.min_steps:
            return self._stop("divergence", step)
        return None

    def _stop(self, reason, step):
        self.stop_reason, self.stop_step = reason, step
        return reason

    def smoothed(self) -> float:
        return self.ema / (1 - self.ema_beta ** self.n) if self.n else float("nan")

    def state_dict(self):
        return {k: getattr(self, k) for k in ("ema", "n", "min_ema", "above", "stop_reason", "stop_step")}

    def load_state_dict(self, d):
        for k, v in d.items():
            setattr(self, k, v)


@dataclass
class StepOutput:
    step: int
    scalars: dict
    tensor_stats: tuple | None = None
    extra: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------

class Trainer:
    def __init__(self, cfg: RunConfig, run_dir: str | Path | None = None, *, write: bool = True):
        self.cfg = cfg
        self.write = write and run_dir is not None
        self.run_dir = Path(run_dir) if run_dir is not None else None
        rt = cfg.runtime
        self.device = torch.device(rt.device or autodetect_device())
        configure_determinism(rt.deterministic)
        compile_on = rt.compile and self.device.type == "cuda"
        if compile_on:
            configure_compile()
        fp8mod.set_compile(compile_on)
        optmod.set_compile(compile_on)
        self.dtype = compute_dtype_for(self.device.type)

        # --- data
        self.data_dir = resolve_dataset(cfg.data.dataset)
        self.train_data = TokenFile(self.data_dir, "train")
        self.val_data = TokenFile(self.data_dir, "val")
        vocab = cfg.model.vocab_size or self.train_data.vocab_size
        if vocab < self.train_data.vocab_size:
            raise ValueError(f"model.vocab_size={vocab} < data vocab {self.train_data.vocab_size}")
        T, B = cfg.model.seq_len, cfg.data.device_batch_size
        if cfg.data.total_batch_size % (B * T):
            raise ValueError(f"total_batch_size {cfg.data.total_batch_size} is not a multiple of B*T={B * T}")
        self.grad_accum = cfg.data.total_batch_size // (B * T)
        self.batches = BatchSource(self.train_data, T, B, self.grad_accum, cfg.data_seed, self.device,
                                   cfg.data.shocks, subset_tokens=cfg.data.subset_tokens)

        # --- model (initialised on CPU from cfg.seed, so weights do not depend on the device)
        self.model = build_model(cfg.model, vocab, cfg.seed, self.device, self.dtype)
        self.fp8_layers = fp8mod.convert_to_fp8(self.model, cfg.fp8) if cfg.fp8.enabled else []
        if cfg.fp8.enabled and not self.fp8_layers:
            raise ValueError("fp8.enabled but no layer matched fp8.include")
        self.model.ctx.attn_backend = resolve_backend(rt.attn_backend, self.dtype, self.device.type)
        self.model.ctx.deterministic = rt.deterministic
        self.param_names = {p: n for n, p in self.model.named_parameters()}

        # --- optimizer
        self.opt = optmod.setup_optimizer(self.model, cfg.optim)

        # --- telemetry
        tc = cfg.telemetry
        self.tel = Telemetry(self.device, tc.enabled, tc.every)
        self.tel.want = {"activations": tc.activations, "params": tc.params, "residual": tc.residual,
                         "attention": tc.attention}
        self.tel.attention_rows = tc.attention_rows
        self.model.ctx.telemetry = self.tel
        for m in fp8mod.fp8_modules(self.model):
            m.telemetry = self.tel

        fc = cfg.failure
        ceiling = fc.loss_ceiling if fc.loss_ceiling > 0 else math.log(vocab) + 2.0
        self.monitor = FailureMonitor(fc.divergence_delta, fc.divergence_patience, ceiling, fc.min_steps)
        cc = cfg.checkpoint
        self.ring = RingBuffer(cc.ring_size, self.device, cc.ring_grads, cc.ring_optimizer) if self.write else None

        self.step = 0
        self.tokens = 0
        self.total_time = 0.0
        self.hooks: list = []  # callables(trainer, phase, **kw); used by replay to add features
        self.writer: StatsWriter | None = None

    # ------------------------------------------------------------------ setup
    @classmethod
    def from_run_dir(cls, run_dir: str | Path, **overrides) -> "Trainer":
        cfg = config_from_json(Path(run_dir) / "config.json")
        for k, v in overrides.items():
            sec, _, key = k.partition(".")
            setattr(getattr(cfg, sec), key, v)
        return cls(cfg, run_dir)

    def describe(self) -> dict:
        m = self.model
        return {
            "dims": vars(m.dims), "params": m.param_counts(), "fp8_layers": len(self.fp8_layers),
            "flops_per_token": m.flops_per_token(), "grad_accum": self.grad_accum,
            "attn_backend": m.ctx.attn_backend, "device": str(self.device), "train_rows": self.batches.N,
            "trajectory_hash": trajectory_hash(self.cfg),
        }

    def plan(self) -> str:
        """Human-readable summary of what this run will do (printed at start and by train.py --dry-run)."""
        c, d = self.cfg, self.model.dims
        pc = self.model.param_counts()
        o, s, f = c.optim, c.schedule, c.fp8
        tokens = s.num_steps * c.data.total_batch_size
        unique = self.batches.N * c.model.seq_len
        n = human_count
        if f.enabled:
            prec = (f"FP8 ({len(self.fp8_layers)} layers), {f.fwd_format} fwd / {f.bwd_format} grads, {f.scaling} "
                    f"scaling, {f.granularity} scales" + (", pow2" if f.pow2_scales else "")
                    + (f", margin {f.margin}" if f.margin else "") + f", {f.backend}")
        else:
            prec = "bf16 (FP8 off)"
        mo = o.matrix_optimizer
        mlr = (o.matrix_lr if mo == "muon" else o.adamw_matrix_lr) * o.lr_scale
        mwd = o.weight_decay if mo == "muon" else o.adamw_matrix_wd
        sub = f", first {n(unique)} used" if c.data.subset_tokens else ""
        lines = [
            f"model      depth {d.n_layer}, width {d.n_embd}, {d.n_head} heads, seq {d.seq_len}, vocab {d.vocab_size}, "
            f"mlp {c.model.mlp}; {n(pc['total'])} params ({n(pc['blocks'])} in blocks)",
            f"precision  {prec}",
            f"data       {c.data.dataset} ({self.data_dir}): {n(self.train_data.num_rows(c.model.seq_len) * c.model.seq_len)}"
            f" train tokens{sub}",
            f"length     {s.num_steps} steps x {c.data.total_batch_size:,} tokens = {n(tokens)} tokens "
            f"({tokens / unique:.2f} epochs, {tokens / pc['total']:.1f} tokens/param)",
            f"optimizer  {mo} for block matrices (lr {mlr:.4g}), AdamW for embeddings/head/scalars; "
            f"lr_scale {o.lr_scale:g}, weight decay {mwd:g}"
            + (f", grad clip {o.grad_clip:g}" if o.grad_clip else "") + (f", z-loss {o.z_loss:g}" if o.z_loss else ""),
            f"schedule   warmup {s.warmup_steps} steps, warmdown over last {s.warmdown_ratio:.0%} to "
            f"{s.final_lr_frac:g} x peak",
            f"hardware   {self.device}, {c.data.device_batch_size} x {c.model.seq_len} per micro-step, "
            f"{self.grad_accum} micro-steps per step, attention {self.model.ctx.attn_backend}",
            f"seed       {c.seed} (data order {c.data_seed})",
        ]
        if self.run_dir is not None:
            lines.append(f"output     {self.run_dir}")
        return "\n".join(lines)

    # ------------------------------------------------------------------ state
    def state_dict(self) -> dict:
        rng = {"torch": torch.get_rng_state(), "numpy": np.random.get_state()}
        if self.device.type == "cuda":
            rng["cuda"] = torch.cuda.get_rng_state_all()
        return {
            "format": CHECKPOINT_FORMAT,
            "step": self.step,
            "trajectory_hash": trajectory_hash(self.cfg),
            "data": data_identity(self.train_data.meta),
            "model": self.model.state_dict(),
            "optimizer": self.opt.state_dict(),
            "monitor": self.monitor.state_dict(),
            "loop": {"tokens": self.tokens, "total_time": self.total_time},
            "rng": rng,
        }

    def load_state_dict(self, sd: dict, strict_hash: bool = True) -> None:
        if strict_hash and sd.get("trajectory_hash") != trajectory_hash(self.cfg):
            raise ValueError("checkpoint was produced by a different trajectory config; "
                             "pass strict_hash=False to load anyway")
        if strict_hash and "data" in sd and sd["data"] != data_identity(self.train_data.meta):
            raise ValueError(f"checkpoint was trained on different data: {sd['data']} vs "
                             f"{data_identity(self.train_data.meta)} (data.dataset = {self.cfg.data.dataset!r})")
        self.model.load_state_dict(sd["model"], strict=True)
        self.model.restore_buffers()
        self.opt.load_state_dict(sd["optimizer"])
        self.monitor.load_state_dict(sd["monitor"])
        self.tokens = sd["loop"]["tokens"]
        self.total_time = sd["loop"]["total_time"]
        self.step = sd["step"]
        torch.set_rng_state(sd["rng"]["torch"])
        np.random.set_state(sd["rng"]["numpy"])
        if "cuda" in sd["rng"] and self.device.type == "cuda":
            torch.cuda.set_rng_state_all(sd["rng"]["cuda"])

    def load_checkpoint(self, step: int, run_dir: str | Path | None = None, strict_hash: bool = True) -> None:
        self.load_state_dict(load_checkpoint(run_dir or self.run_dir, step), strict_hash=strict_hash)

    # ------------------------------------------------------------------ steps
    def _set_hparams(self, step: int) -> dict:
        s = self.cfg.schedule
        lrm = lr_multiplier(step, s.num_steps, s.warmup_steps, s.warmdown_ratio, s.final_lr_frac)
        mom = muon_momentum(step, s.num_steps, s.warmdown_ratio)
        wdm = wd_multiplier(step, s.num_steps, s.weight_decay_schedule)
        for g in self.opt.param_groups:
            g["lr"] = g["initial_lr"] * lrm
            if g["kind"] == "muon":
                g["momentum"] = mom
                g["weight_decay"] = g["initial_wd"] * wdm
        return {"lr_mult": lrm, "muon_momentum": mom, "wd_mult": wdm}

    def _call_hooks(self, phase: str, **kw) -> None:
        for h in self.hooks:
            h(self, phase, **kw)

    def train_step(self) -> StepOutput:
        """Run one optimizer step (all micro-steps). Returns per-step scalars and tensor stats."""
        step = self.step
        model, opt, tel = self.model, self.opt, self.tel
        t0 = time.perf_counter()
        tel.begin_step(step)
        hp = self._set_hparams(step)
        self._call_hooks("step_start", step=step)

        losses = []
        aux_max = {"logits_absmax": [], "z_max": []}
        aux_mean = {"logits_rms": [], "z_mean": []}
        for micro in range(self.grad_accum):
            x, y = self.batches.batch(step, micro)
            tel.begin_micro()
            self._call_hooks("micro_start", step=step, micro=micro, x=x, y=y)
            loss = model(x, y, z_loss=self.cfg.optim.z_loss)
            (loss / self.grad_accum).backward()
            tel.end_micro()
            losses.append(loss.detach())
            for k in aux_max:
                aux_max[k].append(model.aux[k])
            for k in aux_mean:
                aux_mean[k].append(model.aux[k])

        params = [p for p in model.parameters()]
        names = [self.param_names[p] for p in params]
        grads = [p.grad for p in params]
        grad_norms = torch.stack(torch._foreach_norm([g.float() for g in grads]))
        grad_norm = torch.linalg.vector_norm(grad_norms)
        if self.cfg.optim.grad_clip > 0:
            coef = (self.cfg.optim.grad_clip / (grad_norm + 1e-6)).clamp(max=1.0)
            torch._foreach_mul_(grads, coef)
        want_params = tel.wants("params")
        if want_params:
            tel.record_many(names, "weight", foreach_stats([p.detach() for p in params]))
            tel.record_many(names, "grad", foreach_stats(grads))
        before = [p.detach().clone() for p in params]
        self._call_hooks("before_optimizer", step=step)
        if self.ring is not None:
            self.ring.wait()
        opt.step()
        updates = torch._foreach_sub([p.detach() for p in params], before)
        del before
        upd_norms = torch.stack(torch._foreach_norm([u.float() for u in updates]))
        par_norms = torch.stack(torch._foreach_norm([p.detach().float() for p in params]))
        if want_params:
            tel.record_many(names, "update", foreach_stats(updates))
            st = opt.state_tensors(self.param_names)
            for kind in ("opt_m", "opt_v"):
                sel = [(n, t) for n, k, t in st if k == kind]
                if sel:
                    tel.record_many([n for n, _ in sel], kind, foreach_stats([t for _, t in sel]))
        del updates
        if self.ring is not None and step % self.cfg.checkpoint.ring_every == 0:
            self.ring.snapshot(step, model, opt, self.param_names)
        self._call_hooks("after_optimizer", step=step)
        model.zero_grad(set_to_none=True)

        loss_t = torch.stack(losses)
        dev_scalars = {
            "loss": loss_t.mean(), "loss_max_micro": loss_t.amax(),
            "grad_norm": grad_norm,
            "param_norm": torch.linalg.vector_norm(par_norms),
            "update_norm": torch.linalg.vector_norm(upd_norms),
            "nonfinite_grads": (~torch.isfinite(grad_norms)).sum().float(),
            "nonfinite_params": (~torch.isfinite(par_norms)).sum().float(),
            "logits_absmax": torch.stack(aux_max["logits_absmax"]).amax(),
            "z_max": torch.stack(aux_max["z_max"]).amax(),
            "logits_rms": torch.stack(aux_mean["logits_rms"]).mean(),
            "z_mean": torch.stack(aux_mean["z_mean"]).mean(),
        }
        keys = list(dev_scalars)
        vals = torch.stack([v.float() for v in dev_scalars.values()]).cpu().tolist()  # the one host sync
        scalars = dict(zip(keys, vals))
        tstats = tel.end_step()
        dt = time.perf_counter() - t0
        scalars["update_ratio"] = scalars["update_norm"] / scalars["param_norm"] if scalars["param_norm"] else float("nan")
        scalars.update(hp)
        oc = self.cfg.optim
        scalars["lr_matrix"] = (oc.matrix_lr if oc.matrix_optimizer == "muon" else oc.adamw_matrix_lr) \
            * oc.lr_scale * hp["lr_mult"]
        scalars["dt"] = dt
        self.tokens += self.cfg.data.total_batch_size
        scalars["tokens"] = self.tokens
        self.total_time += dt
        self.step += 1
        return StepOutput(step, scalars, tstats)

    @torch.no_grad()
    def evaluate(self) -> float:
        """Validation loss (nats/token) with FP8 disabled, telemetry off. Does not change any training state."""
        model = self.model
        tel_prev = model.ctx.telemetry
        model.ctx.telemetry = None
        total, n = torch.zeros((), device=self.device), 0
        with fp8mod.fp8_disabled(model):
            for x, y in val_batches(self.val_data, self.cfg.model.seq_len, self.cfg.data.device_batch_size,
                                    self.cfg.runtime.eval_tokens, self.device):
                total += model(x, y, reduction="none").float().sum()
                n += y.numel()
        model.ctx.telemetry = tel_prev
        return (total / n).item()

    # ------------------------------------------------------------------ run
    def _event(self, kind: str, **data) -> None:
        if not self.write:
            return
        with open(self.run_dir / "events.jsonl", "a") as f:
            f.write(json.dumps({"time": time.time(), "step": self.step, "event": kind, **data}, default=str) + "\n")

    def _status(self, state: str, **extra) -> None:
        if not self.write:
            return
        st = {"state": state, "step": self.step, "num_steps": self.cfg.schedule.num_steps,
              "stop_reason": self.monitor.stop_reason, "stop_step": self.monitor.stop_step,
              "total_time_s": round(self.total_time, 1), "tokens": self.tokens, **extra}
        atomic_write_json(self.run_dir / "status.json", st)

    def _checkpoint(self) -> None:
        self.writer.flush()  # stats first: after a crash, stats never run ahead of the latest checkpoint
        save_checkpoint(self.run_dir, self.step, self.state_dict())
        self._status("running")

    def _prepare_run_dir(self, resume: bool) -> None:
        rd = self.run_dir
        rd.mkdir(parents=True, exist_ok=True)
        setup_logging(logfile=rd / "train.log")
        if not resume:
            save_config(self.cfg, rd / "config.json")
        env = environment_info(self.device.type)
        env["data"] = {"dir": str(self.data_dir), "meta": self.train_data.meta}
        env["model"] = self.describe()
        atomic_write_json(rd / ("env.json" if not resume else f"env_resume_{self.step:06d}.json"), env)
        if env["git"]["dirty"]:
            atomic_write_text(rd / ("git.diff" if not resume else f"git_resume_{self.step:06d}.diff"), git_diff())

    def run(self, resume: bool | None = None) -> dict:
        """Train to completion or until the failure monitor stops the run. Resumes if checkpoints exist."""
        assert self.write, "run() needs a run directory"
        cfg = self.cfg
        if resume is None:
            resume = bool(list_checkpoints(self.run_dir)) and (self.run_dir / "status.json").exists()
        if resume:
            last = list_checkpoints(self.run_dir)[-1]
            self.load_checkpoint(last)
            truncate_from(self.run_dir, last)
        self._prepare_run_dir(resume)
        self.writer = StatsWriter(self.run_dir, self.tel)
        log.info(f"run {cfg.run_id or self.run_dir.name}" + (" (resuming)" if resume else "") + "\n"
                 + "\n".join("  " + line for line in self.plan().splitlines()))
        self._event("resume" if resume else "start", step=self.step)
        if not resume:
            save_checkpoint(self.run_dir, 0, self.state_dict())
        self._status("running")
        stop_at = None
        state = "crashed"
        last_step = cfg.schedule.num_steps
        if cfg.runtime.max_steps > 0:
            last_step = min(last_step, cfg.runtime.max_steps)
        try:
            while self.step < last_step:
                if stop_at is not None and self.step > stop_at:
                    break
                val_loss = float("nan")
                ev = cfg.runtime.eval_every
                if ev > 0 and self.step % ev == 0:
                    val_loss = self.evaluate()
                out = self.train_step()
                out.scalars["val_loss"] = val_loss
                nonfinite = out.scalars["nonfinite_grads"] > 0 or out.scalars["nonfinite_params"] > 0
                reason = self.monitor.update(out.step, out.scalars["loss"], nonfinite)
                out.scalars["smooth_loss"] = self.monitor.smoothed()
                self.writer.add(out.step, out.tensor_stats, out.scalars)
                if out.step % cfg.runtime.log_every == 0 or reason:
                    log.info(f"step {out.step:05d}/{cfg.schedule.num_steps} loss {out.scalars['loss']:.4f} "
                             f"gnorm {out.scalars['grad_norm']:.3g} lrm {out.scalars['lr_mult']:.2f} "
                             f"dt {out.scalars['dt'] * 1000:.0f}ms"
                             + (f" val {val_loss:.4f}" if math.isfinite(val_loss) else ""))
                if reason:
                    log.warning(f"stop condition '{reason}' at step {out.step}")
                    self._event("stop_condition", reason=reason, at_step=out.step)
                    if self.ring is not None and self.ring.size > 0:
                        paths = self.ring.dump(self.run_dir / "dense")
                        self._event("dense_dump", files=[p.name for p in paths])
                    if reason == "nonfinite":
                        break  # nothing to learn from training on NaN weights
                    stop_at = out.step + cfg.failure.post_failure_steps
                if self.step % cfg.checkpoint.every == 0:
                    self._checkpoint()
            self.writer.flush()
            if self.monitor.stop_reason is None:
                state = "completed" if self.step >= cfg.schedule.num_steps else "paused"
                if self.step % cfg.checkpoint.every != 0:
                    save_checkpoint(self.run_dir, self.step, self.state_dict())
                self._event(state)
            else:
                state = "stopped"
                self._event("stopped", reason=self.monitor.stop_reason, at_step=self.monitor.stop_step)
        except BaseException as e:  # noqa: BLE001  record crashes (OOM, bugs, preemption) distinctly from instability
            self._event("crash", error=repr(e), traceback=traceback.format_exc())
            try:
                self.writer.flush()
            except Exception:
                pass
            self._status("crashed", error=repr(e))
            raise
        cc = cfg.checkpoint
        # A paused run will continue later, and any of its checkpoints may yet fall inside the
        # pre-failure window, so retention waits until the run really ends.
        deleted = [] if state == "paused" else apply_retention(self.run_dir, cc.retention, cc.keep_every, cc.pre_failure_window,
                                  self.monitor.stop_step)
        if deleted:
            self._event("retention", deleted=deleted)
        self._status(state)
        log.info(f"run finished: {state}" + (f" ({self.monitor.stop_reason} at step {self.monitor.stop_step})"
                                              if self.monitor.stop_reason else ""))
        return {"state": state, "stop_reason": self.monitor.stop_reason, "stop_step": self.monitor.stop_step,
                "steps": self.step}


def new_run_dir(cfg: RunConfig) -> Path:
    rid = cfg.run_id or time.strftime("%Y%m%d-%H%M%S")
    return runs_root(cfg.runs_dir) / rid


def human_count(x: float) -> str:
    for div, suffix in ((1e9, "B"), (1e6, "M"), (1e3, "k")):
        if abs(x) >= div:
            return f"{x / div:.3g}{suffix}"
    return f"{x:g}"


def data_identity(meta: dict) -> dict:
    """What must match for two runs to see the same tokens (the folder's location may differ)."""
    return {k: meta.get(k) for k in ("vocab_size", "train_tokens", "tokenizer_digest", "source")}


def config_summary(cfg: RunConfig) -> str:
    return json.dumps(to_dict(cfg), indent=1)
