"""Hybrid NorMuon / Muon + Fused AdamW Optimizer.

Implements the empirical PreTrainBench winners:
- Separate 2D hidden projection matrices (`wq`, `wk`, `wv`, `wo`, `w_gate`, `w_up`, `w_down`)
  orthogonalized via 5-step BF16 Newton-Schulz iteration (`Muon`).
- Optional row-wise second-moment variance normalization (`NorMuon`, Gemini 4 Neon Seed 1)
  preserving exact Frobenius norm before applying Astra's `0.2 * sqrt(max(rows, cols))` RMS scaling
  so Muon and AdamW share a unified learning rate scale (`~1.5e-3`).
- Fused AdamW on embeddings, output head (if untied), attention output gates, norms, and scalars.
"""

from __future__ import annotations

import inspect
import math
from typing import Dict, Iterable, List, Tuple

import torch
import torch.nn as nn
from torch.optim import Optimizer

from pretrain.model.config import OptimConfig


def zeropower_via_newtonschulz5(g: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """5-step quintic Newton-Schulz orthogonalization in bfloat16 (`(3.4445, -4.7750, 2.0315)`)."""
    if g.ndim != 2:
        raise ValueError(f"Newton-Schulz expects a 2D matrix, got shape {tuple(g.shape)}.")
    a, b, c = (3.4445, -4.7750, 2.0315)
    compute_dtype = torch.bfloat16 if g.is_cuda else torch.float32
    x = g.to(dtype=compute_dtype)
    x = x / (x.norm() + 1e-7)
    transposed = g.size(0) > g.size(1)
    if transposed:
        x = x.T
    for _ in range(steps):
        gram = x @ x.T
        poly = b * gram + c * (gram @ gram)
        x = a * x + poly @ x
    if transposed:
        x = x.T
    return x


class NorMuonOptimizer(Optimizer):
    """Single-buffer Nesterov Muon with optional row-wise variance normalization (NorMuon)."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        lr: float = 1.5e-3,
        momentum: float = 0.95,
        beta2: float = 0.95,
        weight_decay: float = 0.1,
        ns_steps: int = 5,
        use_normuon: bool = True,
    ) -> None:
        defaults = dict(
            lr=lr,
            momentum=momentum,
            beta2=beta2,
            weight_decay=weight_decay,
            ns_steps=ns_steps,
            use_normuon=use_normuon,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):  # noqa: ANN001, ANN201
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr: float = group["lr"]
            mu: float = group["momentum"]
            beta2: float = group["beta2"]
            wd: float = group["weight_decay"]
            ns_steps: int = group["ns_steps"]
            use_normuon: bool = group["use_normuon"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["momentum_buffer"] = torch.zeros_like(p, dtype=torch.float32)
                    if use_normuon:
                        state["row_var"] = torch.zeros((p.size(0), 1), device=p.device, dtype=torch.float32)

                state["step"] += 1
                step_num = state["step"]
                buf: torch.Tensor = state["momentum_buffer"]
                buf.mul_(mu).add_(grad.float())
                # Nesterov lookahead
                g_nesterov = grad.float().add(buf, alpha=mu)

                u = zeropower_via_newtonschulz5(g_nesterov, steps=ns_steps).float()

                if use_normuon:
                    orig_norm = u.norm()
                    row_sq = u.pow(2).mean(dim=1, keepdim=True)
                    row_var: torch.Tensor = state["row_var"]
                    row_var.mul_(beta2).add_(row_sq, alpha=1.0 - beta2)
                    bias_corr = 1.0 - (beta2**step_num)
                    row_rms = (row_var / bias_corr).sqrt().add_(1e-8)
                    u = u / row_rms
                    # Restore exact Frobenius norm so shape-aware 0.2*sqrt(max(r,c)) yields ~0.2 element RMS
                    u = u * (orig_norm / (u.norm() + 1e-8))

                rows, cols = p.shape
                rms_scale = 0.2 * math.sqrt(max(rows, cols))

                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(u.to(p.dtype), alpha=-lr * rms_scale)

        return loss


class HybridOptimizer:
    """Unified wrapper coordinating NorMuon (2D internal matrices) + Fused AdamW (embeddings/norms/gates)."""

    def __init__(self, optimizers: List[Optimizer]) -> None:
        self.optimizers = optimizers

    def zero_grad(self, set_to_none: bool = True) -> None:
        for opt in self.optimizers:
            opt.zero_grad(set_to_none=set_to_none)

    def step(self) -> None:
        for opt in self.optimizers:
            opt.step()

    def set_lr_multiplier(self, mult: float) -> None:
        for opt in self.optimizers:
            for group in opt.param_groups:
                base_lr = group.get("initial_lr", group["lr"])
                group["lr"] = base_lr * mult

    def current_lr(self) -> float:
        return float(self.optimizers[0].param_groups[0]["lr"])

    def state_dict(self) -> List[dict]:
        return [opt.state_dict() for opt in self.optimizers]

    def load_state_dict(self, states: List[dict]) -> None:
        if len(states) != len(self.optimizers):
            raise ValueError(
                f"Optimizer count mismatch on resume: expected {len(self.optimizers)}, got {len(states)}."
            )
        for opt, st in zip(self.optimizers, states):
            opt.load_state_dict(st)


def build_optimizers(model: nn.Module, cfg: OptimConfig) -> Tuple[HybridOptimizer, Dict[str, int]]:
    """Partition parameters cleanly across NorMuon/Muon and Fused AdamW."""
    muon_params: List[nn.Parameter] = []
    adamw_decay_params: List[nn.Parameter] = []
    adamw_nodecay_params: List[nn.Parameter] = []

    use_muon = cfg.optimizer_type in ("normuon_adamw", "muon_adamw")

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_emb_or_head = "wte" in name or "lm_head" in name
        is_attn_gate = "attn_gate" in name
        if param.ndim == 2 and not is_emb_or_head and not is_attn_gate and use_muon:
            muon_params.append(param)
        elif param.ndim >= 2 and not is_attn_gate:
            adamw_decay_params.append(param)
        else:
            # 1D RMSNorm gains, value_res_logit scalars, and zero-initialized small head gates
            adamw_nodecay_params.append(param)

    optimizers: List[Optimizer] = []
    if muon_params:
        muon_opt = NorMuonOptimizer(
            muon_params,
            lr=cfg.lr,
            momentum=cfg.muon_momentum,
            beta2=cfg.beta2,
            weight_decay=cfg.weight_decay,
            ns_steps=cfg.muon_ns_steps,
            use_normuon=(cfg.optimizer_type == "normuon_adamw"),
        )
        for g in muon_opt.param_groups:
            g["initial_lr"] = cfg.lr
        optimizers.append(muon_opt)

    adam_groups = []
    if adamw_decay_params:
        adam_groups.append({"params": adamw_decay_params, "weight_decay": cfg.weight_decay, "lr": cfg.lr})
    if adamw_nodecay_params:
        adam_groups.append({"params": adamw_nodecay_params, "weight_decay": 0.0, "lr": cfg.lr})

    if adam_groups:
        use_fused = (
            "fused" in inspect.signature(torch.optim.AdamW).parameters
            and any(p.is_cuda for g in adam_groups for p in g["params"])
        )
        extra = {"fused": True} if use_fused else {}
        adam_opt = torch.optim.AdamW(
            adam_groups,
            lr=cfg.lr,
            betas=(cfg.beta1, cfg.beta2),
            eps=1e-8,
            **extra,
        )
        for g in adam_opt.param_groups:
            g["initial_lr"] = g["lr"]
        optimizers.append(adam_opt)

    summary = {
        "muon_tensors": len(muon_params),
        "muon_numel": sum(p.numel() for p in muon_params),
        "adamw_decay_numel": sum(p.numel() for p in adamw_decay_params),
        "adamw_nodecay_numel": sum(p.numel() for p in adamw_nodecay_params),
    }
    return HybridOptimizer(optimizers), summary
