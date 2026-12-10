"""Zero-GPU-VRAM Pinned-CPU FP32 Exponential Moving Average (EMA) of model weights."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Dict, Iterator

import torch
import torch.nn as nn


class CPUWeightEMA:
    """Maintains FP32 EMA shadow weights in CPU RAM (`0 MB` GPU VRAM overhead on 10 GB RTX 3080)."""

    def __init__(self, model: nn.Module, decay: float = 0.995, update_every: int = 10) -> None:
        self.decay = decay
        self.update_every = max(1, update_every)
        self.num_updates = 0
        self.shadow: Dict[str, torch.Tensor] = {}

        pin = torch.cuda.is_available()
        for name, param in model.named_parameters():
            if param.requires_grad:
                cpu_t = param.detach().to(device="cpu", dtype=torch.float32).clone()
                if pin:
                    cpu_t = cpu_t.pin_memory()
                self.shadow[name] = cpu_t

    @torch.no_grad()
    def step(self, model: nn.Module, global_step: int) -> None:
        if global_step % self.update_every != 0:
            return
        self.num_updates += 1
        # Ramp EMA decay smoothly from 0 at early steps so initialization noise washes out fast
        effective_decay = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        one_minus = 1.0 - effective_decay

        for name, param in model.named_parameters():
            if name in self.shadow:
                src = param.detach().to(device="cpu", dtype=torch.float32)
                self.shadow[name].mul_(effective_decay).add_(src, alpha=one_minus)

    @contextmanager
    def average_parameters(self, model: nn.Module) -> Iterator[None]:
        """Temporarily swap CPU EMA weights into `model` for validation or export."""
        backups: Dict[str, torch.Tensor] = {}
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name in self.shadow:
                    backups[name] = param.detach().to(device="cpu").clone()
                    param.copy_(self.shadow[name].to(device=param.device, dtype=param.dtype))
        try:
            yield
        finally:
            with torch.no_grad():
                for name, param in model.named_parameters():
                    if name in backups:
                        param.copy_(backups[name].to(device=param.device, dtype=param.dtype))

    def state_dict(self) -> dict:
        return {
            "decay": self.decay,
            "update_every": self.update_every,
            "num_updates": self.num_updates,
            "shadow": {k: v.clone() for k, v in self.shadow.items()},
        }

    def load_state_dict(self, state: dict) -> None:
        self.decay = float(state.get("decay", self.decay))
        self.update_every = int(state.get("update_every", self.update_every))
        self.num_updates = int(state.get("num_updates", 0))
        pin = torch.cuda.is_available()
        for k, v in state.get("shadow", {}).items():
            if k in self.shadow:
                t = v.to(device="cpu", dtype=torch.float32).clone()
                self.shadow[k] = t.pin_memory() if pin else t
