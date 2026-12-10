"""Warmup-Stable-Decay (WSD `1 - sqrt`) and Cosine LR schedules with dynamic wall-clock adjustment."""

from __future__ import annotations

import math


class WSDScheduler:
    """Warmup -> Stable Plateau -> `1 - sqrt` Cooldown (or Cosine) LR Multiplier (`0.0..1.0`).

    Supports dynamic `total_steps` adjustment mid-run so overnight `--target-hours` runs
    always trigger their final 18% Stage-2 enrichment cooldown cleanly before morning.
    """

    def __init__(
        self,
        total_steps: int,
        schedule_type: str = "wsd",
        warmup_fraction: float = 0.02,
        cooldown_fraction: float = 0.18,
        min_lr_ratio: float = 0.05,
    ) -> None:
        self.total_steps = max(1, total_steps)
        self.schedule_type = schedule_type
        self.warmup_fraction = warmup_fraction
        self.cooldown_fraction = cooldown_fraction
        self.min_lr_ratio = min_lr_ratio

    @property
    def warmup_steps(self) -> int:
        return max(1, int(round(self.total_steps * self.warmup_fraction)))

    @property
    def cooldown_start_step(self) -> int:
        cd_steps = max(1, int(round(self.total_steps * self.cooldown_fraction)))
        return max(self.warmup_steps + 1, self.total_steps - cd_steps)

    def update_total_steps(self, new_total_steps: int, current_step: int) -> int:
        """Adjust total step horizon safely without jumping backwards into warmup."""
        min_allowed = current_step + max(10, int(round(new_total_steps * self.cooldown_fraction)))
        self.total_steps = max(min_allowed, new_total_steps)
        return self.total_steps

    def in_cooldown(self, step: int) -> bool:
        return step >= self.cooldown_start_step

    def get_multiplier(self, step: int) -> float:
        if step < self.warmup_steps:
            return float(step + 1) / float(self.warmup_steps)

        if step >= self.total_steps:
            return self.min_lr_ratio

        if self.schedule_type == "cosine":
            progress = (step - self.warmup_steps) / max(1, self.total_steps - self.warmup_steps)
            cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
            return self.min_lr_ratio + (1.0 - self.min_lr_ratio) * cosine

        # WSD: Constant 1.0 during Stable plateau, then `1 - sqrt(progress)` during Cooldown
        cd_start = self.cooldown_start_step
        if step < cd_start:
            return 1.0

        cd_progress = (step - cd_start) / max(1, self.total_steps - cd_start)
        cd_progress = min(1.0, max(0.0, cd_progress))
        decay = 1.0 - math.sqrt(cd_progress)
        return self.min_lr_ratio + (1.0 - self.min_lr_ratio) * decay
