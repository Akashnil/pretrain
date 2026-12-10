"""Deterministic, step-resumable memory-mapped DataLoader with dynamic context & stage switching."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import torch

from pretrain.data.shards import ShardHeader, memmap_shard


class ShardedTokenLoader:
    """Zero-copy memory-mapped token stream supporting DDP rank slicing and exact state resumption."""

    def __init__(
        self,
        shard_paths: Sequence[str | Path],
        micro_batch_size: int,
        seq_len: int,
        rank: int = 0,
        world_size: int = 1,
        device: str | torch.device = "cpu",
    ) -> None:
        self.shard_paths: List[Path] = sorted(Path(p) for p in shard_paths)
        if not self.shard_paths:
            raise FileNotFoundError("No `.bin` data shards provided to ShardedTokenLoader.")

        self.micro_batch_size = micro_batch_size
        self.seq_len = seq_len
        self.rank = rank
        self.world_size = world_size
        self.device = torch.device(device)

        self.headers: List[ShardHeader] = []
        self.memmaps: List[np.memmap] = []
        self.total_tokens = 0
        for p in self.shard_paths:
            hdr, mm = memmap_shard(p)
            self.headers.append(hdr)
            self.memmaps.append(mm)
            self.total_tokens += hdr.num_tokens

        self.vocab_size = self.headers[0].vocab_size
        self.bos_token_id = self.headers[0].bos_token_id

        self.current_shard = 0
        self.current_offset = self._initial_rank_offset()
        self.epoch = 0

    def _initial_rank_offset(self) -> int:
        return self.rank * self.micro_batch_size * self.seq_len

    def reconfigure_window(self, micro_batch_size: int, seq_len: int) -> None:
        """Dynamically change micro-batch / context window (e.g. 1024 -> 2048 Stage-2 cooldown)."""
        self.micro_batch_size = micro_batch_size
        self.seq_len = seq_len
        stride = self.world_size * self.micro_batch_size * self.seq_len
        # Align cursor safely within current shard
        if self.current_offset + self.micro_batch_size * self.seq_len + 1 > len(
            self.memmaps[self.current_shard]
        ):
            self._advance_shard()
        else:
            base = (self.current_offset // stride) * stride
            candidate = base + self.rank * self.micro_batch_size * self.seq_len
            if candidate + self.micro_batch_size * self.seq_len + 1 <= len(
                self.memmaps[self.current_shard]
            ):
                self.current_offset = candidate
            else:
                self._advance_shard()

    def _advance_shard(self) -> None:
        self.current_shard = (self.current_shard + 1) % len(self.memmaps)
        if self.current_shard == 0:
            self.epoch += 1
        self.current_offset = self._initial_rank_offset()

    def next_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(x, y)` of shape `[micro_batch_size, seq_len]` (`torch.long`)."""
        b = self.micro_batch_size
        t = self.seq_len
        span = b * t
        stride = span * self.world_size

        # Ensure current shard has enough contiguous tokens for this rank's slice + 1 target token
        attempts = 0
        while self.current_offset + span + 1 > len(self.memmaps[self.current_shard]):
            self._advance_shard()
            attempts += 1
            if attempts > len(self.memmaps) + 1:
                raise ValueError(
                    f"All shards are smaller than required batch span ({span + 1} tokens). "
                    f"Largest shard has {max(len(m) for m in self.memmaps)} tokens."
                )

        mm = self.memmaps[self.current_shard]
        buf_np = np.asarray(mm[self.current_offset : self.current_offset + span + 1], dtype=np.int64)
        buf = torch.from_numpy(buf_np)

        x = buf[:-1].view(b, t)
        y = buf[1:].view(b, t)

        self.current_offset += stride
        if self.current_offset + span + 1 > len(mm):
            self._advance_shard()

        if self.device.type == "cuda":
            x = x.pin_memory().to(self.device, non_blocking=True)
            y = y.pin_memory().to(self.device, non_blocking=True)
        else:
            x = x.to(self.device)
            y = y.to(self.device)
        return x, y

    def state_dict(self) -> Dict[str, int]:
        return {
            "current_shard": self.current_shard,
            "current_offset": self.current_offset,
            "epoch": self.epoch,
            "micro_batch_size": self.micro_batch_size,
            "seq_len": self.seq_len,
        }

    def load_state_dict(self, state: Dict[str, int]) -> None:
        self.current_shard = int(state["current_shard"]) % len(self.memmaps)
        self.current_offset = int(state["current_offset"])
        self.epoch = int(state.get("epoch", 0))
