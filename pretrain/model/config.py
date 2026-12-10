"""Model & training configuration definitions for ModernGPT."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

import yaml


@dataclass
class ModelConfig:
    vocab_size: int = 49_152
    padded_vocab_size: int = 49_152
    n_layers: int = 16
    d_model: int = 768
    n_heads: int = 12
    n_kv_heads: int = 4
    d_ff: int = 2048
    max_seq_len: int = 4096
    rope_theta: float = 100_000.0
    rms_norm_eps: float = 1e-6
    bos_token_id: int = 0
    tie_word_embeddings: bool = True
    use_qk_norm: bool = True
    use_value_residual: bool = True
    use_attn_output_gate: bool = True
    use_doc_masking: bool = True
    doc_mask_mode: str = "auto"  # "auto" (FA2 + RoPE doc reset on Windows; varlen FA on Linux), "dense", or "none"
    ce_chunk_tokens: int = 1024
    gradient_checkpointing: bool = False

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads}).")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(
                f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})."
            )
        if self.padded_vocab_size < self.vocab_size:
            self.padded_vocab_size = ((self.vocab_size + 127) // 128) * 128

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class OptimConfig:
    optimizer_type: str = "normuon_adamw"  # "normuon_adamw", "muon_adamw", or "adamw"
    lr: float = 1.5e-3
    min_lr_ratio: float = 0.05
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    muon_momentum: float = 0.95
    muon_ns_steps: int = 5
    grad_clip: float = 1.0
    lr_schedule: str = "wsd"  # "wsd" or "cosine"
    warmup_fraction: float = 0.02
    cooldown_fraction: float = 0.18
    ema_enabled: bool = True
    ema_decay: float = 0.995
    ema_update_every: int = 10


@dataclass
class TrainConfig:
    run_name: str = "stage1_139m_overnight"
    output_dir: str = "runs/stage1_139m_overnight"
    data_dir: str = "data"
    total_tokens: int = 2_200_000_000
    target_wall_hours: Optional[float] = None
    global_batch_tokens: int = 262_144
    stage1_seq_len: int = 1024
    stage1_micro_batch_size: int = 4
    stage2_seq_len: int = 2048
    stage2_micro_batch_size: int = 2
    precision: str = "bf16"
    compile_model: bool = False  # Auto-enabled on Linux/WSL2 if desired; safe False default on Windows
    seed: int = 1337
    log_every_steps: int = 10
    val_every_steps: int = 200
    ckpt_every_steps: int = 500
    export_hf_on_finish: bool = True
    model: ModelConfig = field(default_factory=ModelConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "TrainConfig":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        model_dict = raw.pop("model", {})
        optim_dict = raw.pop("optim", {})
        model_cfg = ModelConfig(**model_dict)
        optim_cfg = OptimConfig(**optim_dict)
        return cls(model=model_cfg, optim=optim_cfg, **raw)

    def save_yaml(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        data = asdict(self)
        out.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
