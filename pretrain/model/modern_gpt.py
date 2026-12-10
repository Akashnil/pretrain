"""ModernGPT: Qwen3/Astra-shaped dense decoder with Neon Value Residuals, Output Gates & Chunked CE.

Designed for:
- High-MFU training on desktop Ampere GPUs (RTX 3080 10 GB) and datacenter Hopper/Blackwell nodes.
- Strict causal & document-boundary masking with per-document RoPE position resets.
- Memory-checkpointed Chunked Linear Cross-Entropy (<100 MB logit overhead vs. >3 GB naive).
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from pretrain.model.config import ModelConfig

_HAS_FUSED_RMS_NORM = hasattr(F, "rms_norm")


class RMSNorm(nn.Module):
    """Fused C++ ATen RMSNorm (`F.rms_norm` on PyTorch 2.4+) with FP32 fallback."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = (dim,)
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if _HAS_FUSED_RMS_NORM:
            return F.rms_norm(x, self.dim, self.weight.to(x.dtype), self.eps)
        normed = x.float() * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return normed.to(x.dtype) * self.weight.to(x.dtype)


class RotaryEmbedding(nn.Module):
    """Rotary Position Embedding supporting arbitrary per-token reset position IDs `[B, T]`."""

    def __init__(self, head_dim: int, base: float = 100_000.0) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"RoPE requires even head_dim, got {head_dim}.")
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, pos_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # pos_ids: [B, T] -> freqs: [B, T, head_dim // 2]
        freqs = pos_ids.unsqueeze(-1).float() * self.inv_freq.unsqueeze(0).unsqueeze(0)
        cos = freqs.cos().unsqueeze(1)  # [B, 1, T, head_dim // 2]
        sin = freqs.sin().unsqueeze(1)  # [B, 1, T, head_dim // 2]
        return cos, sin


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary embedding (using FP32-computed cos/sin cast to `x.dtype`) to `[B, H, T, D]`."""
    c = cos.to(x.dtype)
    s = sin.to(x.dtype)
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1)


def build_doc_positions_and_mask(
    input_ids: torch.Tensor,
    bos_token_id: int,
    use_doc_masking: bool,
    doc_mask_mode: str = "auto",
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Compute strictly causal per-document position IDs `[B, T]` and optional `[B, 1, T, T]` mask.

    - `doc_mask_mode="auto"`: resets RoPE `pos_ids` at `<|bos|>` boundaries while returning `attn_mask=None`
      so native C++ FlashAttention-2 (`is_causal=True, enable_gqa=True`) executes at maximum speed and O(T) VRAM!
    - `doc_mask_mode="dense"`: also builds explicit 4D block-causal boolean mask `[B, 1, T, T]`.
    """
    bsz, seq_len = input_ids.shape
    idx = torch.arange(seq_len, device=input_ids.device, dtype=torch.long).unsqueeze(0).expand(bsz, seq_len)
    if not use_doc_masking or doc_mask_mode == "none" or seq_len <= 1:
        return idx, None

    is_bos = input_ids == bos_token_id
    if not bool(is_bos[:, 1:].any()):
        return idx, None

    bos_positions = torch.where(is_bos, idx, torch.zeros_like(idx))
    last_bos_idx, _ = torch.cummax(bos_positions, dim=1)
    pos_ids = idx - last_bos_idx

    if doc_mask_mode != "dense":
        return pos_ids, None

    doc_ids = torch.cumsum(is_bos.to(torch.int32), dim=1)
    causal = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=input_ids.device))
    same_doc = doc_ids.unsqueeze(2) == doc_ids.unsqueeze(1)
    attn_mask = (same_doc & causal.unsqueeze(0)).unsqueeze(1)  # [B, 1, T, T]
    return pos_ids, attn_mask


class CausalSelfAttention(nn.Module):
    """Grouped-Query Attention with separate Q/K/V/O projections, QK-RMSNorm, Value Residual & Output Gate."""

    def __init__(self, cfg: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        self.cfg = cfg
        self.layer_idx = layer_idx
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.n_rep = cfg.n_heads // cfg.n_kv_heads
        self.head_dim = cfg.head_dim

        # Separate 2D projections so NorMuon orthogonalizes each subspace independently
        self.wq = nn.Linear(cfg.d_model, cfg.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(cfg.n_heads * self.head_dim, cfg.d_model, bias=False)

        self.q_norm = RMSNorm(self.head_dim, cfg.rms_norm_eps) if cfg.use_qk_norm else None
        self.k_norm = RMSNorm(self.head_dim, cfg.rms_norm_eps) if cfg.use_qk_norm else None

        # Layer-0 Value Residual gate (Neon / modded-nanogpt) for layers > 0
        if cfg.use_value_residual and layer_idx > 0:
            # Initialized to -1.5 -> sigmoid(-1.5) ~= 0.18 Layer-0 value skip at step 0
            self.value_res_logit = nn.Parameter(torch.full((cfg.n_kv_heads,), -1.5))
        else:
            self.register_parameter("value_res_logit", None)

        # Head-wise Sigmoid Attention Output Gate (Neon / Opus): zero-init -> 2*sigmoid(0) = 1.0 identity
        if cfg.use_attn_output_gate:
            self.attn_gate = nn.Linear(cfg.d_model, cfg.n_heads, bias=False)
        else:
            self.attn_gate = None

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: Optional[torch.Tensor],
        v0: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = x.shape

        q = self.wq(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        if self.layer_idx == 0:
            v0_out = v
        else:
            v0_out = v0 if v0 is not None else v
            if self.value_res_logit is not None and v0 is not None:
                alpha = torch.sigmoid(self.value_res_logit).view(1, self.n_kv_heads, 1, 1).to(v.dtype)
                v = (1.0 - alpha) * v + alpha * v0

        if self.q_norm is not None and self.k_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        # Always expand KV via repeat_interleave so both forward AND backward hit C++ FlashAttention-2
        # (in PyTorch 2.6 Windows CUDA, `enable_gqa=True` backward silently falls back to 32x slower MATH!)
        k_attn = k.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else k
        v_attn = v.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else v
        if attn_mask is None:
            y = F.scaled_dot_product_attention(q, k_attn, v_attn, attn_mask=None, is_causal=True)
        else:
            y = F.scaled_dot_product_attention(q, k_attn, v_attn, attn_mask=attn_mask, is_causal=False)

        # [B, H, T, D] -> [B, T, H, D]
        y = y.transpose(1, 2).contiguous()
        if self.attn_gate is not None:
            gate = (2.0 * torch.sigmoid(self.attn_gate(x))).unsqueeze(-1)  # [B, T, H, 1]
            y = y * gate

        out = self.wo(y.view(bsz, seq_len, self.n_heads * self.head_dim))
        return out, v0_out


class SwiGLUMLP(nn.Module):
    """SwiGLU Feed-Forward Network with separate Gate/Up/Down projections for NorMuon."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.w_gate = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_up = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_down = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, cfg.rms_norm_eps)
        self.attn = CausalSelfAttention(cfg, layer_idx=layer_idx)
        self.mlp_norm = RMSNorm(cfg.d_model, cfg.rms_norm_eps)
        self.mlp = SwiGLUMLP(cfg)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: Optional[torch.Tensor],
        v0: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        attn_out, v0_out = self.attn(self.attn_norm(x), cos, sin, attn_mask, v0)
        x = x + attn_out
        x = x + self.mlp(self.mlp_norm(x))
        return x, v0_out


def _ce_chunk_loss(
    h_chunk: torch.Tensor,
    lm_weight: torch.Tensor,
    y_chunk: torch.Tensor,
    real_vocab_size: int,
) -> torch.Tensor:
    logits = F.linear(h_chunk, lm_weight)
    if logits.shape[-1] > real_vocab_size:
        logits = logits[:, :real_vocab_size]
    return F.cross_entropy(logits.float(), y_chunk, ignore_index=-100, reduction="sum")


def chunked_linear_cross_entropy(
    hidden: torch.Tensor,
    lm_weight: torch.Tensor,
    targets: torch.Tensor,
    real_vocab_size: int,
    chunk_tokens: int = 1024,
) -> torch.Tensor:
    """Compute exact cross-entropy loss in 1024-token checkpointed chunks (<100 MB logit VRAM)."""
    flat_h = hidden.reshape(-1, hidden.shape[-1])
    flat_y = targets.reshape(-1)
    valid_count = (flat_y != -100).sum().clamp(min=1)

    total_nll = torch.zeros((), device=hidden.device, dtype=torch.float32)
    n_total = flat_h.shape[0]
    use_ckpt = torch.is_grad_enabled() and (flat_h.requires_grad or lm_weight.requires_grad)

    for start in range(0, n_total, chunk_tokens):
        end = min(n_total, start + chunk_tokens)
        h_c = flat_h[start:end]
        y_c = flat_y[start:end]
        if use_ckpt:
            chunk_nll = checkpoint(
                _ce_chunk_loss,
                h_c,
                lm_weight,
                y_c,
                real_vocab_size,
                use_reentrant=False,
            )
        else:
            chunk_nll = _ce_chunk_loss(h_c, lm_weight, y_c, real_vocab_size)
        total_nll = total_nll + chunk_nll

    return total_nll / valid_count.float()


class ModernGPT(nn.Module):
    """Scalable ModernGPT causal language model."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.padded_vocab_size, cfg.d_model)
        self.rope = RotaryEmbedding(cfg.head_dim, base=cfg.rope_theta)
        self.layers = nn.ModuleList([TransformerBlock(cfg, i) for i in range(cfg.n_layers)])
        self.final_norm = RMSNorm(cfg.d_model, cfg.rms_norm_eps)

        if cfg.tie_word_embeddings:
            self.lm_head = None
        else:
            self.lm_head = nn.Linear(cfg.d_model, cfg.padded_vocab_size, bias=False)

        self.apply(self._init_weights)
        self._apply_special_inits()

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, mean=0.0, std=0.02, a=-0.06, b=0.06)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.trunc_normal_(module.weight, mean=0.0, std=0.02, a=-0.06, b=0.06)

    def _apply_special_inits(self) -> None:
        residual_std = 0.02 / math.sqrt(2.0 * self.cfg.n_layers)
        for block in self.layers:
            nn.init.trunc_normal_(
                block.attn.wo.weight, mean=0.0, std=residual_std, a=-3 * residual_std, b=3 * residual_std
            )
            nn.init.trunc_normal_(
                block.mlp.w_down.weight, mean=0.0, std=residual_std, a=-3 * residual_std, b=3 * residual_std
            )
            if block.attn.attn_gate is not None:
                # Zero-init so 2 * sigmoid(0) == 1.0 exact identity at step 0
                nn.init.zeros_(block.attn.attn_gate.weight)

    @property
    def output_weight(self) -> torch.Tensor:
        return self.wte.weight if self.lm_head is None else self.lm_head.weight

    def forward_hidden(self, input_ids: torch.Tensor) -> torch.Tensor:
        pos_ids, attn_mask = build_doc_positions_and_mask(
            input_ids=input_ids,
            bos_token_id=self.cfg.bos_token_id,
            use_doc_masking=self.cfg.use_doc_masking,
            doc_mask_mode=self.cfg.doc_mask_mode,
        )
        cos, sin = self.rope(pos_ids)
        x = self.wte(input_ids)

        v0: Optional[torch.Tensor] = None
        use_ckpt = self.cfg.gradient_checkpointing and self.training
        for idx, layer in enumerate(self.layers):
            if use_ckpt and idx > 0:
                x, v0 = checkpoint(layer, x, cos, sin, attn_mask, v0, use_reentrant=False)
            else:
                x, v0 = layer(x, cos, sin, attn_mask, v0)

        return self.final_norm(x)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        return_logits: bool = False,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Forward pass.

        When `targets` is provided and `return_logits=False` (training default), full `[B, T, V]`
        logits are NEVER materialized in VRAM—saving >3 GB on RTX 3080 via chunked cross-entropy.
        """
        hidden = self.forward_hidden(input_ids)
        loss: Optional[torch.Tensor] = None

        if targets is not None and not return_logits:
            loss = chunked_linear_cross_entropy(
                hidden=hidden,
                lm_weight=self.output_weight,
                targets=targets,
                real_vocab_size=self.cfg.vocab_size,
                chunk_tokens=self.cfg.ce_chunk_tokens,
            )
            return None, loss

        logits = F.linear(hidden, self.output_weight)
        if logits.shape[-1] > self.cfg.vocab_size:
            logits = logits[..., : self.cfg.vocab_size]

        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]).float(),
                targets.reshape(-1),
                ignore_index=-100,
            )
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 64,
        temperature: float = 0.8,
        top_k: int = 50,
    ) -> torch.Tensor:
        was_training = self.training
        self.eval()
        out = input_ids
        for _ in range(max_new_tokens):
            ctx = out[:, -self.cfg.max_seq_len :]
            hidden = self.forward_hidden(ctx)
            last_logits = F.linear(hidden[:, -1, :], self.output_weight)[:, : self.cfg.vocab_size].float()
            if temperature <= 0.0:
                next_tok = torch.argmax(last_logits, dim=-1, keepdim=True)
            else:
                scaled = last_logits / temperature
                if top_k > 0:
                    vals, _ = torch.topk(scaled, min(top_k, scaled.size(-1)))
                    scaled = scaled.masked_fill(scaled < vals[:, [-1]], float("-inf"))
                probs = F.softmax(scaled, dim=-1)
                next_tok = torch.multinomial(probs, num_samples=1)
            out = torch.cat([out, next_tok], dim=1)
        if was_training:
            self.train()
        return out

    def parameter_breakdown(self) -> Dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        emb = self.wte.weight.numel() + (0 if self.lm_head is None else self.lm_head.weight.numel())
        non_emb = total - emb
        return {
            "total_params": total,
            "embedding_params": emb,
            "non_embedding_params": non_emb,
        }

    def estimate_flops_per_token(self, seq_len: int) -> int:
        """Standard Transformer training FLOPs/token (`6 * N_non_emb + 12 * L * d_model * seq_len`)."""
        counts = self.parameter_breakdown()
        # Note: output projection adds 2 * d_model * vocab_size forward + 4x backward = 6 * wte_active
        matmul_params = counts["non_embedding_params"] + self.cfg.vocab_size * self.cfg.d_model
        attn_ctx_flops = 12 * self.cfg.n_layers * self.cfg.d_model * seq_len
        return 6 * matmul_params + attn_ctx_flops
