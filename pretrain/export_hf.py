"""Export ModernGPT checkpoints to a self-contained Hugging Face `AutoModelForCausalLM` directory.

Satisfies PreTrainBench's offline submission contract:
- `AutoTokenizer.from_pretrained(export_dir, local_files_only=True)`
- `AutoModelForCausalLM.from_pretrained(export_dir, trust_remote_code=True, local_files_only=True)`
- Automated verification of lossless UTF-8 round-trip, strict forward causality, and repeatability.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

from safetensors.torch import save_file
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from pretrain.model.modern_gpt import ModernGPT
from pretrain.tokenizer.bpe_tokenizer import PreTrainTokenizer

_STANDALONE_CONFIG_PY = '''"""Standalone Hugging Face PretrainedConfig for ModernGPT."""

from transformers import PretrainedConfig


class ModernGPTHFConfig(PretrainedConfig):
    model_type = "moderngpt"

    def __init__(
        self,
        vocab_size: int = 49152,
        padded_vocab_size: int = 49152,
        n_layers: int = 16,
        d_model: int = 768,
        n_heads: int = 12,
        n_kv_heads: int = 4,
        d_ff: int = 2048,
        max_seq_len: int = 4096,
        rope_theta: float = 100000.0,
        rms_norm_eps: float = 1e-6,
        bos_token_id: int = 0,
        eos_token_id: int = 0,
        tie_word_embeddings: bool = True,
        use_qk_norm: bool = True,
        use_value_residual: bool = True,
        use_attn_output_gate: bool = True,
        use_doc_masking: bool = True,
        doc_mask_mode: str = "auto",
        **kwargs,
    ):
        super().__init__(
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )
        self.vocab_size = vocab_size
        self.padded_vocab_size = max(vocab_size, padded_vocab_size)
        self.n_layers = n_layers
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.d_ff = d_ff
        self.max_seq_len = max_seq_len
        self.rope_theta = rope_theta
        self.rms_norm_eps = rms_norm_eps
        self.use_qk_norm = use_qk_norm
        self.use_value_residual = use_value_residual
        self.use_attn_output_gate = use_attn_output_gate
        self.use_doc_masking = use_doc_masking
        self.doc_mask_mode = doc_mask_mode

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads
'''

_STANDALONE_MODELING_PY = '''"""Standalone Hugging Face AutoModelForCausalLM implementation for ModernGPT."""

from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast

from .configuration_moderngpt import ModernGPTHFConfig

_HAS_FUSED_RMS_NORM = hasattr(F, "rms_norm")


class RMSNorm(nn.Module):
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
    def __init__(self, head_dim: int, base: float = 100000.0) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.base = float(base)
        self._cached_inv_freq: Optional[torch.Tensor] = None

    def forward(self, pos_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # Never use a non-persistent register_buffer here: transformers 5.x initializes on `meta`
        # and materializes missing non-persistent buffers via uninitialized `torch.empty_like`!
        if self._cached_inv_freq is None or self._cached_inv_freq.device != pos_ids.device:
            self._cached_inv_freq = 1.0 / (
                self.base
                ** (torch.arange(0, self.head_dim, 2, device=pos_ids.device, dtype=torch.float32) / self.head_dim)
            )
        freqs = pos_ids.unsqueeze(-1).float() * self._cached_inv_freq.unsqueeze(0).unsqueeze(0)
        return freqs.cos().unsqueeze(1), freqs.sin().unsqueeze(1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    c = cos.to(x.dtype)
    s = sin.to(x.dtype)
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1)


def build_doc_positions_and_mask(
    input_ids: torch.Tensor, bos_token_id: int, use_doc_masking: bool, doc_mask_mode: str = "auto"
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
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
    attn_mask = ((doc_ids.unsqueeze(2) == doc_ids.unsqueeze(1)) & causal.unsqueeze(0)).unsqueeze(1)
    return pos_ids, attn_mask


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: ModernGPTHFConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.n_rep = cfg.n_heads // cfg.n_kv_heads
        self.head_dim = cfg.head_dim

        self.wq = nn.Linear(cfg.d_model, cfg.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(cfg.n_heads * self.head_dim, cfg.d_model, bias=False)

        self.q_norm = RMSNorm(self.head_dim, cfg.rms_norm_eps) if cfg.use_qk_norm else None
        self.k_norm = RMSNorm(self.head_dim, cfg.rms_norm_eps) if cfg.use_qk_norm else None

        if cfg.use_value_residual and layer_idx > 0:
            self.value_res_logit = nn.Parameter(torch.full((cfg.n_kv_heads,), -1.5))
        else:
            self.register_parameter("value_res_logit", None)

        self.attn_gate = nn.Linear(cfg.d_model, cfg.n_heads, bias=False) if cfg.use_attn_output_gate else None

    def forward(self, x, cos, sin, attn_mask, v0):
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

        k_attn = k.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else k
        v_attn = v.repeat_interleave(self.n_rep, dim=1) if self.n_rep > 1 else v
        if attn_mask is None:
            y = F.scaled_dot_product_attention(q, k_attn, v_attn, attn_mask=None, is_causal=True)
        else:
            y = F.scaled_dot_product_attention(q, k_attn, v_attn, attn_mask=attn_mask, is_causal=False)

        y = y.transpose(1, 2).contiguous()
        if self.attn_gate is not None:
            y = y * (2.0 * torch.sigmoid(self.attn_gate(x))).unsqueeze(-1)
        return self.wo(y.view(bsz, seq_len, self.n_heads * self.head_dim)), v0_out


class SwiGLUMLP(nn.Module):
    def __init__(self, cfg: ModernGPTHFConfig) -> None:
        super().__init__()
        self.w_gate = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_up = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_down = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: ModernGPTHFConfig, layer_idx: int) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, cfg.rms_norm_eps)
        self.attn = CausalSelfAttention(cfg, layer_idx)
        self.mlp_norm = RMSNorm(cfg.d_model, cfg.rms_norm_eps)
        self.mlp = SwiGLUMLP(cfg)

    def forward(self, x, cos, sin, attn_mask, v0):
        a, v0_out = self.attn(self.attn_norm(x), cos, sin, attn_mask, v0)
        x = x + a
        x = x + self.mlp(self.mlp_norm(x))
        return x, v0_out


class ModernGPTForCausalLM(PreTrainedModel):
    config_class = ModernGPTHFConfig
    supports_gradient_checkpointing = False

    def __init__(self, config: ModernGPTHFConfig) -> None:
        super().__init__(config)
        self.wte = nn.Embedding(config.padded_vocab_size, config.d_model)
        self.rope = RotaryEmbedding(config.head_dim, base=config.rope_theta)
        self.layers = nn.ModuleList([TransformerBlock(config, i) for i in range(config.n_layers)])
        self.final_norm = RMSNorm(config.d_model, config.rms_norm_eps)
        self.lm_head = (
            None
            if config.tie_word_embeddings
            else nn.Linear(config.d_model, config.padded_vocab_size, bias=False)
        )
        self.post_init()

    def get_input_embeddings(self):
        return self.wte

    def set_input_embeddings(self, value):
        self.wte = value

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.LongTensor] = None,
        **kwargs,
    ) -> CausalLMOutputWithPast:
        pos_ids, doc_mask = build_doc_positions_and_mask(
            input_ids,
            self.config.bos_token_id,
            self.config.use_doc_masking,
            getattr(self.config, "doc_mask_mode", "auto"),
        )
        cos, sin = self.rope(pos_ids)
        x = self.wte(input_ids)
        v0 = None
        for layer in self.layers:
            x, v0 = layer(x, cos, sin, doc_mask, v0)
        hidden = self.final_norm(x)
        out_weight = self.wte.weight if self.lm_head is None else self.lm_head.weight
        logits = F.linear(hidden, out_weight)
        if logits.shape[-1] > self.config.vocab_size:
            logits = logits[..., : self.config.vocab_size]

        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)).float(),
                shift_labels.view(-1),
                ignore_index=-100,
            )
        return CausalLMOutputWithPast(loss=loss, logits=logits)
'''


def export_to_huggingface(
    model: ModernGPT,
    tokenizer: PreTrainTokenizer,
    export_dir: str | Path,
    export_dtype: torch.dtype = torch.bfloat16,
) -> Path:
    """Export trained `ModernGPT` + `PreTrainTokenizer` into a self-contained HF directory."""
    import json

    out = Path(export_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 1. Save tokenizer files
    tokenizer.save_pretrained(out)

    # 2. Write standalone modeling & config python modules
    (out / "configuration_moderngpt.py").write_text(_STANDALONE_CONFIG_PY, encoding="utf-8")
    (out / "modeling_moderngpt.py").write_text(_STANDALONE_MODELING_PY, encoding="utf-8")

    # 3. Write config.json with auto_map for offline `trust_remote_code=True`
    cfg = model.cfg
    hf_config = {
        "architectures": ["ModernGPTForCausalLM"],
        "model_type": "moderngpt",
        "auto_map": {
            "AutoConfig": "configuration_moderngpt.ModernGPTHFConfig",
            "AutoModelForCausalLM": "modeling_moderngpt.ModernGPTForCausalLM",
        },
        "torch_dtype": "bfloat16" if export_dtype == torch.bfloat16 else "float32",
        "vocab_size": cfg.vocab_size,
        "padded_vocab_size": cfg.padded_vocab_size,
        "n_layers": cfg.n_layers,
        "d_model": cfg.d_model,
        "n_heads": cfg.n_heads,
        "n_kv_heads": cfg.n_kv_heads,
        "d_ff": cfg.d_ff,
        "max_seq_len": cfg.max_seq_len,
        "rope_theta": cfg.rope_theta,
        "rms_norm_eps": cfg.rms_norm_eps,
        "bos_token_id": cfg.bos_token_id,
        "eos_token_id": cfg.bos_token_id,
        "tie_word_embeddings": cfg.tie_word_embeddings,
        "use_qk_norm": cfg.use_qk_norm,
        "use_value_residual": cfg.use_value_residual,
        "use_attn_output_gate": cfg.use_attn_output_gate,
        "use_doc_masking": cfg.use_doc_masking,
        "doc_mask_mode": cfg.doc_mask_mode,
    }
    (out / "config.json").write_text(json.dumps(hf_config, indent=2), encoding="utf-8")

    # 4. Save clean weights in safetensors
    tensors: Dict[str, torch.Tensor] = {}
    for k, v in model.state_dict().items():
        clean_key = k.replace("_orig_mod.", "").replace("module.", "")
        tensors[clean_key] = v.detach().to(device="cpu", dtype=export_dtype).contiguous()
    save_file(tensors, str(out / "model.safetensors"))

    return out


@torch.no_grad()
def verify_pretrainbench_contract(
    export_dir: str | Path,
    device: str | torch.device = "cpu",
) -> Dict[str, object]:
    """Run PreTrainBench's 3 sanity checks: offline HF load, lossless UTF-8, and strict causality."""
    target = Path(export_dir)
    tok = AutoTokenizer.from_pretrained(str(target), local_files_only=True, use_fast=True)
    tok.clean_up_tokenization_spaces = False

    probe = "Sanity check 2026: ∀x ∈ ℝ, f(1042) = 3.14159! 🚀\n\tIndented line."
    roundtrip = tok.decode(tok.encode(probe, add_special_tokens=False), clean_up_tokenization_spaces=False)
    lossless_ok = roundtrip.encode("utf-8") == probe.encode("utf-8")
    if not lossless_ok:
        raise AssertionError("Exported HF tokenizer failed lossless UTF-8 round-trip check!")

    # Load in float32 on test device for high-precision causality verification
    hf_model = AutoModelForCausalLM.from_pretrained(
        str(target),
        trust_remote_code=True,
        local_files_only=True,
        torch_dtype=torch.float32,
    ).to(device)
    hf_model.eval()

    g = torch.Generator(device="cpu").manual_seed(42)
    seq_a = torch.randint(1, hf_model.config.vocab_size, (2, 24), generator=g).to(device)
    # Inject BOS document boundaries at index 0 and mid-sequence index 9
    bos_id = int(hf_model.config.bos_token_id)
    seq_a[:, 0] = bos_id
    seq_a[0, 9] = bos_id

    logits_a1 = hf_model(seq_a).logits
    logits_a2 = hf_model(seq_a).logits
    repeat_diff = float((logits_a1 - logits_a2).abs().max().item())

    # Mutate all tokens strictly after position 11 and confirm positions 0..11 do NOT change
    seq_b = seq_a.clone()
    seq_b[:, 12:] = (seq_b[:, 12:] + 137) % hf_model.config.vocab_size
    seq_b[1, 15] = bos_id  # Even injecting a future BOS must not affect past positions <= 11!
    logits_b = hf_model(seq_b).logits

    causal_diff = float((logits_a1[:, :12, :] - logits_b[:, :12, :]).abs().max().item())
    if causal_diff > 1e-5:
        raise AssertionError(f"Causality check FAILED: max prefix logit drift = {causal_diff:.3e}")

    return {
        "offline_load_ok": True,
        "lossless_utf8_ok": lossless_ok,
        "repeatability_max_diff": repeat_diff,
        "causality_max_prefix_diff": causal_diff,
        "causality_ok": causal_diff <= 1e-5,
    }


def main() -> None:
    """CLI to export any mid-run `.pt` checkpoint to Hugging Face format (even while training runs!)."""
    import argparse

    from pretrain.model.config import ModelConfig, TrainConfig

    parser = argparse.ArgumentParser(description="Export a mid-run PreTrain `.pt` checkpoint to HF format.")
    parser.add_argument("--ckpt", type=str, required=True, help="Path to step_XXXXXXX.pt or best_val.pt")
    parser.add_argument("--config", type=str, default=None, help="Optional resolved_config.yaml path.")
    parser.add_argument("--tokenizer-dir", type=str, default="data/tokenizer")
    parser.add_argument("--out", type=str, required=True, help="Target HF export directory.")
    parser.add_argument("--prefer-ema", action="store_true", default=True)
    args = parser.parse_args()

    ckpt_path = Path(args.ckpt)
    cfg_path = Path(args.config) if args.config else (ckpt_path.parent.parent / "resolved_config.yaml")
    train_cfg = TrainConfig.from_yaml(cfg_path) if cfg_path.exists() else TrainConfig(model=ModelConfig())

    tok = PreTrainTokenizer.from_pretrained(args.tokenizer_dir)
    train_cfg.model.vocab_size = tok.vocab_size
    train_cfg.model.padded_vocab_size = tok.padded_vocab_size
    train_cfg.model.bos_token_id = tok.bos_token_id

    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = ModernGPT(train_cfg.model)
    model.load_state_dict(payload["model"])

    if args.prefer_ema and payload.get("ema") and payload["ema"].get("num_updates", 0) > 0:
        shadow = payload["ema"]["shadow"]
        with torch.no_grad():
            for name, p in model.named_parameters():
                if name in shadow:
                    p.copy_(shadow[name].to(dtype=p.dtype))
        print(f"[Export] Loaded CPU FP32 EMA weights (step {payload.get('step')}).")
    else:
        print(f"[Export] Loaded raw weights (step {payload.get('step')}).")

    export_to_huggingface(model, tok, args.out, export_dtype=torch.bfloat16)
    sanity = verify_pretrainbench_contract(args.out, device="cpu")
    print(f"[Done] Exported & verified mid-run HF checkpoint at {args.out}: {sanity}")


if __name__ == "__main__":
    main()
