"""Comprehensive test suite verifying tokenizer losslessness, decontamination, ModernGPT causality,
chunked cross-entropy gradient equivalence, NorMuon+AdamW convergence, checkpoint resume, and HF export.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F

from pretrain.data.decontaminate import Decontaminator
from pretrain.data.prepare import prepare_dataset
from pretrain.eval.evaluator import CausalLMEvaluatorAdapter, evaluate_5genre_bpb
from pretrain.export_hf import export_to_huggingface, verify_pretrainbench_contract
from pretrain.model.config import ModelConfig, OptimConfig, TrainConfig
from pretrain.model.modern_gpt import (
    ModernGPT,
    build_doc_positions_and_mask,
    chunked_linear_cross_entropy,
)
from pretrain.tokenizer.bpe_tokenizer import train_custom_bpe_tokenizer
from train import train


def test_custom_bpe_lossless_and_digit_split(tmp_path: Path) -> None:
    corpus = [
        "Quantum mechanics & statistical physics: E = h * f, c = 299792458 m/s.",
        "def fib(n: int) -> int:\n    return n if n <= 1 else fib(n - 1) + fib(n - 2)\n",
        "Multilingual & symbols: Café 東京 🚀 $19,840.75 — [exact\twhitespace\r\npreserved!]",
    ] * 40
    tok = train_custom_bpe_tokenizer(corpus, tmp_path / "tok", vocab_size=512)
    tok.verify_lossless()
    assert tok.bos_token_id == 0
    assert len(tok.encode("20261209", prepend_bos=False)) == 8


def test_dual_decontamination_13gram_and_50byte() -> None:
    dec = Decontaminator(ngram_size=13, byte_chunk_size=50, min_chars=40)
    eval_secret = (
        "The quick emerald fox leaped gracefully over thirteen lazy marble statues near the harbor."
    )
    dec.add_eval_texts([eval_secret])

    clean_doc = "Completely unrelated scientific article discussing stellar nucleosynthesis in massive stars."
    leaked_doc = (
        "Web scrape header: Later that evening, the quick emerald fox leaped gracefully over "
        "thirteen lazy marble statues near the harbor before vanishing."
    )

    assert dec.accept_training_doc(clean_doc) is True
    # Duplicate rejection
    assert dec.accept_training_doc(clean_doc) is False
    # Benchmark contamination rejection
    assert dec.accept_training_doc(leaked_doc) is False
    assert (dec.stats.dropped_50byte_overlap + dec.stats.dropped_13gram_overlap) >= 1


def test_doc_position_reset_and_strict_causality() -> None:
    # Sequence with packed documents starting at index 0 and index 5
    tokens = torch.tensor([[0, 11, 12, 13, 14, 0, 21, 22, 0, 31]], dtype=torch.long)
    pos_ids, mask = build_doc_positions_and_mask(
        tokens, bos_token_id=0, use_doc_masking=True, doc_mask_mode="dense"
    )

    expected_pos = torch.tensor([[0, 1, 2, 3, 4, 0, 1, 2, 0, 1]], dtype=torch.long)
    assert torch.equal(pos_ids, expected_pos)
    assert mask is not None
    # Token 6 (in Doc 2) must NOT attend to Token 2 (in Doc 1), MUST attend to Token 5 (Doc 2 BOS)
    assert bool(mask[0, 0, 6, 2].item()) is False
    assert bool(mask[0, 0, 6, 5].item()) is True
    assert bool(mask[0, 0, 6, 6].item()) is True
    assert bool(mask[0, 0, 6, 7].item()) is False


def test_chunked_ce_matches_dense_ce_and_gradients() -> None:
    torch.manual_seed(7)
    h1 = torch.randn(2, 17, 32, requires_grad=True)
    w1 = torch.randn(140, 32, requires_grad=True)
    h2 = h1.detach().clone().requires_grad_(True)
    w2 = w1.detach().clone().requires_grad_(True)
    y = torch.randint(0, 128, (2, 17))

    loss_chunked = chunked_linear_cross_entropy(h1, w1, y, real_vocab_size=128, chunk_tokens=5)
    loss_chunked.backward()

    logits_full = F.linear(h2, w2)[..., :128].float()
    loss_full = F.cross_entropy(logits_full.reshape(-1, 128), y.reshape(-1))
    loss_full.backward()

    assert torch.allclose(loss_chunked, loss_full, atol=1e-6)
    assert h1.grad is not None and h2.grad is not None
    assert w1.grad is not None and w2.grad is not None
    assert torch.allclose(h1.grad, h2.grad, atol=1e-5)
    assert torch.allclose(w1.grad, w2.grad, atol=1e-5)


def test_end_to_end_prepare_train_resume_export_and_eval(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    run_dir = tmp_path / "run_e2e"

    manifest = prepare_dataset(preset="offline_synthetic", data_dir=data_dir, seed=99)
    assert len(manifest["stage1_shards"]) >= 1
    assert len(manifest["stage2_shards"]) >= 1

    cfg = TrainConfig(
        run_name="test_e2e",
        output_dir=str(run_dir),
        data_dir=str(data_dir),
        total_tokens=16_384,
        global_batch_tokens=1024,
        stage1_seq_len=64,
        stage1_micro_batch_size=4,
        stage2_seq_len=128,
        stage2_micro_batch_size=2,
        precision="bf16",
        compile_model=False,
        log_every_steps=4,
        val_every_steps=8,
        ckpt_every_steps=6,
        model=ModelConfig(
            vocab_size=manifest["vocab_size"],
            padded_vocab_size=manifest["padded_vocab_size"],
            n_layers=4,
            d_model=128,
            n_heads=4,
            n_kv_heads=2,
            d_ff=384,
            max_seq_len=256,
            ce_chunk_tokens=64,
        ),
        optim=OptimConfig(
            optimizer_type="normuon_adamw",
            lr=3e-3,
            warmup_fraction=0.1,
            cooldown_fraction=0.3,
            ema_enabled=True,
            ema_update_every=2,
        ),
    )

    # 1. Train first 6 steps & checkpoint
    train(cfg, resume=None, max_steps_override=6)
    assert (run_dir / "checkpoints" / "step_0000006.pt").exists()

    # 2. Resume automatically and finish through Stage-2 cooldown (step 16) + HF export
    cfg_resumed = TrainConfig.from_yaml(run_dir / "resolved_config.yaml")
    final_hf = train(cfg_resumed, resume="auto", max_steps_override=16)
    assert (final_hf / "model.safetensors").exists()

    # 3. Verify PreTrainBench contract & evaluate 5-genre BPB
    sanity = verify_pretrainbench_contract(final_hf, device="cpu")
    assert sanity["causality_ok"] is True
    assert sanity["lossless_utf8_ok"] is True

    device = "cuda" if torch.cuda.is_available() else "cpu"
    adapter = CausalLMEvaluatorAdapter(final_hf, device=device)
    bpb = evaluate_5genre_bpb(
        adapter,
        data_dir / "eval" / "bpb_5genre_test.jsonl",
        max_docs_per_genre=4,
        show_progress=False,
    )
    assert 0.2 < float(bpb["pretrainbench_weighted_bpb"]) < 5.0


def test_jsonl_unicode_line_separators_in_val_bpb(tmp_path: Path) -> None:
    """Ensure U+2028, U+2029, form-feed (\\x0c), and NEL (\\x85) inside web docs never break JSONL parsing."""
    import json
    from contextlib import nullcontext

    from train import evaluate_fast_val_bpb

    corpus = ["Scientific text with Unicode separators \u2028 and \u2029 and \x0c form-feed." * 4] * 10
    tok = train_custom_bpe_tokenizer(corpus, tmp_path / "tok_u", vocab_size=384)
    val_file = tmp_path / "bpb_5genre_val.jsonl"
    with val_file.open("w", encoding="utf-8") as f:
        for g in ("science", "code", "encyclopedia", "news", "fiction"):
            row = {"genre": g, "text": f"Header\u2028Body\u2029PageBreak\x0cNextLine\x85Footer for {g} " * 5}
            # Intentionally write with ensure_ascii=False to test raw Unicode separator resilience
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    model = ModernGPT(
        ModelConfig(vocab_size=tok.vocab_size, padded_vocab_size=tok.padded_vocab_size, n_layers=2, d_model=64, n_heads=4, n_kv_heads=2, d_ff=128)
    )
    metrics = evaluate_fast_val_bpb(model, tok, val_file, torch.device("cpu"), nullcontext())
    assert "val_bpb_weighted" in metrics


def test_monitor_deduplicates_restarted_runs(tmp_path: Path) -> None:
    import json

    from monitor import build_dashboard

    run_dir = tmp_path / "smoke_test_run"
    run_dir.mkdir()
    mfile = run_dir / "metrics.jsonl"
    # Simulate aborted Run #1 (steps 1..100) followed by fresh Run #2 (steps 1..200)
    rows = [
        {"type": "train", "step": 1, "total_steps": 457, "tokens_seen": 65536, "loss": 10.8, "lr": 0.001, "tok_per_sec": 40000, "peak_vram_gb": 1.9, "eta_sec": 300},
        {"type": "train", "step": 100, "total_steps": 457, "tokens_seen": 6553600, "loss": 5.5, "lr": 0.002, "tok_per_sec": 43000, "peak_vram_gb": 1.9, "eta_sec": 200},
        {"type": "train", "step": 1, "total_steps": 457, "tokens_seen": 65536, "loss": 10.7, "lr": 0.001, "tok_per_sec": 41000, "peak_vram_gb": 1.9, "eta_sec": 300},
        {"type": "train", "step": 200, "total_steps": 457, "tokens_seen": 13107200, "loss": 4.2, "lr": 0.002, "tok_per_sec": 44000, "peak_vram_gb": 1.9, "eta_sec": 100},
    ]
    mfile.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    summary = build_dashboard(run_dir)
    assert "step 200/457" in summary
    html = (run_dir / "dashboard.html").read_text(encoding="utf-8")
    # Polyline should have exactly 2 points from Run #2 (not 4 overlapping points!)
    loss_section = html.split("Training Cross-Entropy Loss")[1].split("</svg>")[0]
    points_attr = loss_section.split('points="')[1].split('"')[0]
    assert len(points_attr.split()) == 2
