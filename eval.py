"""Comprehensive Honest Evaluation CLI: Our Model vs. Official OpenAI GPT-2 & PreTrainBench Scales.

Usage:
  python eval.py --model runs/stage1_139m_overnight/final_model --compare-gpt2
  python eval.py --model runs/smoke_32m/final_model --quick
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
from typing import Dict, List, Optional

from pretrain.eval.evaluator import (
    REFERENCE_MODELS,
    CausalLMEvaluatorAdapter,
    evaluate_5genre_bpb,
    evaluate_corpus_perplexity,
    evaluate_downstream_mc,
    evaluate_lambada,
)
from pretrain.export_hf import verify_pretrainbench_contract


def _load_wikitext_test(subset: str) -> str:
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", subset, split="test")
    return "\n\n".join(row["text"] for row in ds if row["text"].strip())


def run_evaluation_for_model(
    model_path_or_id: str,
    bpb_test_jsonl: Path,
    device: str,
    quick: bool = False,
    is_local_export: bool = False,
) -> Dict[str, object]:
    result: Dict[str, object] = {"model": model_path_or_id}

    if is_local_export and (Path(model_path_or_id) / "modeling_moderngpt.py").exists():
        print(f"\n[Sanity] Verifying PreTrainBench offline contract & causality for {model_path_or_id}...")
        result["sanity_contract"] = verify_pretrainbench_contract(model_path_or_id, device="cpu")
        print(f"  + Passed lossless UTF-8 & causality check: {result['sanity_contract']}")

    print(f"\n[Load] Loading model `{model_path_or_id}` on {device}...")
    adapter = CausalLMEvaluatorAdapter(model_path_or_id, device=device)
    result["total_params"] = adapter.total_params
    result["max_context"] = adapter.max_context

    if bpb_test_jsonl.exists():
        print(f"[1/4] Evaluating PreTrainBench-style 5-Genre Held-Out BPB ({bpb_test_jsonl})...")
        result["bpb_5genre"] = evaluate_5genre_bpb(
            adapter,
            bpb_test_jsonl,
            max_docs_per_genre=15 if quick else None,
        )

    if not quick or not is_local_export:
        pass

    # WikiText-2 (and WikiText-103 on full evaluation)
    try:
        print("[2/4] Evaluating WikiText-2 (`test`) held-out perplexity...")
        wt2_text = _load_wikitext_test("wikitext-2-raw-v1")
        if quick:
            wt2_text = wt2_text[:120_000]
        result["wikitext2"] = evaluate_corpus_perplexity(adapter, wt2_text, stride=512)

        if not quick:
            print("[2b/4] Evaluating WikiText-103 (`test`) held-out perplexity...")
            wt103_text = _load_wikitext_test("wikitext-103-raw-v1")
            result["wikitext103"] = evaluate_corpus_perplexity(adapter, wt103_text, stride=512)
    except Exception as exc:  # noqa: BLE001
        result["wikitext_error"] = str(exc)

    # LAMBADA
    try:
        print("[3/4] Evaluating OpenAI LAMBADA (`test`) final-word PPL & accuracy...")
        result["lambada"] = evaluate_lambada(adapter, max_examples=150 if quick else None)
    except Exception as exc:  # noqa: BLE001
        result["lambada_error"] = str(exc)

    # Downstream Multiple-Choice Benchmarks
    try:
        print("[4/4] Evaluating Downstream Zero-Shot Reasoning Benchmarks...")
        result["downstream"] = evaluate_downstream_mc(
            adapter,
            max_examples_per_task=100 if quick else 500,
        )
    except Exception as exc:  # noqa: BLE001
        result["downstream_error"] = str(exc)

    return result


def format_markdown_report(
    results: List[Dict[str, object]],
    training_summary: Optional[dict] = None,
) -> str:
    lines: List[str] = ["# PreTrain Honest Evaluation Report (GPT-2 & PreTrainBench Comparison)\n"]

    if training_summary:
        flops = training_summary.get("approx_training_flops", 0)
        lines.append(
            f"- **Run:** `{training_summary.get('run_name')}` | "
            f"**Tokens Trained:** `{training_summary.get('tokens_seen', 0):,}` | "
            f"**Approx Compute:** `{flops:.2e} FLOPs` | "
            f"**Wall Time:** `{training_summary.get('wall_time_hours')} hrs` | "
            f"**Selected Weights:** `{training_summary.get('selected_checkpoint')}`\n"
        )

    # 1. PreTrainBench 5-Genre BPB Table
    lines.append("## 1. Held-Out 5-Genre Bits-Per-Byte (BPB - Lower is Better)\n")
    lines.append(
        "| Model | Params | Weighted BPB (30/30/20/10/10) | Equal-Weight BPB | Science | Code | Encyclopedia | News | Fiction |"
    )
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in results:
        bpb = r.get("bpb_5genre")
        if not isinstance(bpb, dict):
            continue
        pg = bpb.get("per_genre_bpb", {})
        params_m = f"{int(r.get('total_params', 0)) / 1e6:.1f}M"
        lines.append(
            f"| `{r['model']}` | {params_m} | **{bpb.get('pretrainbench_weighted_bpb')}** | "
            f"{bpb.get('equal_weight_bpb')} | {pg.get('science', '-')} | {pg.get('code', '-')} | "
            f"{pg.get('encyclopedia', '-')} | {pg.get('news', '-')} | {pg.get('fiction', '-')} |"
        )

    lines.append("\n### Published PreTrainBench & Public Lab Scaling Reference Points\n")
    lines.append("| Reference Model | Training FLOPs | PreTrainBench Weighted BPB | Few-Shot (0-100) |")
    lines.append("| :--- | :---: | :---: | :---: |")
    for ref in REFERENCE_MODELS:
        lines.append(
            f"| {ref['name']} | `{ref['flops']:.2e}` | {ref['weighted_bpb']:.4f} | {ref['few_shot']:.1f} |"
        )

    # 2. Classic GPT-2 Perplexity Table
    lines.append("\n## 2. Classic GPT-2 Held-Out Perplexity & LAMBADA (Lower PPL / Higher Acc is Better)\n")
    lines.append(
        "| Model | WikiText-2 Word PPL | WikiText-2 GPT2-Equiv PPL | WikiText-2 BPB | WikiText-103 Word PPL | LAMBADA PPL | LAMBADA Acc (%) |"
    )
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in results:
        wt2 = r.get("wikitext2", {}) if isinstance(r.get("wikitext2"), dict) else {}
        wt103 = r.get("wikitext103", {}) if isinstance(r.get("wikitext103"), dict) else {}
        lam = r.get("lambada", {}) if isinstance(r.get("lambada"), dict) else {}
        lines.append(
            f"| `{r['model']}` | **{wt2.get('word_ppl', '-')}** | {wt2.get('gpt2_equiv_ppl', '-')} | "
            f"{wt2.get('bpb', '-')} | **{wt103.get('word_ppl', '-')}** | "
            f"**{lam.get('lambada_ppl', '-')}** | **{lam.get('lambada_acc', '-')}** |"
        )

    # 3. Downstream Reasoning Table
    lines.append("\n## 3. Downstream Benchmarks — Raw Accuracy (%) & Chance-Normalized `[0..100]`\n")
    lines.append(
        "| Model | Avg Normalized (0-100) | HellaSwag | PIQA | ARC-Easy | ARC-Challenge | WinoGrande | SciQ |"
    )
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in results:
        ds = r.get("downstream", {}) if isinstance(r.get("downstream"), dict) else {}
        if not ds:
            continue

        def _fmt(task_key: str) -> str:
            t = ds.get(task_key, {})
            if isinstance(t, dict) and "acc" in t:
                return f"{t['acc']:.1f}% ({t['normalized_0_100']:+.1f})"
            return "-"

        agg = ds.get("aggregate_normalized_0_100", {}).get("score", "-")
        lines.append(
            f"| `{r['model']}` | **{agg}** | {_fmt('hellaswag')} | {_fmt('piqa')} | "
            f"{_fmt('arc_easy')} | {_fmt('arc_challenge')} | {_fmt('winogrande')} | {_fmt('sciq')} |"
        )

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained model vs. OpenAI GPT-2 & PreTrainBench.")
    parser.add_argument("--model", type=str, required=True, help="Path to exported HF final_model directory.")
    parser.add_argument("--data-dir", type=str, default="data", help="Data directory containing eval/ splits.")
    parser.add_argument("--compare-gpt2", action="store_true", help="Also evaluate official openai-community/gpt2 (124M).")
    parser.add_argument("--compare-gpt2-medium", action="store_true", help="Also evaluate official gpt2-medium (355M).")
    parser.add_argument("--quick", action="store_true", help="Fast subset evaluation for quick local verification.")
    parser.add_argument("--offline-only", action="store_true", help="Run only local 5-genre BPB & sanity checks (no HF downloads).")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--output", type=str, default=None, help="Optional output directory for eval_report.md.")
    args = parser.parse_args()

    bpb_jsonl = Path(args.data_dir) / "eval" / "bpb_5genre_test.jsonl"
    model_path = Path(args.model)
    out_dir = Path(args.output) if args.output else (model_path.parent if model_path.exists() else Path("."))
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_path = model_path.parent / "training_summary.json"
    training_summary = (
        json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else None
    )

    all_results: List[Dict[str, object]] = []

    if args.offline_only:
        sanity = verify_pretrainbench_contract(model_path, device="cpu")
        adapter = CausalLMEvaluatorAdapter(model_path, device=args.device)
        bpb = evaluate_5genre_bpb(adapter, bpb_jsonl) if bpb_jsonl.exists() else {}
        all_results.append(
            {
                "model": str(model_path),
                "total_params": adapter.total_params,
                "sanity_contract": sanity,
                "bpb_5genre": bpb,
            }
        )
    else:
        all_results.append(
            run_evaluation_for_model(
                str(model_path),
                bpb_test_jsonl=bpb_jsonl,
                device=args.device,
                quick=args.quick,
                is_local_export=True,
            )
        )
        if args.compare_gpt2:
            all_results.append(
                run_evaluation_for_model(
                    "openai-community/gpt2",
                    bpb_test_jsonl=bpb_jsonl,
                    device=args.device,
                    quick=args.quick,
                    is_local_export=False,
                )
            )
        if args.compare_gpt2_medium:
            all_results.append(
                run_evaluation_for_model(
                    "openai-community/gpt2-medium",
                    bpb_test_jsonl=bpb_jsonl,
                    device=args.device,
                    quick=args.quick,
                    is_local_export=False,
                )
            )

    report_md = format_markdown_report(all_results, training_summary=training_summary)
    print("\n" + report_md)

    (out_dir / "eval_report.md").write_text(report_md, encoding="utf-8")
    (out_dir / "eval_results.json").write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"[Saved] Markdown report -> {out_dir / 'eval_report.md'}")
    print(f"[Saved] Raw JSON metrics -> {out_dir / 'eval_results.json'}")


if __name__ == "__main__":
    main()
