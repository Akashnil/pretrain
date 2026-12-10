"""Honest Dual Evaluation Suite: GPT-2 Perplexity Benchmarks + PreTrainBench 5-Genre BPB & Tasks.

Evaluates both our trained ModernGPT / HuggingFace export AND official OpenAI GPT-2 baselines
(`openai-community/gpt2` 124M, `gpt2-medium` 355M) through the exact same mathematical harness:

1. PreTrainBench 5-Genre Bits-Per-Byte (BPB):
   - Science, Code, Encyclopedia, News, Fiction
   - Equal-Weight Mean (20% each) AND PreTrainBench Weighted Mean (30/30/20/10/10)
2. Classic GPT-2 Paper Benchmarks (Radford et al., 2019 Table 3):
   - WikiText-2 (`test`) & WikiText-103 (`test`): Word-Level PPL, GPT-2-Equiv PPL, and BPB
   - LAMBADA (`test`): Final-word PPL & exact-match accuracy (%)
3. Downstream Multiple-Choice Benchmarks:
   - HellaSwag, PIQA, ARC-Easy, ARC-Challenge, WinoGrande, SciQ
   - Reports both Raw Accuracy (%) and PreTrainBench Chance-Normalized Score (`0 = random, 100 = perfect`).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple, TypeVar

import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

_T = TypeVar("_T")


def _hf_retry(fn: Callable[[], _T], retries: int = 5) -> _T:
    last_exc: Optional[Exception] = None
    for attempt in range(1, retries + 1):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            wait_s = min(25.0, 1.5 * (2 ** (attempt - 1)))
            print(f"  ! [HF Retry {attempt}/{retries}] {type(exc).__name__}: {exc}. Waiting {wait_s:.1f}s...", flush=True)
            time.sleep(wait_s)
    raise RuntimeError(f"HF download failed after {retries} attempts: {last_exc}")

PRETRAINBENCH_GENRE_WEIGHTS: Dict[str, float] = {
    "science": 0.30,
    "code": 0.30,
    "encyclopedia": 0.20,
    "news": 0.10,
    "fiction": 0.10,
}

# Published PreTrainBench & Public Lab Reference Points for FLOPs-vs-BPB Context
REFERENCE_MODELS: Tuple[dict, ...] = (
    {"name": "Ai2 Olmicro 275M (623B tok)", "flops": 7.9e20, "weighted_bpb": 0.8267, "few_shot": 30.2},
    {"name": "EleutherAI Pythia 1.4B (300B tok)", "flops": 2.4e21, "weighted_bpb": 0.7348, "few_shot": 26.2},
    {"name": "PreTrainBench: Gemini 4 Neon #1 Few-Shot (4.3B MoE)", "flops": 1.9e20, "weighted_bpb": 0.7283, "few_shot": 36.6},
    {"name": "PreTrainBench: GPT-6.2 Astra #1 BPB (2.5B Dense)", "flops": 7.4e20, "weighted_bpb": 0.7006, "few_shot": 35.2},
)

_WHITESPACE_WORD_RE = re.compile(r"\S+")


class CausalLMEvaluatorAdapter:
    """Uniform log-likelihood interface wrapping any HuggingFace CausalLM (ours or OpenAI GPT-2)."""

    def __init__(
        self,
        model_path_or_id: str | Path,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        max_context_override: Optional[int] = None,
    ) -> None:
        self.model_id = str(model_path_or_id)
        self.device = torch.device(device if torch.cuda.is_available() or str(device) == "cpu" else "cpu")
        self.dtype = dtype if self.device.type == "cuda" else torch.float32

        self.tokenizer = _hf_retry(
            lambda: AutoTokenizer.from_pretrained(self.model_id, use_fast=True, trust_remote_code=True)
        )
        self.tokenizer.clean_up_tokenization_spaces = False

        self.model = _hf_retry(
            lambda: AutoModelForCausalLM.from_pretrained(
                self.model_id,
                trust_remote_code=True,
                torch_dtype=self.dtype,
            )
        ).to(self.device)
        self.model.eval()

        bos = self.tokenizer.bos_token_id
        if bos is None:
            bos = self.tokenizer.eos_token_id
        if bos is None:
            raise ValueError(f"Model {self.model_id} has neither bos_token_id nor eos_token_id.")
        self.bos_token_id = int(bos)

        cfg = self.model.config
        inferred_ctx = getattr(cfg, "max_seq_len", None) or getattr(cfg, "n_positions", None) or getattr(
            cfg, "max_position_embeddings", 2048
        )
        self.max_context = int(max_context_override or min(int(inferred_ctx), 4096))
        self.total_params = sum(p.numel() for p in self.model.parameters())

    def encode_raw(self, text: str) -> List[int]:
        return self.tokenizer.encode(text, add_special_tokens=False)

    @torch.no_grad()
    def document_nll_nats(self, text: str, stride: int = 512) -> Tuple[float, int]:
        """Compute exact negative log-likelihood (in nats) of UTF-8 string `text` conditioned on BOS.

        Uses sliding-window context (`stride=512`) when `1 + len(tokens) > max_context` so every
        document token is scored exactly once with maximum left context.
        """
        doc_tokens = self.encode_raw(text)
        if not doc_tokens:
            return 0.0, 0

        seq = [self.bos_token_id] + doc_tokens
        seq_len = len(seq)
        max_ctx = self.max_context
        eff_stride = min(stride, max_ctx // 2) if max_ctx > 2 else 1

        total_nll = 0.0
        prev_end = 1  # seq[0] is BOS; target tokens are seq[1 .. seq_len-1]

        for begin in range(0, seq_len, eff_stride):
            end = min(begin + max_ctx, seq_len)
            trg_len = end - prev_end
            if trg_len <= 0:
                if end == seq_len:
                    break
                continue

            window = torch.tensor([seq[begin:end]], dtype=torch.long, device=self.device)
            inputs = window[:, :-1]
            targets = window[:, 1:].clone()
            # Mask already-scored prefix targets in overlapping sliding window
            keep_from = targets.size(1) - trg_len
            if keep_from > 0:
                targets[:, :keep_from] = -100

            logits = self.model(inputs).logits
            loss_sum = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)).float(),
                targets.reshape(-1),
                ignore_index=-100,
                reduction="sum",
            )
            total_nll += float(loss_sum.item())
            prev_end = end
            if end == seq_len:
                break

        return total_nll, len(doc_tokens)

    @torch.no_grad()
    def score_continuations(self, context: str, continuations: Sequence[str]) -> List[Tuple[float, float]]:
        """Return `[(sum_logprob, byte_norm_logprob), ...]` for each candidate continuation."""
        ctx_ids = [self.bos_token_id] + self.encode_raw(context)
        results: List[Tuple[float, float]] = []

        for cont in continuations:
            full_ids = [self.bos_token_id] + self.encode_raw(context + cont)
            # Determine exact suffix tokens corresponding to `cont`
            prefix_len = min(len(ctx_ids), len(full_ids) - 1)
            while prefix_len > 1 and full_ids[:prefix_len] != ctx_ids[:prefix_len]:
                prefix_len -= 1

            if len(full_ids) > self.max_context:
                trim = len(full_ids) - self.max_context
                full_ids = full_ids[trim:]
                prefix_len = max(1, prefix_len - trim)

            trg_start = prefix_len - 1
            inp = torch.tensor([full_ids[:-1]], dtype=torch.long, device=self.device)
            tgt = torch.tensor([full_ids[1:]], dtype=torch.long, device=self.device)

            logits = self.model(inp).logits[:, trg_start:, :].float()
            target_slice = tgt[:, trg_start:]
            token_nll = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                target_slice.reshape(-1),
                reduction="sum",
            )
            logprob = -float(token_nll.item())
            num_bytes = max(1, len(cont.encode("utf-8")))
            results.append((logprob, logprob / num_bytes))

        return results


def evaluate_5genre_bpb(
    adapter: CausalLMEvaluatorAdapter,
    jsonl_path: str | Path,
    max_docs_per_genre: Optional[int] = None,
    show_progress: bool = True,
) -> Dict[str, object]:
    """Evaluate Bits-Per-Byte across Science, Code, Encyclopedia, News, and Fiction."""
    path = Path(jsonl_path)
    if not path.exists():
        raise FileNotFoundError(f"5-genre evaluation JSONL not found at {path}.")

    by_genre_nll: Dict[str, float] = {g: 0.0 for g in PRETRAINBENCH_GENRE_WEIGHTS}
    by_genre_bytes: Dict[str, int] = {g: 0 for g in PRETRAINBENCH_GENRE_WEIGHTS}
    by_genre_docs: Dict[str, int] = {g: 0 for g in PRETRAINBENCH_GENRE_WEIGHTS}

    with path.open("r", encoding="utf-8") as jf:
        rows = [json.loads(line) for line in jf if line.strip()]
    iterator = tqdm(rows, desc="5-Genre BPB", leave=False) if show_progress else rows

    for row in iterator:
        genre = row["genre"]
        if genre not in by_genre_nll:
            continue
        if max_docs_per_genre is not None and by_genre_docs[genre] >= max_docs_per_genre:
            continue
        text = row["text"][:18_000]  # Matches PreTrainBench's 18,000-char evaluation truncation
        raw_bytes = len(text.encode("utf-8"))
        if raw_bytes == 0:
            continue
        nll_nats, _ = adapter.document_nll_nats(text, stride=512)
        by_genre_nll[genre] += nll_nats
        by_genre_bytes[genre] += raw_bytes
        by_genre_docs[genre] += 1

    ln2 = math.log(2.0)
    per_genre_bpb: Dict[str, float] = {}
    for g in PRETRAINBENCH_GENRE_WEIGHTS:
        if by_genre_bytes[g] > 0:
            per_genre_bpb[g] = by_genre_nll[g] / (ln2 * by_genre_bytes[g])
        else:
            per_genre_bpb[g] = float("nan")

    valid_genres = [g for g, v in per_genre_bpb.items() if not math.isnan(v)]
    equal_bpb = sum(per_genre_bpb[g] for g in valid_genres) / max(1, len(valid_genres))

    w_sum = sum(PRETRAINBENCH_GENRE_WEIGHTS[g] for g in valid_genres)
    weighted_bpb = (
        sum(per_genre_bpb[g] * PRETRAINBENCH_GENRE_WEIGHTS[g] for g in valid_genres) / max(1e-9, w_sum)
    )
    total_bytes = sum(by_genre_bytes.values())
    every_byte_bpb = sum(by_genre_nll.values()) / (ln2 * max(1, total_bytes))

    return {
        "per_genre_bpb": {k: round(v, 4) for k, v in per_genre_bpb.items()},
        "equal_weight_bpb": round(equal_bpb, 4),
        "pretrainbench_weighted_bpb": round(weighted_bpb, 4),
        "every_byte_bpb": round(every_byte_bpb, 4),
        "total_eval_bytes": total_bytes,
        "docs_per_genre": by_genre_docs,
    }


def evaluate_corpus_perplexity(
    adapter: CausalLMEvaluatorAdapter,
    full_text: str,
    gpt2_ref_tokenizer=None,  # noqa: ANN001
    stride: int = 512,
) -> Dict[str, float]:
    """Compute Word-Level PPL, GPT-2-Equivalent Token PPL, Raw Token PPL, and BPB on a held-out corpus."""
    utf8_bytes = len(full_text.encode("utf-8"))
    word_count = len(_WHITESPACE_WORD_RE.findall(full_text))

    if gpt2_ref_tokenizer is None:
        import tiktoken

        enc = tiktoken.get_encoding("gpt2")
        gpt2_tokens = len(enc.encode_ordinary(full_text))
    else:
        gpt2_tokens = len(gpt2_ref_tokenizer.encode(full_text, add_special_tokens=False))

    nll_nats, model_tokens = adapter.document_nll_nats(full_text, stride=stride)
    bpb = nll_nats / (math.log(2.0) * max(1, utf8_bytes))
    word_ppl = math.exp(min(30.0, nll_nats / max(1, word_count)))
    gpt2_equiv_ppl = math.exp(min(30.0, nll_nats / max(1, gpt2_tokens)))
    raw_token_ppl = math.exp(min(30.0, nll_nats / max(1, model_tokens)))

    return {
        "bpb": round(bpb, 4),
        "word_ppl": round(word_ppl, 2),
        "gpt2_equiv_ppl": round(gpt2_equiv_ppl, 2),
        "raw_token_ppl": round(raw_token_ppl, 2),
        "num_words": word_count,
        "num_gpt2_tokens": gpt2_tokens,
        "num_model_tokens": model_tokens,
    }


@torch.no_grad()
def evaluate_lambada(
    adapter: CausalLMEvaluatorAdapter,
    max_examples: Optional[int] = None,
) -> Dict[str, float]:
    """Evaluate OpenAI LAMBADA final-word Perplexity and Exact-Match Accuracy."""
    from datasets import load_dataset

    ds = _hf_retry(lambda: load_dataset("EleutherAI/lambada_openai", "default", split="test"))
    total_nll = 0.0
    total_words = 0
    correct = 0

    rows = list(ds)
    if max_examples is not None:
        rows = rows[:max_examples]

    for row in tqdm(rows, desc="LAMBADA", leave=False):
        text = row["text"].strip()
        last_space = text.rfind(" ")
        if last_space <= 0:
            continue
        prefix = text[:last_space]
        full_ids = [adapter.bos_token_id] + adapter.encode_raw(text)
        pref_ids = [adapter.bos_token_id] + adapter.encode_raw(prefix)

        # Locate exact subword span corresponding to `" " + final_word`
        split_idx = min(len(pref_ids), len(full_ids) - 1)
        while split_idx > 1 and full_ids[:split_idx] != pref_ids[:split_idx]:
            split_idx -= 1

        if len(full_ids) > adapter.max_context:
            trim = len(full_ids) - adapter.max_context
            full_ids = full_ids[trim:]
            split_idx = max(1, split_idx - trim)

        inp = torch.tensor([full_ids[:-1]], dtype=torch.long, device=adapter.device)
        tgt = torch.tensor([full_ids[1:]], dtype=torch.long, device=adapter.device)
        trg_start = split_idx - 1

        logits = adapter.model(inp).logits[:, trg_start:, :].float()
        target_tokens = tgt[:, trg_start:]

        word_nll = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            target_tokens.reshape(-1),
            reduction="sum",
        )
        preds = logits.argmax(dim=-1)
        if bool((preds == target_tokens).all().item()):
            correct += 1

        total_nll += float(word_nll.item())
        total_words += 1

    ppl = math.exp(min(30.0, total_nll / max(1, total_words)))
    acc = 100.0 * correct / max(1, total_words)
    return {
        "lambada_ppl": round(ppl, 2),
        "lambada_acc": round(acc, 2),
        "num_examples": total_words,
    }


def _chance_normalized(acc_pct: float, chance_pct: float) -> float:
    return 100.0 * (acc_pct - chance_pct) / max(1e-6, 100.0 - chance_pct)


def evaluate_downstream_mc(
    adapter: CausalLMEvaluatorAdapter,
    max_examples_per_task: int = 500,
) -> Dict[str, dict]:
    """Evaluate core multiple-choice reasoning tasks with raw & PreTrainBench chance-normalized scores."""
    from datasets import load_dataset

    tasks_out: Dict[str, dict] = {}

    def _score_mc_items(items: Sequence[Tuple[str, List[str], int]], chance_pct: float, use_norm: bool) -> dict:
        correct = 0
        for ctx, choices, gold in items:
            scores = adapter.score_continuations(ctx, choices)
            metric_idx = 1 if use_norm else 0
            pred = max(range(len(choices)), key=lambda i: scores[i][metric_idx])
            if pred == gold:
                correct += 1
        acc = 100.0 * correct / max(1, len(items))
        return {
            "acc": round(acc, 2),
            "normalized_0_100": round(_chance_normalized(acc, chance_pct), 2),
            "chance": chance_pct,
            "n": len(items),
        }

    # 1. HellaSwag (chance = 25%)
    try:
        hs_ds = load_dataset("Rowan/hellaswag", split="validation")
        hs_items = []
        for row in list(hs_ds)[:max_examples_per_task]:
            ctx = row["ctx"].strip()
            choices = [" " + e.strip() for e in row["endings"]]
            gold = int(row["label"])
            hs_items.append((ctx, choices, gold))
        tasks_out["hellaswag"] = _score_mc_items(hs_items, chance_pct=25.0, use_norm=True)
    except Exception as exc:  # noqa: BLE001
        tasks_out["hellaswag"] = {"error": str(exc)}

    # 2. ARC-Easy & ARC-Challenge (chance = 25%)
    for subset, key in (("ARC-Easy", "arc_easy"), ("ARC-Challenge", "arc_challenge")):
        try:
            arc_ds = load_dataset("allenai/ai2_arc", subset, split="test")
            arc_items = []
            for row in list(arc_ds)[:max_examples_per_task]:
                labels = list(row["choices"]["label"])
                texts = list(row["choices"]["text"])
                if row["answerKey"] not in labels or len(texts) < 2:
                    continue
                gold = labels.index(row["answerKey"])
                ctx = f"Question: {row['question'].strip()}\nAnswer:"
                choices = [" " + t.strip() for t in texts]
                arc_items.append((ctx, choices, gold))
            tasks_out[key] = _score_mc_items(arc_items, chance_pct=25.0, use_norm=True)
        except Exception as exc:  # noqa: BLE001
            tasks_out[key] = {"error": str(exc)}

    # 3. SciQ (chance = 25%)
    try:
        sciq_ds = load_dataset("allenai/sciq", split="test")
        sciq_items = []
        for row in list(sciq_ds)[:max_examples_per_task]:
            ctx = f"Question: {row['question'].strip()}\nAnswer:"
            choices = [
                " " + row["correct_answer"].strip(),
                " " + row["distractor1"].strip(),
                " " + row["distractor2"].strip(),
                " " + row["distractor3"].strip(),
            ]
            sciq_items.append((ctx, choices, 0))
        tasks_out["sciq"] = _score_mc_items(sciq_items, chance_pct=25.0, use_norm=False)
    except Exception as exc:  # noqa: BLE001
        tasks_out["sciq"] = {"error": str(exc)}

    # 4. PIQA (chance = 50%, tries Parquet mirror first for datasets>=3.0 compatibility)
    for piqa_repo in ("baber/piqa", "ybisk/piqa"):
        try:
            piqa_ds = load_dataset(piqa_repo, split="validation")
            piqa_items = []
            for row in list(piqa_ds)[:max_examples_per_task]:
                ctx = f"Goal: {row['goal'].strip()}\nSolution:"
                choices = [" " + row["sol1"].strip(), " " + row["sol2"].strip()]
                piqa_items.append((ctx, choices, int(row["label"])))
            tasks_out["piqa"] = _score_mc_items(piqa_items, chance_pct=50.0, use_norm=True)
            break
        except Exception as exc:  # noqa: BLE001
            tasks_out["piqa"] = {"error": str(exc)}

    # 5. WinoGrande (chance = 50%)
    try:
        wg_ds = load_dataset("allenai/winogrande", "winogrande_xl", split="validation")
        wg_items = []
        for row in list(wg_ds)[:max_examples_per_task]:
            sent = row["sentence"]
            if "_" not in sent:
                continue
            pre, post = sent.split("_", 1)
            ctx = pre.rstrip()
            choices = [
                " " + row["option1"].strip() + post,
                " " + row["option2"].strip() + post,
            ]
            gold = int(row["answer"]) - 1
            wg_items.append((ctx, choices, gold))
        tasks_out["winogrande"] = _score_mc_items(wg_items, chance_pct=50.0, use_norm=False)
    except Exception as exc:  # noqa: BLE001
        tasks_out["winogrande"] = {"error": str(exc)}

    valid_norm = [v["normalized_0_100"] for v in tasks_out.values() if "normalized_0_100" in v]
    tasks_out["aggregate_normalized_0_100"] = {
        "score": round(sum(valid_norm) / max(1, len(valid_norm)), 2),
        "num_tasks": len(valid_norm),
    }
    return tasks_out
