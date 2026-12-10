"""End-to-end open dataset streaming, benchmark decontamination, 49k BPE training, and sharding.

Usage examples:
  python -m pretrain.data.prepare --preset smoke
  python -m pretrain.data.prepare --preset overnight_3080
  python -m pretrain.data.prepare --preset offline_synthetic
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
import random
import time
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Tuple

from tqdm import tqdm

from pretrain.data.decontaminate import Decontaminator, deterministic_doc_bucket
from pretrain.data.shards import BinaryShardWriter
from pretrain.tokenizer.bpe_tokenizer import (
    DEFAULT_VOCAB_SIZE,
    PreTrainTokenizer,
    train_custom_bpe_tokenizer,
)


@dataclass(frozen=True)
class SourceCandidate:
    hf_path: str
    hf_name: Optional[str]
    split: str
    text_field: str
    min_score_field: Optional[str] = None
    min_score_value: Optional[float] = None


@dataclass(frozen=True)
class StratumSpec:
    name: str
    bpb_genre: str  # One of PreTrainBench's 5 genres: science, code, encyclopedia, news, fiction
    stage1_weight: float
    stage2_weight: float
    stage1_candidates: Tuple[SourceCandidate, ...]
    stage2_candidates: Tuple[SourceCandidate, ...]


# All candidates use native Parquet, ungated Hugging Face datasets compatible with datasets 2.x & 3.x+
STRATA_SPECS: Tuple[StratumSpec, ...] = (
    StratumSpec(
        name="general_web_news",
        bpb_genre="news",
        stage1_weight=0.36,
        stage2_weight=0.18,
        stage1_candidates=(
            SourceCandidate("HuggingFaceFW/fineweb", "sample-10BT", "train", "text"),
        ),
        stage2_candidates=(
            SourceCandidate("HuggingFaceFW/fineweb", "sample-10BT", "train", "text", "language_score", 0.94),
            SourceCandidate("HuggingFaceFW/fineweb", "sample-10BT", "train", "text"),
        ),
    ),
    StratumSpec(
        name="edu_web",
        bpb_genre="science",
        stage1_weight=0.22,
        stage2_weight=0.28,
        stage1_candidates=(
            SourceCandidate("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", "text"),
        ),
        stage2_candidates=(
            SourceCandidate("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", "text", "score", 3.5),
            SourceCandidate("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", "text"),
        ),
    ),
    StratumSpec(
        name="code",
        bpb_genre="code",
        stage1_weight=0.12,
        stage2_weight=0.14,
        stage1_candidates=(
            SourceCandidate("HuggingFaceTB/smollm-corpus", "python-edu", "train", "text"),
            SourceCandidate("codeparrot/codeparrot-clean", None, "train", "content"),
        ),
        stage2_candidates=(
            SourceCandidate("HuggingFaceTB/smollm-corpus", "python-edu", "train", "text"),
            SourceCandidate("codeparrot/codeparrot-clean", None, "train", "content"),
        ),
    ),
    StratumSpec(
        name="encyclopedia",
        bpb_genre="encyclopedia",
        stage1_weight=0.10,
        stage2_weight=0.14,
        stage1_candidates=(
            SourceCandidate("wikimedia/wikipedia", "20231101.en", "train", "text"),
        ),
        stage2_candidates=(
            SourceCandidate("wikimedia/wikipedia", "20231101.en", "train", "text"),
        ),
    ),
    StratumSpec(
        name="science_textbooks",
        bpb_genre="science",
        stage1_weight=0.08,
        stage2_weight=0.10,
        stage1_candidates=(
            SourceCandidate("HuggingFaceTB/smollm-corpus", "cosmopedia-v2", "train", "text"),
        ),
        stage2_candidates=(
            SourceCandidate("HuggingFaceTB/smollm-corpus", "cosmopedia-v2", "train", "text"),
        ),
    ),
    StratumSpec(
        name="mathematics",
        bpb_genre="science",
        stage1_weight=0.06,
        stage2_weight=0.10,
        stage1_candidates=(
            SourceCandidate("HuggingFaceTB/finemath", "finemath-3plus", "train", "text"),
            SourceCandidate("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", "text"),
        ),
        stage2_candidates=(
            SourceCandidate("HuggingFaceTB/finemath", "finemath-4plus", "train", "text"),
            SourceCandidate("HuggingFaceTB/finemath", "finemath-3plus", "train", "text"),
        ),
    ),
    StratumSpec(
        name="fiction_books",
        bpb_genre="fiction",
        stage1_weight=0.06,
        stage2_weight=0.06,
        stage1_candidates=(
            SourceCandidate("manu/project_gutenberg", "en", "train", "text"),
            SourceCandidate("emozilla/pg19", None, "train", "text"),
            SourceCandidate("Salesforce/wikitext", "wikitext-103-raw-v1", "train", "text"),
        ),
        stage2_candidates=(
            SourceCandidate("manu/project_gutenberg", "en", "train", "text"),
            SourceCandidate("emozilla/pg19", None, "train", "text"),
            SourceCandidate("Salesforce/wikitext", "wikitext-103-raw-v1", "train", "text"),
        ),
    ),
)

PRESET_CONFIGS: Dict[str, dict] = {
    "offline_synthetic": {
        "stage1_tokens": 500_000,
        "stage2_tokens": 150_000,
        "tokenizer_sample_bytes": 1_500_000,
        "shard_size_tokens": 250_000,
        "val_docs_per_genre": 12,
        "test_docs_per_genre": 12,
        "vocab_size": 4096,
    },
    "smoke": {
        "stage1_tokens": 24_000_000,
        "stage2_tokens": 6_000_000,
        "tokenizer_sample_bytes": 25_000_000,
        "shard_size_tokens": 12_000_000,
        "val_docs_per_genre": 40,
        "test_docs_per_genre": 50,
        "vocab_size": DEFAULT_VOCAB_SIZE,
    },
    "overnight_3080": {
        "stage1_tokens": 700_000_000,
        "stage2_tokens": 180_000_000,
        "tokenizer_sample_bytes": 100_000_000,
        "shard_size_tokens": 100_000_000,
        "val_docs_per_genre": 80,
        "test_docs_per_genre": 100,
        "vocab_size": DEFAULT_VOCAB_SIZE,
    },
    "extended_3080": {
        "stage1_tokens": 2_000_000_000,
        "stage2_tokens": 450_000_000,
        "tokenizer_sample_bytes": 160_000_000,
        "shard_size_tokens": 100_000_000,
        "val_docs_per_genre": 100,
        "test_docs_per_genre": 120,
        "vocab_size": DEFAULT_VOCAB_SIZE,
    },
    "cloud_35b": {
        "stage1_tokens": 28_500_000_000,
        "stage2_tokens": 6_500_000_000,
        "tokenizer_sample_bytes": 275_000_000,
        "shard_size_tokens": 200_000_000,
        "val_docs_per_genre": 120,
        "test_docs_per_genre": 150,
        "vocab_size": DEFAULT_VOCAB_SIZE,
    },
}


def _slice_long_book(text: str, max_chars: int = 32_000) -> Iterator[str]:
    """Split massive multi-megabyte Gutenberg/PG-19 books into clean ~32KB chapter segments."""
    if len(text) <= max_chars:
        yield text
        return
    start = 0
    n = len(text)
    while start < n:
        end = min(n, start + max_chars)
        if end < n:
            nl = text.rfind("\n\n", start + max_chars // 2, end)
            if nl != -1:
                end = nl
        chunk = text[start:end].strip()
        if len(chunk) >= 256:
            yield chunk
        start = end


def _open_hf_stream(candidates: Sequence[SourceCandidate]) -> Iterator[str]:
    from datasets import load_dataset

    errors: List[str] = []
    for cand in candidates:
        try:
            kwargs = {"split": cand.split, "streaming": True}
            if cand.hf_name is not None:
                ds = load_dataset(cand.hf_path, cand.hf_name, **kwargs)
            else:
                ds = load_dataset(cand.hf_path, **kwargs)

            iterator = iter(ds)
            first = next(iterator)
            if cand.text_field not in first:
                raise KeyError(f"Field '{cand.text_field}' missing from {cand.hf_path}")

            def _gen(first_row: dict, it: Iterator[dict], c: SourceCandidate) -> Iterator[str]:
                for row in _chain_first(first_row, it):
                    if c.min_score_field and c.min_score_value is not None:
                        val = row.get(c.min_score_field)
                        if val is not None and float(val) < c.min_score_value:
                            continue
                    txt = row.get(c.text_field, "")
                    if isinstance(txt, str) and len(txt) >= 100:
                        for piece in _slice_long_book(txt):
                            yield piece

            return _gen(first, iterator, cand)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{cand.hf_path} ({cand.hf_name}): {exc}")
            continue
    raise RuntimeError("All dataset candidates failed for stratum:\n  " + "\n  ".join(errors))


def _chain_first(first_item: dict, rest: Iterator[dict]) -> Iterator[dict]:
    yield first_item
    yield from rest


def _synthetic_genre_stream(genre: str, seed: int) -> Iterator[str]:
    """Deterministic offline text generator with unique per-document phrasing (no shared 13-gram boilerplate)."""
    rng = random.Random(seed)
    pools: Dict[str, Tuple[str, ...]] = {
        "science": (
            "photon", "entropy", "lattice", "momentum", "hamiltonian", "boltzmann", "wavelength",
            "isotope", "catalyst", "equilibrium", "spectrum", "amplitude", "gradient", "tensor",
            "fermion", "boson", "diffusion", "viscosity", "dielectric", "resonance", "orbital",
            "kinematics", "thermodynamics", "flux", "quanta", "diffraction", "plasma", "superconductor",
        ),
        "code": (
            "buffer", "cursor", "offset", "stride", "tensor", "matrix", "kernel", "thread",
            "socket", "packet", "schema", "vector", "bucket", "hash", "pointer", "iterator",
            "closure", "future", "channel", "mutex", "atomic", "queue", "stack", "graph",
        ),
        "encyclopedia": (
            "archipelago", "observatory", "estuary", "cathedral", "chronicle", "parliament",
            "aqueduct", "manuscript", "expedition", "peninsula", "dynasty", "conservatory",
            "treaty", "meridian", "citadel", "foundry", "province", "harbor", "monastery", "guild",
        ),
        "news": (
            "grid", "substation", "forecast", "freight", "corridor", "export", "council",
            "treasury", "harvest", "turbine", "reservoir", "transit", "summit", "index",
            "manufacturing", "logistics", "bandwidth", "satellite", "refinery", "terminal",
        ),
        "fiction": (
            "lantern", "cobblestone", "compass", "harbor", "twilight", "carriage", "clockwork",
            "staircase", "parchment", "velvet", "thunder", "horizon", "lighthouse", "orchard",
            "chimney", "corridor", "footstep", "anchor", "mist", "windowpane", "journal",
        ),
    }
    words = pools[genre]
    counter = 0
    while True:
        counter += 1
        sents: List[str] = []
        for s_idx in range(6):
            picked = [words[(rng.randint(0, 99999) + counter + j) % len(words)] for j in range(9)]
            num = 100 + ((counter * 37 + s_idx * 13) % 8900)
            if genre == "code":
                sents.append(f"def fn_{counter}_{s_idx}({picked[0]}, {picked[1]}):\n    return ({picked[0]} + {num}) * {picked[2]}_{picked[3]}")
            else:
                sents.append(
                    f"Record {counter}-{s_idx}: {' '.join(picked[:5])} measured {num} units near {' '.join(picked[5:])}."
                )
        yield "\n".join(sents)


def index_benchmark_eval_sets(decontam: Decontaminator, offline: bool = False) -> Dict[str, int]:
    """Download and index official benchmark test/val splits into Decontaminator."""
    counts: Dict[str, int] = {}
    if offline:
        synthetic_bench = [
            "Held-out benchmark secret sentence: The emerald lighthouse of Cape Vesper flashed seven times before midnight."
        ]
        decontam.add_eval_texts(synthetic_bench)
        counts["offline_probe"] = len(synthetic_bench)
        return counts

    from datasets import load_dataset

    eval_specs = [
        ("wikitext2_test", "Salesforce/wikitext", "wikitext-2-raw-v1", "test", ("text",)),
        ("wikitext103_test", "Salesforce/wikitext", "wikitext-103-raw-v1", "test", ("text",)),
        ("lambada_test", "EleutherAI/lambada_openai", "default", "test", ("text",)),
        ("hellaswag_val", "Rowan/hellaswag", None, "validation", ("ctx",)),
        ("arc_easy_test", "allenai/ai2_arc", "ARC-Easy", "test", ("question",)),
        ("arc_challenge_test", "allenai/ai2_arc", "ARC-Challenge", "test", ("question",)),
        ("winogrande_val", "allenai/winogrande", "winogrande_xl", "validation", ("sentence",)),
        ("sciq_test", "allenai/sciq", None, "test", ("question", "support")),
    ]

    print("[Decontam] Indexing benchmark test/validation sets for 13-gram & 50-byte decontamination...")
    for label, path, name, split, fields in eval_specs:
        try:
            ds = load_dataset(path, name, split=split) if name else load_dataset(path, split=split)
            texts: List[str] = []
            for row in ds:
                parts = [str(row.get(f, "")) for f in fields if row.get(f)]
                joined = " ".join(parts).strip()
                if len(joined) >= 32:
                    texts.append(joined)
            decontam.add_eval_texts(texts)
            counts[label] = len(texts)
            print(f"  + Indexed {label}: {len(texts):,} items")
        except Exception as exc:  # noqa: BLE001
            print(f"  ! Warning: could not pre-index {label} ({exc}); continuing.")

    return counts


def prepare_dataset(
    preset: str = "smoke",
    data_dir: str | Path = "data",
    tokenizer_type: str = "custom_bpe_49k",
    stage1_tokens_override: Optional[int] = None,
    stage2_tokens_override: Optional[int] = None,
    seed: int = 1337,
) -> dict:
    if preset not in PRESET_CONFIGS:
        raise ValueError(f"Unknown preset '{preset}'. Choose from {list(PRESET_CONFIGS)}.")

    cfg = dict(PRESET_CONFIGS[preset])
    if stage1_tokens_override is not None:
        cfg["stage1_tokens"] = stage1_tokens_override
    if stage2_tokens_override is not None:
        cfg["stage2_tokens"] = stage2_tokens_override

    offline = preset == "offline_synthetic"
    root = Path(data_dir)
    shards_dir = root / "shards"
    eval_dir = root / "eval"
    tok_dir = root / "tokenizer"
    shards_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    decontam = Decontaminator(ngram_size=13, byte_chunk_size=50, min_chars=80)
    indexed_benchmarks = index_benchmark_eval_sets(decontam, offline=offline)

    # Open Stage 1 streams across all 7 strata
    print(f"\n[Streams] Opening {'offline synthetic' if offline else 'Hugging Face Parquet'} streams...")
    stage1_streams: Dict[str, Iterator[str]] = {}
    for idx, spec in enumerate(STRATA_SPECS):
        if offline:
            stage1_streams[spec.name] = _synthetic_genre_stream(spec.bpb_genre, seed + idx * 101)
        else:
            stage1_streams[spec.name] = _open_hf_stream(spec.stage1_candidates)
            print(f"  + Ready: {spec.name:18s} -> genre={spec.bpb_genre:12s} (w1={spec.stage1_weight:.2f}, w2={spec.stage2_weight:.2f})")

    # Collect held-out 5-genre validation/test docs (buckets 0 & 1) + tokenizer training sample (buckets >= 2)
    genres = ("science", "code", "encyclopedia", "news", "fiction")
    val_docs: Dict[str, List[dict]] = {g: [] for g in genres}
    test_docs: Dict[str, List[dict]] = {g: [] for g in genres}
    val_target = cfg["val_docs_per_genre"]
    test_target = cfg["test_docs_per_genre"]

    tokenizer_sample: List[str] = []
    buffered_train_docs: List[Tuple[str, str]] = []  # (stratum_name, text)
    sample_bytes = 0
    target_sample_bytes = cfg["tokenizer_sample_bytes"]

    print(f"\n[Phase 1/3] Collecting held-out 5-genre BPB splits & {target_sample_bytes / 1e6:.1f} MB tokenizer sample...")
    rng = random.Random(seed)
    weights_s1 = [s.stage1_weight for s in STRATA_SPECS]

    while sample_bytes < target_sample_bytes or any(
        len(val_docs[g]) < val_target or len(test_docs[g]) < test_target for g in genres
    ):
        # Prioritize under-filled eval genres when tokenizer sample is already full
        underfilled = [
            s for s in STRATA_SPECS
            if len(val_docs[s.bpb_genre]) < val_target or len(test_docs[s.bpb_genre]) < test_target
        ]
        if sample_bytes >= target_sample_bytes and underfilled:
            spec = rng.choice(underfilled)
        else:
            spec = rng.choices(STRATA_SPECS, weights=weights_s1, k=1)[0]

        try:
            doc = next(stage1_streams[spec.name])
        except StopIteration:
            if offline:
                stage1_streams[spec.name] = _synthetic_genre_stream(spec.bpb_genre, seed + 999)
            else:
                stage1_streams[spec.name] = _open_hf_stream(spec.stage1_candidates)
            doc = next(stage1_streams[spec.name])

        # In offline synthetic mode, route every ~8th doc to val/test deterministically
        bucket = deterministic_doc_bucket(doc, num_buckets=16 if offline else 64)
        genre = spec.bpb_genre
        if bucket == 0:
            if len(val_docs[genre]) < val_target and len(doc.strip()) >= 120:
                val_docs[genre].append({"genre": genre, "source": spec.name, "text": doc[:18_000]})
            continue
        if bucket == 1:
            if len(test_docs[genre]) < test_target and len(doc.strip()) >= 120:
                test_docs[genre].append({"genre": genre, "source": spec.name, "text": doc[:18_000]})
            continue

        if sample_bytes < target_sample_bytes and decontam.accept_training_doc(doc):
            tokenizer_sample.append(doc)
            buffered_train_docs.append((spec.name, doc))
            sample_bytes += len(doc.encode("utf-8", errors="ignore"))

    # Save reserved 5-genre validation and test JSONL files AND index test docs into decontaminator!
    val_jsonl = eval_dir / "bpb_5genre_val.jsonl"
    test_jsonl = eval_dir / "bpb_5genre_test.jsonl"
    with val_jsonl.open("w", encoding="utf-8") as fv:
        for g in genres:
            for item in val_docs[g]:
                fv.write(json.dumps(item, ensure_ascii=False) + "\n")
    with test_jsonl.open("w", encoding="utf-8") as ft:
        for g in genres:
            for item in test_docs[g]:
                ft.write(json.dumps(item, ensure_ascii=False) + "\n")

    decontam.add_eval_texts([item["text"] for g in genres for item in test_docs[g]])
    # Re-filter Phase-1 buffered candidate docs against the newly indexed held-out 5-genre test docs
    decontam_post_test = Decontaminator(ngram_size=13, byte_chunk_size=50, min_chars=80)
    decontam_post_test.add_eval_texts([item["text"] for g in genres for item in test_docs[g]])
    buffered_train_docs = [
        (s_name, doc)
        for s_name, doc in buffered_train_docs
        if decontam_post_test.accept_training_doc(doc)
    ]
    print(
        f"  + Saved held-out 5-genre splits: "
        f"val={sum(len(v) for v in val_docs.values())} docs, "
        f"test={sum(len(v) for v in test_docs.values())} docs."
    )

    # Build or load tokenizer
    if tokenizer_type == "gpt2":
        print("\n[Phase 2/3] Loading GPT-2 reference BPE tokenizer...")
        tokenizer = PreTrainTokenizer.from_pretrained("gpt2")
        tokenizer.save_pretrained(tok_dir)
    elif (tok_dir / "tokenizer.json").exists() and not offline:
        print(f"\n[Phase 2/3] Reusing existing trained tokenizer at {tok_dir}...")
        tokenizer = PreTrainTokenizer.from_pretrained(tok_dir)
        tokenizer.verify_lossless()
    else:
        print(f"\n[Phase 2/3] Training lossless {cfg['vocab_size']:,}-vocab digit-split Byte-Level BPE tokenizer...")
        tokenizer = train_custom_bpe_tokenizer(
            texts=tokenizer_sample,
            output_dir=tok_dir,
            vocab_size=cfg["vocab_size"],
        )

    # Measure empirical compression (UTF-8 bytes / token) across the 5 held-out validation genres
    genre_bpt: Dict[str, float] = {}
    for g in genres:
        g_bytes = sum(len(x["text"].encode("utf-8")) for x in val_docs[g])
        g_toks = sum(len(tokenizer.encode(x["text"], prepend_bos=True)) for x in val_docs[g])
        genre_bpt[g] = round(g_bytes / max(1, g_toks), 4)
    print(f"  + Verified lossless UTF-8 BPE (vocab={tokenizer.vocab_size:,}, bytes/tok={genre_bpt})")

    # Helper to populate shards for a stage
    def _build_stage_shards(
        stage_label: str,
        prefix: str,
        target_tokens: int,
        weights: Sequence[float],
        streams: Dict[str, Iterator[str]],
        candidates_attr: str,
        seed_docs: Sequence[Tuple[str, str]] = (),
    ) -> Tuple[List[str], Dict[str, int]]:
        writer = BinaryShardWriter(
            output_dir=shards_dir,
            prefix=prefix,
            vocab_size=tokenizer.vocab_size,
            bos_token_id=tokenizer.bos_token_id,
            shard_size_tokens=cfg["shard_size_tokens"],
            pack_size=2048,
            seed=seed + (1 if stage_label == "stage1" else 2),
        )
        stratum_tokens: Dict[str, int] = {s.name: 0 for s in STRATA_SPECS}
        pbar = tqdm(total=target_tokens, unit="tok", unit_scale=True, desc=f"[Phase 3/3] {stage_label}")

        batch_docs: List[Tuple[str, str]] = []

        def _flush_doc_batch() -> None:
            if not batch_docs:
                return
            names = [b[0] for b in batch_docs]
            texts = [b[1] for b in batch_docs]
            encoded_list = tokenizer.encode_batch(texts, prepend_bos=True)
            for s_name, ids in zip(names, encoded_list):
                if writer.total_tokens_written + writer._buffered_tokens >= target_tokens:
                    break
                writer.add_document_tokens(ids)
                stratum_tokens[s_name] += len(ids)
                pbar.update(len(ids))
            batch_docs.clear()

        for s_name, doc in seed_docs:
            if writer.total_tokens_written + writer._buffered_tokens >= target_tokens:
                break
            batch_docs.append((s_name, doc))
            if len(batch_docs) >= 64:
                _flush_doc_batch()
        _flush_doc_batch()

        bucket_mod = 16 if offline else 64
        while writer.total_tokens_written + writer._buffered_tokens < target_tokens:
            spec = rng.choices(STRATA_SPECS, weights=weights, k=1)[0]
            try:
                doc = next(streams[spec.name])
            except StopIteration:
                cands = getattr(spec, candidates_attr)
                streams[spec.name] = (
                    _synthetic_genre_stream(spec.bpb_genre, seed + 777)
                    if offline
                    else _open_hf_stream(cands)
                )
                doc = next(streams[spec.name])

            if deterministic_doc_bucket(doc, num_buckets=bucket_mod) in (0, 1):
                continue
            if not decontam.accept_training_doc(doc):
                continue

            batch_docs.append((spec.name, doc))
            if len(batch_docs) >= 64:
                _flush_doc_batch()

        _flush_doc_batch()
        paths = [str(p) for p in writer.close()]
        pbar.close()
        return paths, stratum_tokens

    # Clear existing shards for clean preset build
    for old_bin in shards_dir.glob("*.bin"):
        old_bin.unlink()

    s1_paths, s1_counts = _build_stage_shards(
        stage_label="Stage-1 Base",
        prefix="stage1_train",
        target_tokens=cfg["stage1_tokens"],
        weights=[s.stage1_weight for s in STRATA_SPECS],
        streams=stage1_streams,
        candidates_attr="stage1_candidates",
        seed_docs=buffered_train_docs,
    )
    buffered_train_docs.clear()
    tokenizer_sample.clear()

    stage2_streams: Dict[str, Iterator[str]] = {}
    for idx, spec in enumerate(STRATA_SPECS):
        if offline:
            stage2_streams[spec.name] = _synthetic_genre_stream(spec.bpb_genre, seed + 5000 + idx)
        else:
            stage2_streams[spec.name] = _open_hf_stream(spec.stage2_candidates)

    s2_paths, s2_counts = _build_stage_shards(
        stage_label="Stage-2 Cooldown",
        prefix="stage2_cooldown",
        target_tokens=cfg["stage2_tokens"],
        weights=[s.stage2_weight for s in STRATA_SPECS],
        streams=stage2_streams,
        candidates_attr="stage2_candidates",
    )

    decontam.save_report(shards_dir / "decontamination_report.json")
    manifest = {
        "preset": preset,
        "tokenizer_dir": str(tok_dir),
        "vocab_size": tokenizer.vocab_size,
        "padded_vocab_size": tokenizer.padded_vocab_size,
        "bos_token_id": tokenizer.bos_token_id,
        "bytes_per_token_by_genre": genre_bpt,
        "stage1_shards": s1_paths,
        "stage2_shards": s2_paths,
        "stage1_stratum_tokens": s1_counts,
        "stage2_stratum_tokens": s2_counts,
        "indexed_benchmarks": indexed_benchmarks,
        "decontamination": decontam.stats.to_dict(),
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    manifest_path = shards_dir / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\n[Done] Data preparation complete in {manifest['elapsed_seconds']:.1f}s -> {manifest_path}")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare decontaminated multi-genre binary shards.")
    parser.add_argument("--preset", type=str, default="overnight_3080", choices=list(PRESET_CONFIGS))
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--tokenizer", type=str, default="custom_bpe_49k", choices=["custom_bpe_49k", "gpt2"])
    parser.add_argument("--stage1-tokens", type=int, default=None)
    parser.add_argument("--stage2-tokens", type=int, default=None)
    parser.add_argument("--seed", type=int, default=1337)
    args = parser.parse_args()

    prepare_dataset(
        preset=args.preset,
        data_dir=args.data_dir,
        tokenizer_type=args.tokenizer,
        stage1_tokens_override=args.stage1_tokens,
        stage2_tokens_override=args.stage2_tokens,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
