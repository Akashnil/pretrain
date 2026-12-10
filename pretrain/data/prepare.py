"""End-to-end open dataset streaming, benchmark decontamination, 49k BPE training, and sharding.

Engineered for flaky home/cloud networks and unauthenticated Hugging Face Hub limits:
- Opens ONLY ONE HTTP Parquet stream at a time (preventing concurrent socket `[WinError 10054]`
  and idle-socket disconnects on unauthenticated HF Hub connections).
- Wraps both stream initialization and per-row iteration in exponential-backoff auto-reconnect
  logic (`1s..30s`, up to 6 retries per transient disconnect) with multi-dataset fallback candidates.
- Stripes tokenized documents across `K` disk shard buckets so every `.bin` shard contains an
  exact proportional blend of all 7 strata, followed by global 2048-token pack permutation.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "30")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")

import numpy as np
from tqdm import tqdm

from pretrain.data.decontaminate import Decontaminator, deterministic_doc_bucket
from pretrain.data.shards import HEADER_BYTES, SHARD_MAGIC, SHARD_VERSION, _HEADER_STRUCT, permute_token_packs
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


STRATA_SPECS: Tuple[StratumSpec, ...] = (
    StratumSpec(
        name="general_web_news",
        bpb_genre="news",
        stage1_weight=0.36,
        stage2_weight=0.18,
        stage1_candidates=(
            SourceCandidate("HuggingFaceFW/fineweb", "sample-10BT", "train", "text"),
            SourceCandidate("Salesforce/wikitext", "wikitext-103-raw-v1", "train", "text"),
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
            SourceCandidate("HuggingFaceTB/smollm-corpus", "cosmopedia-v2", "train", "text"),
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
            SourceCandidate("Salesforce/wikitext", "wikitext-103-raw-v1", "train", "text"),
        ),
        stage2_candidates=(
            SourceCandidate("wikimedia/wikipedia", "20231101.en", "train", "text"),
            SourceCandidate("Salesforce/wikitext", "wikitext-103-raw-v1", "train", "text"),
        ),
    ),
    StratumSpec(
        name="science_textbooks",
        bpb_genre="science",
        stage1_weight=0.08,
        stage2_weight=0.10,
        stage1_candidates=(
            SourceCandidate("HuggingFaceTB/smollm-corpus", "cosmopedia-v2", "train", "text"),
            SourceCandidate("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", "text"),
        ),
        stage2_candidates=(
            SourceCandidate("HuggingFaceTB/smollm-corpus", "cosmopedia-v2", "train", "text"),
            SourceCandidate("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", "text"),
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
            SourceCandidate("manu/project_gutenberg", None, "en", "text"),
            SourceCandidate("emozilla/pg19", None, "train", "text"),
            SourceCandidate("Salesforce/wikitext", "wikitext-103-raw-v1", "train", "text"),
        ),
        stage2_candidates=(
            SourceCandidate("manu/project_gutenberg", None, "en", "text"),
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


def _resilient_hf_doc_stream(
    candidates: Sequence[SourceCandidate],
    skip_raw_rows: int = 0,
    max_retries_per_cand: int = 6,
) -> Iterator[str]:
    """Single-connection resilient Hugging Face Parquet stream with exponential backoff reconnects."""
    from datasets import load_dataset

    errors: List[str] = []
    for cand in candidates:
        raw_rows_seen = skip_raw_rows
        consec_failures = 0

        while consec_failures < max_retries_per_cand:
            try:
                kwargs = {"split": cand.split, "streaming": True}
                ds = (
                    load_dataset(cand.hf_path, cand.hf_name, **kwargs)
                    if cand.hf_name is not None
                    else load_dataset(cand.hf_path, **kwargs)
                )
                if raw_rows_seen > 0:
                    ds = ds.skip(raw_rows_seen)

                iterator = iter(ds)
                first = next(iterator)
                if cand.text_field not in first:
                    raise KeyError(f"Field '{cand.text_field}' missing from {cand.hf_path}")

                # Connection succeeded — reset consecutive failure counter
                consec_failures = 0

                for row in _chain_first(first, iterator):
                    raw_rows_seen += 1
                    if cand.min_score_field and cand.min_score_value is not None:
                        val = row.get(cand.min_score_field)
                        if val is not None and float(val) < cand.min_score_value:
                            continue
                    txt = row.get(cand.text_field, "")
                    if isinstance(txt, str) and len(txt) >= 100:
                        for piece in _slice_long_book(txt):
                            yield piece

                # Underlying dataset reached natural EOF; wrap around cleanly if more tokens needed
                raw_rows_seen = 0
            except StopIteration:
                raw_rows_seen = 0
                continue
            except (KeyError, ValueError) as exc:
                errors.append(f"{cand.hf_path} ({cand.hf_name}): {exc}")
                break
            except Exception as exc:  # noqa: BLE001
                consec_failures += 1
                wait_s = min(30.0, 1.5 * (2 ** (consec_failures - 1)))
                print(
                    f"  ! [Network Retry {consec_failures}/{max_retries_per_cand}] "
                    f"{cand.hf_path}: {type(exc).__name__} ({exc}). Reconnecting in {wait_s:.1f}s...",
                    flush=True,
                )
                time.sleep(wait_s)

        errors.append(f"{cand.hf_path} ({cand.hf_name}): exhausted {max_retries_per_cand} retries")

    raise RuntimeError("All dataset candidates failed for stratum:\n  " + "\n  ".join(errors))


# Keep backwards-compatible alias for external callers
_open_hf_stream = _resilient_hf_doc_stream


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
                sents.append(
                    f"def fn_{counter}_{s_idx}({picked[0]}, {picked[1]}):\n"
                    f"    return ({picked[0]} + {num}) * {picked[2]}_{picked[3]}"
                )
            else:
                sents.append(
                    f"Record {counter}-{s_idx}: {' '.join(picked[:5])} measured {num} units near {' '.join(picked[5:])}."
                )
        yield "\n".join(sents)


def _load_eval_dataset_with_retry(path: str, name: Optional[str], split: str, retries: int = 4):
    from datasets import load_dataset

    last_err: Optional[Exception] = None
    for attempt in range(1, retries + 1):
        try:
            return load_dataset(path, name, split=split) if name else load_dataset(path, split=split)
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            wait_s = min(20.0, 1.5 * (2 ** (attempt - 1)))
            print(f"  ! Retry {attempt}/{retries} for {path} ({exc}) in {wait_s:.1f}s...", flush=True)
            time.sleep(wait_s)
    raise RuntimeError(f"Could not load {path}: {last_err}")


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

    print("[Decontam] Indexing benchmark test/validation sets for 13-gram & 50-byte decontamination...", flush=True)
    for label, path, name, split, fields in eval_specs:
        try:
            ds = _load_eval_dataset_with_retry(path, name, split=split)
            texts: List[str] = []
            for row in ds:
                parts = [str(row.get(f, "")) for f in fields if row.get(f)]
                joined = " ".join(parts).strip()
                if len(joined) >= 32:
                    texts.append(joined)
            decontam.add_eval_texts(texts)
            counts[label] = len(texts)
            print(f"  + Indexed {label}: {len(texts):,} items", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"  ! Warning: could not pre-index {label} ({exc}); continuing.", flush=True)

    return counts


class StripedDiskShardBuilder:
    """Stripes tokenized documents across `num_shards` disk bucket files (<80 MB RAM at any scale)
    so sequential single-connection stratum downloads still produce globally interleaved multi-genre shards.
    """

    def __init__(
        self,
        output_dir: Path,
        prefix: str,
        vocab_size: int,
        bos_token_id: int,
        target_tokens: int,
        shard_size_tokens: int,
        pack_size: int = 2048,
        seed: int = 1337,
    ) -> None:
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.prefix = prefix
        self.vocab_size = vocab_size
        self.bos_token_id = bos_token_id
        self.pack_size = pack_size
        self.rng = np.random.default_rng(seed)

        self.num_shards = max(1, int(math.ceil(target_tokens / max(1, shard_size_tokens))))
        self.tmp_paths = [output_dir / f"._{prefix}_bucket_{i:04d}.raw" for i in range(self.num_shards)]
        self.handles = [p.open("wb") for p in self.tmp_paths]
        self.bucket_docs = [0] * self.num_shards
        self.bucket_tokens = [0] * self.num_shards
        self._cursor = 0
        self.total_tokens = 0

    def add_document(self, token_ids: Sequence[int]) -> None:
        if not token_ids:
            return
        arr = np.asarray(token_ids, dtype="<u2")
        b_idx = self._cursor % self.num_shards
        self._cursor += 1
        self.handles[b_idx].write(arr.tobytes())
        self.bucket_docs[b_idx] += 1
        self.bucket_tokens[b_idx] += len(arr)
        self.total_tokens += len(arr)

    def finalize(self) -> List[str]:
        for h in self.handles:
            h.close()

        written: List[str] = []
        shard_idx = 0
        for b_idx, tmp_p in enumerate(self.tmp_paths):
            if not tmp_p.exists() or self.bucket_tokens[b_idx] == 0:
                tmp_p.unlink(missing_ok=True)
                continue
            raw_tokens = np.fromfile(str(tmp_p), dtype="<u2")
            tmp_p.unlink(missing_ok=True)

            permuted = permute_token_packs(raw_tokens, self.pack_size, self.rng)
            permuted = np.ascontiguousarray(permuted, dtype="<u2")

            out_path = self.output_dir / f"{self.prefix}_{shard_idx:05d}.bin"
            header_buf = bytearray(HEADER_BYTES)
            _HEADER_STRUCT.pack_into(
                header_buf,
                0,
                SHARD_MAGIC,
                SHARD_VERSION,
                self.vocab_size,
                self.bos_token_id,
                len(permuted),
                max(1, self.bucket_docs[b_idx]),
            )
            with out_path.open("wb") as fout:
                fout.write(header_buf)
                fout.write(permuted.tobytes())
            written.append(str(out_path))
            shard_idx += 1

        return written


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

    genres = ("science", "code", "encyclopedia", "news", "fiction")
    val_docs: Dict[str, List[dict]] = {g: [] for g in genres}
    test_docs: Dict[str, List[dict]] = {g: [] for g in genres}
    val_target = cfg["val_docs_per_genre"]
    test_target = cfg["test_docs_per_genre"]

    tokenizer_sample: List[str] = []
    buffered_by_stratum: Dict[str, List[str]] = {s.name: [] for s in STRATA_SPECS}
    target_sample_bytes = cfg["tokenizer_sample_bytes"]
    bucket_mod = 16 if offline else 64

    # Phase 1: Sequentially sample ONE stratum at a time (1 clean HTTP connection, 0 concurrent socket bursts!)
    print(
        f"\n[Phase 1/3] Collecting held-out 5-genre BPB splits & "
        f"{target_sample_bytes / 1e6:.1f} MB stratified tokenizer sample (sequential single-stream mode)...",
        flush=True,
    )
    for idx, spec in enumerate(STRATA_SPECS):
        stratum_byte_quota = int(target_sample_bytes * spec.stage1_weight)
        stratum_bytes = 0
        genre = spec.bpb_genre
        # Count how many strata feed this genre so eval collection shares cleanly
        stream = (
            _synthetic_genre_stream(genre, seed + idx * 101)
            if offline
            else _resilient_hf_doc_stream(spec.stage1_candidates)
        )

        while stratum_bytes < stratum_byte_quota or (
            len(val_docs[genre]) < val_target or len(test_docs[genre]) < test_target
        ):
            doc = next(stream)
            bkt = deterministic_doc_bucket(doc, num_buckets=bucket_mod)
            if bkt == 0:
                if len(val_docs[genre]) < val_target and len(doc.strip()) >= 120:
                    val_docs[genre].append({"genre": genre, "source": spec.name, "text": doc[:18_000]})
                continue
            if bkt == 1:
                if len(test_docs[genre]) < test_target and len(doc.strip()) >= 120:
                    test_docs[genre].append({"genre": genre, "source": spec.name, "text": doc[:18_000]})
                continue

            if stratum_bytes < stratum_byte_quota and decontam.accept_training_doc(doc):
                tokenizer_sample.append(doc)
                buffered_by_stratum[spec.name].append(doc)
                stratum_bytes += len(doc.encode("utf-8", errors="ignore"))

        del stream
        print(
            f"  + Sampled {spec.name:18s} ({genre:12s}): {stratum_bytes / 1e6:5.1f} MB train sample | "
            f"val[{genre}]={len(val_docs[genre])}, test[{genre}]={len(test_docs[genre])}",
            flush=True,
        )
        if not offline:
            time.sleep(0.4)

    val_jsonl = eval_dir / "bpb_5genre_val.jsonl"
    test_jsonl = eval_dir / "bpb_5genre_test.jsonl"
    with val_jsonl.open("w", encoding="utf-8") as fv:
        for g in genres:
            for item in val_docs[g]:
                fv.write(json.dumps(item, ensure_ascii=True) + "\n")
    with test_jsonl.open("w", encoding="utf-8") as ft:
        for g in genres:
            for item in test_docs[g]:
                ft.write(json.dumps(item, ensure_ascii=True) + "\n")

    test_texts = [item["text"] for g in genres for item in test_docs[g]]
    decontam.add_eval_texts(test_texts)
    decontam_post_test = Decontaminator(ngram_size=13, byte_chunk_size=50, min_chars=80)
    decontam_post_test.add_eval_texts(test_texts)
    for s_name in buffered_by_stratum:
        buffered_by_stratum[s_name] = [
            d for d in buffered_by_stratum[s_name] if decontam_post_test.accept_training_doc(d)
        ]

    print(
        f"  + Saved held-out 5-genre splits: "
        f"val={sum(len(v) for v in val_docs.values())} docs, "
        f"test={sum(len(v) for v in test_docs.values())} docs.",
        flush=True,
    )

    # Phase 2: Build or load tokenizer
    if tokenizer_type == "gpt2":
        print("\n[Phase 2/3] Loading GPT-2 reference BPE tokenizer...", flush=True)
        tokenizer = PreTrainTokenizer.from_pretrained("gpt2")
        tokenizer.save_pretrained(tok_dir)
    elif (tok_dir / "tokenizer.json").exists() and not offline:
        print(f"\n[Phase 2/3] Reusing existing trained tokenizer at {tok_dir}...", flush=True)
        tokenizer = PreTrainTokenizer.from_pretrained(tok_dir)
        tokenizer.verify_lossless()
    else:
        print(
            f"\n[Phase 2/3] Training lossless {cfg['vocab_size']:,}-vocab digit-split Byte-Level BPE tokenizer...",
            flush=True,
        )
        rng_tok = random.Random(seed)
        rng_tok.shuffle(tokenizer_sample)
        tokenizer = train_custom_bpe_tokenizer(
            texts=tokenizer_sample,
            output_dir=tok_dir,
            vocab_size=cfg["vocab_size"],
        )
    tokenizer_sample.clear()

    genre_bpt: Dict[str, float] = {}
    for g in genres:
        g_bytes = sum(len(x["text"].encode("utf-8")) for x in val_docs[g])
        g_toks = sum(len(tokenizer.encode(x["text"], prepend_bos=True)) for x in val_docs[g])
        genre_bpt[g] = round(g_bytes / max(1, g_toks), 4)
    print(f"  + Verified lossless UTF-8 BPE (vocab={tokenizer.vocab_size:,}, bytes/tok={genre_bpt})", flush=True)

    # Clear existing shards & leftover temp buckets
    for old_f in list(shards_dir.glob("*.bin")) + list(shards_dir.glob(".*.raw")):
        old_f.unlink(missing_ok=True)

    # Phase 3: Sequential single-connection harvesting into striped disk shard buckets
    def _build_stage_sequential(
        stage_label: str,
        prefix: str,
        target_tokens: int,
        weight_attr: str,
        candidates_attr: str,
        seed_offset: int,
        seed_buffers: Optional[Dict[str, List[str]]] = None,
    ) -> Tuple[List[str], Dict[str, int]]:
        builder = StripedDiskShardBuilder(
            output_dir=shards_dir,
            prefix=prefix,
            vocab_size=tokenizer.vocab_size,
            bos_token_id=tokenizer.bos_token_id,
            target_tokens=target_tokens,
            shard_size_tokens=cfg["shard_size_tokens"],
            pack_size=2048,
            seed=seed + seed_offset,
        )
        stratum_tokens: Dict[str, int] = {s.name: 0 for s in STRATA_SPECS}
        pbar = tqdm(total=target_tokens, unit="tok", unit_scale=True, desc=f"[Phase 3/3] {stage_label}")

        for idx, spec in enumerate(STRATA_SPECS):
            weight = float(getattr(spec, weight_attr))
            quota = int(round(target_tokens * weight))
            if idx == len(STRATA_SPECS) - 1:
                quota = max(quota, target_tokens - builder.total_tokens)

            s_toks = 0
            batch: List[str] = []

            def _flush_batch() -> None:
                nonlocal s_toks
                if not batch:
                    return
                for ids in tokenizer.encode_batch(batch, prepend_bos=True):
                    if s_toks >= quota:
                        break
                    builder.add_document(ids)
                    s_toks += len(ids)
                    stratum_tokens[spec.name] += len(ids)
                    pbar.update(len(ids))
                batch.clear()

            if seed_buffers and seed_buffers.get(spec.name):
                for d in seed_buffers[spec.name]:
                    if s_toks >= quota:
                        break
                    batch.append(d)
                    if len(batch) >= 64:
                        _flush_batch()
                _flush_batch()
                seed_buffers[spec.name].clear()

            if s_toks < quota:
                cands = getattr(spec, candidates_attr)
                stream = (
                    _synthetic_genre_stream(spec.bpb_genre, seed + seed_offset * 1000 + idx)
                    if offline
                    else _resilient_hf_doc_stream(cands, skip_raw_rows=len(val_docs[spec.bpb_genre]) * 4)
                )
                while s_toks < quota:
                    doc = next(stream)
                    if deterministic_doc_bucket(doc, num_buckets=bucket_mod) in (0, 1):
                        continue
                    if not decontam.accept_training_doc(doc):
                        continue
                    batch.append(doc)
                    if len(batch) >= 64:
                        _flush_batch()
                _flush_batch()
                del stream
                if not offline:
                    time.sleep(0.4)

        pbar.close()
        paths = builder.finalize()
        return paths, stratum_tokens

    s1_paths, s1_counts = _build_stage_sequential(
        stage_label="Stage-1 Base",
        prefix="stage1_train",
        target_tokens=cfg["stage1_tokens"],
        weight_attr="stage1_weight",
        candidates_attr="stage1_candidates",
        seed_offset=1,
        seed_buffers=buffered_by_stratum,
    )
    buffered_by_stratum.clear()

    s2_paths, s2_counts = _build_stage_sequential(
        stage_label="Stage-2 Cooldown",
        prefix="stage2_cooldown",
        target_tokens=cfg["stage2_tokens"],
        weight_attr="stage2_weight",
        candidates_attr="stage2_candidates",
        seed_offset=2,
        seed_buffers=None,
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
    print(f"\n[Done] Data preparation complete in {manifest['elapsed_seconds']:.1f}s -> {manifest_path}", flush=True)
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
