"""Dual 13-gram & 50-byte decontamination filter + exact document deduplication.

Prevents benchmark leakage under both:
1. Classic GPT-2 / GPT-3 / Llama 13-gram normalized word overlap rules.
2. PreTrainBench's 50-byte UTF-8 chunk overlap auditor.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import re
from typing import Iterable, Set

_WORD_RE = re.compile(r"[a-z0-9]+")
_NONSPACE_RE = re.compile(rb"\S+")


def _hash64(data: bytes) -> int:
    return int.from_bytes(hashlib.blake2b(data, digest_size=8).digest(), "little")


def deterministic_doc_bucket(text: str, num_buckets: int = 128) -> int:
    """Assign a document deterministically to `0..num_buckets-1` (Astra 1121-001205-9804 pattern).

    Bucket 0 -> internal validation split
    Bucket 1 -> internal held-out test split
    Buckets 2..127 -> candidate training documents
    """
    normalized = text.strip().encode("utf-8", errors="ignore")
    return _hash64(normalized) % num_buckets


@dataclass
class DecontamStats:
    docs_scanned: int = 0
    docs_kept: int = 0
    dropped_short_or_empty: int = 0
    dropped_exact_dup: int = 0
    dropped_13gram_overlap: int = 0
    dropped_50byte_overlap: int = 0
    indexed_13grams: int = 0
    indexed_50byte_chunks: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


class Decontaminator:
    """Fast 64-bit hash-set decontaminator and exact-deduplication filter."""

    def __init__(self, ngram_size: int = 13, byte_chunk_size: int = 50, min_chars: int = 64) -> None:
        self.ngram_size = ngram_size
        self.byte_chunk_size = byte_chunk_size
        self.min_chars = min_chars

        self._banned_ngrams: Set[int] = set()
        self._banned_byte_chunks: Set[int] = set()
        self._seen_doc_hashes: Set[int] = set()
        self.stats = DecontamStats()

    def add_eval_texts(self, texts: Iterable[str]) -> None:
        """Index evaluation/test texts so matching spans cannot enter training shards."""
        n = self.ngram_size
        b_size = self.byte_chunk_size

        for text in texts:
            if not text:
                continue
            words = _WORD_RE.findall(text.lower())
            if len(words) >= n:
                for i in range(len(words) - n + 1):
                    gram = " ".join(words[i : i + n]).encode("utf-8")
                    self._banned_ngrams.add(_hash64(gram))

            raw = text.strip().encode("utf-8", errors="ignore")
            if len(raw) >= b_size:
                # Index 50-byte pieces aligned at word boundaries ( every ~6th word ) so
                # pasted benchmark items match deterministically at any byte offset in training docs.
                word_starts = [m.start() for m in _NONSPACE_RE.finditer(raw)]
                step = max(1, len(word_starts) // max(1, len(raw) // b_size))
                for idx_pos in range(0, len(word_starts), step):
                    start = word_starts[idx_pos]
                    if start + b_size <= len(raw):
                        self._banned_byte_chunks.add(_hash64(raw[start : start + b_size]))
                    elif len(raw) >= b_size:
                        self._banned_byte_chunks.add(_hash64(raw[-b_size:]))

        self.stats.indexed_13grams = len(self._banned_ngrams)
        self.stats.indexed_50byte_chunks = len(self._banned_byte_chunks)

    def accept_training_doc(self, text: str) -> bool:
        """Return True if document is clean, unique, and uncontaminated; updates audit stats."""
        self.stats.docs_scanned += 1
        stripped = text.strip()
        if len(stripped) < self.min_chars:
            self.stats.dropped_short_or_empty += 1
            return False

        raw = stripped.encode("utf-8", errors="ignore")
        doc_hash = _hash64(raw)
        if doc_hash in self._seen_doc_hashes:
            self.stats.dropped_exact_dup += 1
            return False

        # 1. Check 50-byte chunk contamination across every word boundary (alignment-invariant)
        b_size = self.byte_chunk_size
        if self._banned_byte_chunks and len(raw) >= b_size:
            banned_b = self._banned_byte_chunks
            limit = len(raw) - b_size
            for m in _NONSPACE_RE.finditer(raw):
                start = m.start()
                if start > limit:
                    break
                if _hash64(raw[start : start + b_size]) in banned_b:
                    self.stats.dropped_50byte_overlap += 1
                    return False
            if _hash64(raw[-b_size:]) in banned_b:
                self.stats.dropped_50byte_overlap += 1
                return False

        # 2. Check 13-gram normalized word overlap
        n = self.ngram_size
        if self._banned_ngrams:
            words = _WORD_RE.findall(stripped.lower())
            if len(words) >= n:
                banned_g = self._banned_ngrams
                for i in range(len(words) - n + 1):
                    gram = " ".join(words[i : i + n]).encode("utf-8")
                    if _hash64(gram) in banned_g:
                        self.stats.dropped_13gram_overlap += 1
                        return False

        self._seen_doc_hashes.add(doc_hash)
        self.stats.docs_kept += 1
        return True

    def save_report(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.stats.to_dict(), indent=2), encoding="utf-8")
