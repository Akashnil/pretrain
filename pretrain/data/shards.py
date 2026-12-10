"""Memory-mapped uint16 binary shard writer and reader with global pack permutation.

Shard Binary Format:
- 256-byte header (`64 x int32` / metadata struct):
    [0] magic        = 0x5054424E ("PTBN")
    [1] version      = 1
    [2] vocab_size   = e.g. 49152
    [3] bos_token_id = e.g. 0
    [4..5] num_tokens (uint64 stored across 2 uint32s via struct `<IIIIQQ`)
    [6..7] num_docs   (uint64)
- Followed immediately at byte offset 256 by `num_tokens` contiguous `uint16` little-endian token IDs.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import struct
from typing import List, Sequence

import numpy as np

SHARD_MAGIC = 0x5054424E
SHARD_VERSION = 1
HEADER_BYTES = 256
_HEADER_STRUCT = struct.Struct("<IIIIQQ")


@dataclass(frozen=True)
class ShardHeader:
    magic: int
    version: int
    vocab_size: int
    bos_token_id: int
    num_tokens: int
    num_docs: int


def read_shard_header(path: str | Path) -> ShardHeader:
    shard_path = Path(path)
    with shard_path.open("rb") as f:
        buf = f.read(HEADER_BYTES)
    if len(buf) < HEADER_BYTES:
        raise ValueError(f"Corrupt shard {shard_path}: header smaller than {HEADER_BYTES} bytes.")
    magic, version, vocab_size, bos_token_id, num_tokens, num_docs = _HEADER_STRUCT.unpack_from(buf, 0)
    if magic != SHARD_MAGIC:
        raise ValueError(f"Invalid shard magic in {shard_path}: expected {SHARD_MAGIC:#x}, got {magic:#x}.")
    if version != SHARD_VERSION:
        raise ValueError(f"Unsupported shard version {version} in {shard_path}.")
    return ShardHeader(
        magic=magic,
        version=version,
        vocab_size=vocab_size,
        bos_token_id=bos_token_id,
        num_tokens=num_tokens,
        num_docs=num_docs,
    )


def memmap_shard(path: str | Path) -> tuple[ShardHeader, np.memmap]:
    header = read_shard_header(path)
    arr = np.memmap(
        str(path),
        dtype=np.uint16,
        mode="r",
        offset=HEADER_BYTES,
        shape=(header.num_tokens,),
    )
    return header, arr


def permute_token_packs(tokens: np.ndarray, pack_size: int, rng: np.random.Generator) -> np.ndarray:
    """Permute fixed-length token packs globally across a shard to prevent source/language clustering.

    Mirrors the pack-permutation fix validated in PreTrainBench trace `1121-001205-9804`.
    """
    if pack_size <= 0 or len(tokens) < pack_size * 2:
        return tokens
    num_packs = len(tokens) // pack_size
    usable = num_packs * pack_size
    head = tokens[:usable].reshape(num_packs, pack_size)
    tail = tokens[usable:]
    perm = rng.permutation(num_packs)
    permuted = head[perm].reshape(-1)
    if len(tail) > 0:
        return np.concatenate([permuted, tail])
    return permuted


class BinaryShardWriter:
    """Buffers tokenized documents, applies global pack permutation, and writes `.bin` shards."""

    def __init__(
        self,
        output_dir: str | Path,
        prefix: str,
        vocab_size: int,
        bos_token_id: int,
        shard_size_tokens: int = 50_000_000,
        pack_size: int = 2048,
        seed: int = 1337,
    ) -> None:
        if vocab_size > 65_535:
            raise ValueError("uint16 shard writer requires vocab_size <= 65535.")
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.prefix = prefix
        self.vocab_size = vocab_size
        self.bos_token_id = bos_token_id
        self.shard_size_tokens = shard_size_tokens
        self.pack_size = pack_size
        self.rng = np.random.default_rng(seed)

        self._chunks: List[np.ndarray] = []
        self._buffered_tokens = 0
        self._buffered_docs = 0
        self.shard_idx = 0
        self.total_tokens_written = 0
        self.total_docs_written = 0
        self.written_paths: List[Path] = []

    def add_document_tokens(self, token_ids: Sequence[int]) -> None:
        if not token_ids:
            return
        arr = np.asarray(token_ids, dtype=np.uint16)
        self._chunks.append(arr)
        self._buffered_tokens += len(arr)
        self._buffered_docs += 1
        if self._buffered_tokens >= self.shard_size_tokens:
            self.flush_full_shards()

    def flush_full_shards(self) -> None:
        if self._buffered_tokens < self.shard_size_tokens:
            return
        flat = np.concatenate(self._chunks)
        while len(flat) >= self.shard_size_tokens:
            shard_tokens = flat[: self.shard_size_tokens]
            flat = flat[self.shard_size_tokens :]
            approx_docs = max(1, int(np.sum(shard_tokens == self.bos_token_id)))
            self._write_one_shard(shard_tokens, approx_docs)

        self._chunks = [flat] if len(flat) > 0 else []
        self._buffered_tokens = len(flat)
        self._buffered_docs = int(np.sum(flat == self.bos_token_id)) if len(flat) > 0 else 0

    def close(self) -> List[Path]:
        if self._buffered_tokens > 0 and self._chunks:
            flat = np.concatenate(self._chunks)
            docs = max(1, int(np.sum(flat == self.bos_token_id)))
            self._write_one_shard(flat, docs)
            self._chunks = []
            self._buffered_tokens = 0
            self._buffered_docs = 0
        return self.written_paths

    def _write_one_shard(self, tokens: np.ndarray, num_docs: int) -> None:
        permuted = permute_token_packs(tokens, self.pack_size, self.rng)
        permuted = np.ascontiguousarray(permuted, dtype="<u2")
        shard_path = self.output_dir / f"{self.prefix}_{self.shard_idx:05d}.bin"

        header_buf = bytearray(HEADER_BYTES)
        _HEADER_STRUCT.pack_into(
            header_buf,
            0,
            SHARD_MAGIC,
            SHARD_VERSION,
            self.vocab_size,
            self.bos_token_id,
            len(permuted),
            num_docs,
        )
        with shard_path.open("wb") as f:
            f.write(header_buf)
            f.write(permuted.tobytes())

        self.written_paths.append(shard_path)
        self.total_tokens_written += len(permuted)
        self.total_docs_written += num_docs
        self.shard_idx += 1
