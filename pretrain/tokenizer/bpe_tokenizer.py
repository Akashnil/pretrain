"""Lossless byte-level BPE tokenizer (49,152 vocab, individual digit splitting) + GPT-2 fallback.

Implements PreTrainBench's strict tokenizer contract:
1. Exact byte-for-byte UTF-8 lossless round-trip decoding across arbitrary Unicode, code, and whitespace.
2. Individual digit splitting (0-9) for superior arithmetic and numerical stability (Astra 1121-001205-9804).
3. Tensor-Core aligned vocabulary size (49,152 = 384 * 128) fitting cleanly in uint16 shards.
4. Seamless export/reload via Hugging Face `AutoTokenizer.from_pretrained`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Optional, Sequence

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import AutoTokenizer, PreTrainedTokenizerFast

BOS_TOKEN = "<|bos|>"
DEFAULT_VOCAB_SIZE = 49_152  # 384 * 128 (exact multiple of 128, fits in uint16)


def _align_to_multiple(value: int, multiple: int = 128) -> int:
    return ((value + multiple - 1) // multiple) * multiple


def train_custom_bpe_tokenizer(
    texts: Iterable[str],
    output_dir: str | Path,
    vocab_size: int = DEFAULT_VOCAB_SIZE,
    min_frequency: int = 2,
) -> "PreTrainTokenizer":
    """Train a deterministic, lossless byte-level BPE tokenizer with individual digit splitting."""
    if vocab_size > 65_535:
        raise ValueError(f"vocab_size={vocab_size} exceeds uint16 shard limit (65535).")

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    tokenizer = Tokenizer(models.BPE())
    # Split digits (0-9) individually BEFORE byte-level regex mapping so multi-digit numbers
    # never merge into arbitrary composite tokens, while preserving 100% of raw bytes.
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Digits(individual_digits=True),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True),
        ]
    )
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=[BOS_TOKEN],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    tokenizer.train_from_iterator(texts, trainer=trainer)

    hf_fast = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        bos_token=BOS_TOKEN,
        eos_token=BOS_TOKEN,
        unk_token=None,
        clean_up_tokenization_spaces=False,
        model_max_length=131_072,
    )
    hf_fast.save_pretrained(str(output_path))

    wrapped = PreTrainTokenizer.from_pretrained(output_path)
    wrapped.verify_lossless()
    return wrapped


class PreTrainTokenizer:
    """Unified lossless tokenizer wrapper supporting custom 49k BPE and official GPT-2 BPE."""

    def __init__(self, hf_tokenizer: PreTrainedTokenizerFast, kind: str = "custom_bpe_49k") -> None:
        self.hf_tokenizer = hf_tokenizer
        self.kind = kind
        self.hf_tokenizer.clean_up_tokenization_spaces = False

        if self.hf_tokenizer.bos_token_id is None:
            raise ValueError("Tokenizer must define a valid bos_token_id.")
        self.bos_token_id: int = int(self.hf_tokenizer.bos_token_id)
        self.eos_token_id: int = int(
            self.hf_tokenizer.eos_token_id
            if self.hf_tokenizer.eos_token_id is not None
            else self.bos_token_id
        )
        self.vocab_size: int = len(self.hf_tokenizer)
        self.padded_vocab_size: int = _align_to_multiple(self.vocab_size, 128)

    @classmethod
    def from_pretrained(cls, path_or_name: str | Path) -> "PreTrainTokenizer":
        target = str(path_or_name)
        if target.lower() == "gpt2":
            tok = AutoTokenizer.from_pretrained("openai-community/gpt2", use_fast=True)
            tok.clean_up_tokenization_spaces = False
            return cls(tok, kind="gpt2")

        tok = AutoTokenizer.from_pretrained(target, use_fast=True)
        tok.clean_up_tokenization_spaces = False
        return cls(tok, kind="custom_bpe")

    def encode(self, text: str, prepend_bos: bool = False) -> List[int]:
        ids: List[int] = self.hf_tokenizer.encode(text, add_special_tokens=False)
        if prepend_bos:
            return [self.bos_token_id] + ids
        return ids

    def encode_batch(self, texts: Sequence[str], prepend_bos: bool = True) -> List[List[int]]:
        if not texts:
            return []
        encoded = self.hf_tokenizer(
            list(texts),
            add_special_tokens=False,
            return_attention_mask=False,
            return_token_type_ids=False,
        )["input_ids"]
        if prepend_bos:
            bos = self.bos_token_id
            return [[bos] + seq for seq in encoded]
        return encoded

    def decode(self, token_ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        return self.hf_tokenizer.decode(
            list(token_ids),
            skip_special_tokens=skip_special_tokens,
            clean_up_tokenization_spaces=False,
        )

    def save_pretrained(self, output_dir: str | Path) -> None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        self.hf_tokenizer.save_pretrained(str(out))

    def verify_lossless(self, extra_samples: Optional[Sequence[str]] = None) -> None:
        """Verify strict byte-for-byte UTF-8 round-trip losslessness and digit isolation."""
        probes = [
            "Hello, world! 12345 + 67890 = 80235.",
            "  Leading spaces, trailing spaces  \n\t\r\nIndented Python:\ndef f(x: int) -> float:\n    return x * 3.14159265\n",
            "Unicode & math: ∀x ∈ ℝ, ∫₀^∞ e^{-x²} dx = √π / 2 ≈ 0.88622692545.",
            "Multilingual & Emoji: 東京タワー 🚀 Café naïve résumé Ελληνικά Кириллица العربية",
            "Edge symbols: <|not_special|> [PAD] {json: [1, 2, 300, -45.67]} \\backslash $100.00",
        ]
        if extra_samples:
            probes.extend(extra_samples)

        for sample in probes:
            ids = self.encode(sample, prepend_bos=False)
            reconstructed = self.decode(ids, skip_special_tokens=False)
            if reconstructed.encode("utf-8") != sample.encode("utf-8"):
                raise AssertionError(
                    f"Tokenizer failed lossless UTF-8 round-trip!\n"
                    f"Original:      {sample!r}\n"
                    f"Reconstructed: {reconstructed!r}"
                )

        if self.kind.startswith("custom_bpe"):
            digit_ids = self.encode("9876543210", prepend_bos=False)
            if len(digit_ids) != 10:
                raise AssertionError(
                    f"Expected individual digit splitting (10 tokens for '9876543210'), got {len(digit_ids)}."
                )
