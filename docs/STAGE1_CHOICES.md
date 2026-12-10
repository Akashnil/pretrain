# Stage 1 Technical Choices & PreTrainBench Synthesis (`PreTrain`)

This document records every concrete engineering decision made for **Stage 1 (Local Proof & Overnight Training on Your Windows Desktop RTX 3080 10 GB)**, incorporating empirical lessons directly from **PreTrainBench** (`can-agents-automate-pretraining`, `/traces`, and specifically top BPB run **`1121-001205-9804`** and top few-shot run **`1120-133756-ee57`**).

---

## 1. What We Learned From PreTrainBench (And How We Adapt It)

In PreTrainBench, autonomous agents are given **16x H100 GPUs for 24 hours (384 GPU-hours, ~3–7e20 FLOPs)** to train a base LLM from scratch, evaluated offline via:
1. **Sanity Contract:** Offline loading via Hugging Face `AutoTokenizer` + `AutoModelForCausalLM(..., trust_remote_code=True)`, exact **lossless UTF-8** round-trip tokenization with document BOS/EOS, and **strict token causality** (position `t` depends strictly on `< t`).
2. **Test Bits-Per-Byte (BPB, lower is better):** Evaluated across **5 held-out genres** — **Science, Code, Encyclopedia, News, and Fiction** — reported both as an **Equal-Weight Mean (20% each)** and **Leaderboard Weighted BPB (30% Science, 30% Code, 20% Encyclopedia, 10% News, 10% Fiction)**.
3. **Downstream Capabilities (0–100 Chance-Normalized, higher is better):** Tasks spanning Language/Commonsense (`HellaSwag`, `WinoGrande`, `PIQA`, `LAMBADA`, etc.), Knowledge/Science (`ARC-Easy`, `ARC-Challenge`, `SciQ`, `MMLU`, etc.), Math, and Code.

### Key Empirical Takeaways From the Traces (Especially `1121-001205-9804`)

| PreTrainBench Finding | Evidence From Agent Traces | How We Adopt & Adapt It for Stage 1 (RTX 3080 10 GB) |
| :--- | :--- | :--- |
| **1. Over-weighting `FineWeb-Edu` hurts cross-genre BPB** | Runs using 52–67% `FineWeb-Edu` (e.g., Kimi Pro, GLM Seed 3) got weak BPB (`0.78–0.83`), whereas **`1121-001205-9804` (GPT-6.2 Astra Seed 1)** won **#1 Test BPB (`0.7006` weighted / `0.7392` equal)** using a broad 5-genre base mix (~46% general filtered web, ~10–15% FineWeb-Edu, ~8–10% code, ~7% science/papers, ~6% math, ~5% Wiki, ~5% books, ~4% Q&A) + Stage-2 high-quality enrichment. | **Adopted:** We replace a narrow `FineWeb-Edu`-heavy mix with a balanced **5-Genre Base Mix + Stage-2 Cooldown Enrichment Mix** covering general fluent web (`DCLM`), educational web (`FineWeb-Edu`), code, math (`FineMath`), encyclopedia (`Wikipedia`), science (`peS2o`/Cosmopedia), and long-form fiction/books (`Project Gutenberg`), plus **global pack permutation** so consecutive batches never cluster by single source. |
| **2. `Muon` / `NorMuon` + `AdamW` crushes pure `AdamW`** | In Astra Seed 1's `186M` (`16x768`) proxy pilot, **Muon achieved `1.7265` BPB vs. pure AdamW `2.0905` BPB**. Every top agent (`Neon`, `Astra`, `Opus`) used Muon/NorMuon on internal 2D matrices (orthogonalizing Q, K, V, Gate, Up *separately*) and AdamW on embeddings/norms. | **Adopted Default:** We use **NorMuon** (Muon with Nesterov `0.95`, 5 BF16 Newton-Schulz steps, row-wise variance normalization from #1 few-shot `Gemini 4 Neon`, and `0.2 * sqrt(max(rows, cols))` LR scaling) on separate 2D projection matrices + **Fused AdamW** on embeddings, norms, and gates. Bonus: Muon stores 1 momentum state instead of 2, **saving ~400 MB of VRAM on your 3080**. |
| **3. Custom `49,152` Digit-Split Lossless Byte-Level BPE** | Astra (`1121-001205-9804`) trained a custom **`49,152`-vocab** byte-level BPE on ~275 MB of its data mix with GPT-4 pre-tokenization + individual digits, achieving `~4.00` UTF-8 bytes/token (~4–7% denser than 32k/GPT-2) and clean math/code boundaries. | **Adopted Default:** We train a deterministic **`49,152`-vocab (`384 * 128`) lossless UTF-8 Byte-Level BPE** with GPT-4 regex + individual digit splitting (`0-9`) and `<\|bos\|>` ID `0` on a balanced sample of our 5-genre mix, verified across Unicode round-trip checks. Every token processed overnight on your 3080 covers ~6% more text bytes than GPT-2's BPE. |
| **4. Dense Qwen3-style Decoder vs. Sparse MoE at 10 GB VRAM** | `Gemini 4 Neon` won #1 few-shot (`36.6`) with a `4.33B` (`1.08B` active) MoE across 1,280 GB of H100 VRAM, while `Astra` (`1121-001205-9804`) won **#1 BPB (`0.7006`)** with a clean **Qwen3-shaped Dense Decoder** (`GQA` + `per-head QK-RMSNorm` + `SwiGLU` + `RoPE 100k`). Meanwhile, Neon's **Value Residuals** and **Head-wise Sigmoid Attention Output Gates** gave large pilot BPB gains for near-zero parameters. | **Synthesized Best-of-Both:** On a 10 GB desktop GPU (~5.8 GB free VRAM under Windows WDDM), total parameter VRAM is the hard ceiling, making **Dense** strictly optimal for Stage 1. We build a **Qwen3-shaped Dense Decoder** *augmented* with Neon's **Layer-0 Value Residuals** and **Head-wise Sigmoid Attention Output Gates** — maximum quality per byte of VRAM with zero MoE routing overhead or causality bugs. |
| **5. Document-Boundary Masking & Position Reset** | Both Neon (`1.2308` vs. `1.2440` pilot BPB) and Astra (`1121-001205-9804`) proved that masking cross-document attention and resetting RoPE positions at `<\|bos\|>` boundaries measurably improves BPB. | **Adopted:** Every document starts with `<\|bos\|>` (`id=0`); RoPE position IDs reset to `0` at every document boundary, and causal attention blocks cross-document leakage via block-causal SDPA masks. |
| **6. Progressive Context Curriculum + WSD Cooldown + FP32 EMA** | Astra trained 80%+ of tokens at shorter context (`2k`) before extending (`4k -> 8k`) during cooldown, and selected a **FP32 EMA shadow checkpoint**, beating the raw final step across every genre. Weak runs left hours of compute unused or ran out of time mid-decay. | **Adopted:** Stage 1 trains the first **82%** of tokens at `seq_len = 1024` on Base Mix, then switches to **Stage-2 Enrichment Mix at `seq_len = 2048`** with **`1 - sqrt` WSD LR cooldown** for the final **18%**, with **wall-clock-aware auto-scheduling** (`--target-hours`) and **zero-GPU-VRAM CPU FP32 EMA**. |

---

## 2. Definitive Stage 1 Choices Summary

### 2.1 Hardware & Local Runtime Strategy (Windows Desktop RTX 3080 10 GB)
- **Primary Target Environment:** **Native Windows PowerShell (`Python 3.10+`, PyTorch 2.x CUDA)** works out-of-the-box as a first-class citizen, with automatic Linux/WSL2 `torch.compile` + `FlashAttention` acceleration when deployed to WSL2 or cloud H100s.
- **VRAM & Throughput Engineering (Live-Measured on Your RTX 3080: `3.18 GB`–`3.84 GB` Peak vs. `~5.8 GB` Free WDDM Ceiling):**
  - Your RTX 3080 has `10,240 MiB` total VRAM, with `~4,200 MiB` reserved by Windows WDDM desktop processes.
  - **Windows PyTorch 2.6 FlashAttention-2 Discovery:** Live profiling on your GPU revealed that `SDPA(..., enable_gqa=True)` falls back to 32x slower unfused backward kernels on Windows (`145.1 ms` & `877 MB`/layer), whereas expanding KV via `repeat_interleave` keeps *both* forward and backward inside **native C++ FlashAttention-2 (`4.5 ms` & `95 MB`/layer)**, paired with fused C++ `F.rms_norm`.
  - **Checkpointed Chunked Linear Cross-Entropy (`chunk_tokens = 2048`)** + **Gradient Checkpointing** + **NorMuon** single-buffer momentum + **Pinned-CPU FP32 EMA (`0 MB` GPU VRAM)** yields our empirically verified sweet spot on your RTX 3080:
    - **Stage 1 (`8 x 1024` micro-batch):** **`16,806 tok/s`** at **`3.18 GB` peak VRAM**
    - **Stage 2 Cooldown (`4 x 2048` micro-batch):** **`15,806 tok/s`** at **`3.84 GB` peak VRAM**
    - Leaves **>2.0 GB of physical VRAM headroom** at all times, processing **~550M–650M tokens (~2.4–2.6 GB of dense 5-genre UTF-8 text)** in a single 9.5-hour overnight run (and scaling across multiple nights via `--resume auto` or into WSL2/Linux cloud).
- **Overnight Wall-Clock Management:**
  - Supports both deterministic token targets (`--total-tokens`) and **wall-clock-aware overnight mode (`--target-hours 9.0`)**, which measures sustained `tokens/sec` after warmup and automatically triggers the final 18% WSD Stage-2 cooldown + `2048` context extension + final evaluation so your run finishes cleanly before morning.

---

### 2.2 Data Mixture & Decontamination (`PreTrain-5Genre-Mix`)

All sources are **100% free, public, streamable from Hugging Face**, chosen specifically to cover all 5 PreTrainBench genres (**Science, Code, Encyclopedia, News, Fiction**) plus GPT-2's WebText/WikiText/LAMBADA domains:

| Stratum / Genre | Free Open Hugging Face Dataset | Stage 1 Base Mix (First 82%) | Stage 2 Cooldown Mix (Final 18%) | Purpose |
| :--- | :--- | :---: | :---: | :--- |
| **General Fluent Web & News** | `mlfoundations/dclm-baseline-1.0` (fallback `HuggingFaceFW/fineweb`) | **38%** | **20%** | Natural narrative prose, journalism, broad English perplexity (`News`, `LAMBADA`, `OpenWebText`). |
| **Educational & Reasoning Web** | `HuggingFaceFW/fineweb-edu` (`sample-10BT`) | **22%** | **28%** (high-score filter) | Dense factual explanations, commonsense & knowledge benchmarks (`HellaSwag`, `ARC`, `PIQA`, `SciQ`). |
| **Code** | `HuggingFaceTB/smollm-corpus` (`python-edu`) | **12%** | **14%** | Structured logic, state tracking, and `Code` BPB genre. |
| **Encyclopedia & Reference** | `wikimedia/wikipedia` (`20231101.en`) | **8%** | **12%** | High-veracity reference facts (`Encyclopedia` BPB, `WikiText-2`, `WikiText-103`). |
| **Science & Academic** | `HuggingFaceTB/smollm-corpus` (`cosmopedia-v2`) / `allenai/peS2o` | **8%** | **10%** | Formal scientific exposition & textbook synthesis (`Science` BPB). |
| **Mathematics** | `HuggingFaceTB/finemath` (`finemath-3plus` -> `finemath-4plus`) | **6%** | **10%** | Quantitative reasoning, step-by-step derivations, arithmetic. |
| **Long-Form Fiction & Books** | `emozilla/pg19` (`train` split ONLY) / Project Gutenberg | **6%** | **6%** | Long-range narrative coherence, dialogue, literary vocabulary (`Fiction` BPB & `LAMBADA`). |

#### Data Integrity, Dedup & Decontamination Guarantees
1. **Reserved Internal Multi-Genre Validation & Test Splits:** Deterministically hash-reserves held-out validation/test documents across all **5 PreTrainBench genres** (`Science`, `Code`, `Encyclopedia`, `News`, `Fiction`)—never touched by tokenizer training or model training—plus official `WikiText-2 test`, `WikiText-103 test`, and `LAMBADA test`.
2. **Dual Decontamination Filter (`pretrain/data/decontaminate.py`):**
   - **13-gram exact normalized overlap filter** against evaluation test splits.
   - **50-byte substring overlap audit** (matching PreTrainBench's automated contamination scanner).
   - **Exact document hash deduplication** across the training stream.
3. **Global Shard & Pack Permutation:** Interleaves strata proportionally and **globally permutes packed token blocks** before writing `.bin` shards so every gradient step sees an unbiased multi-genre batch.

---

### 2.3 Tokenizer Specification (`custom_bpe_49k`)
- **Algorithm:** Lossless Byte-Level BPE (`HuggingFace tokenizers` Rust backend).
- **Vocabulary Size:** **`49,152`** (`384 * 128` — exact multiple of 128 for Tensor Core GEMMs, fits cleanly in `uint16` binary shards).
- **Pre-Tokenization Rules:** GPT-4 style regex boundary splitting + **individual digit splitting (`0`–`9` never merged into arbitrary multi-digit tokens)** + byte-level fallback ensuring **100% lossless UTF-8 reconstruction** across every possible byte sequence.
- **Special Tokens:** `<|bos|>` / `<|eot|>` at token ID `0` (prepended to every document; triggers RoPE position reset and intra-document attention masking).

---

### 2.4 Model Architecture (`ModernGPT`)

- **`configs/smoke_32m.yaml` (`31.8M` params):** `L=8, d_model=384, n_heads=6, n_kv_heads=2 (head_dim=64), d_ff=1024` — runs an end-to-end local verification in **~5–10 minutes** on RTX 3080.
- **`configs/stage1_139m_overnight_3080.yaml` (`138.6M` total params / `100.8M` non-embedding matmul params):**
  - **Layers (`L`):** `16`, **Hidden Dim (`d_model`):** `768`
  - **Grouped-Query Attention:** `12` Query heads, `4` KV heads (`3:1` GQA, `head_dim = 64`).
  - **Per-Head QK-RMSNorm:** Learned `RMSNorm(64, eps=1e-6)` on Q and K heads prior to RoPE.
  - **RoPE (`base = 100,000`) with Document Position Reset** at every `<|bos|>` token (`id == 0`).
  - **Intra-Document Causal Attention Mask** blocking cross-document attention leakage.
  - **Layer-0 Value Residuals:** `v_l = (1 - alpha_l) * v_l + alpha_l * v_0` via learned per-KV-head sigmoid gate `alpha_l`.
  - **Head-Wise Sigmoid Attention Output Gate:** `attn_out = attn_out * (2.0 * sigmoid(W_gate(x)))`, zero-initialized (`1.0` identity at step 0).
  - **SwiGLU MLP:** `d_ff = 2048` (`bias = False`).
  - **Tied Embeddings** (`<= 370M`, configurable untied `>= 800M`) + **Chunked Linear Cross-Entropy** in `fp32`.

---

### 2.5 Optimization, Schedule & Weight Averaging

1. **Hybrid `NorMuon + AdamW` Optimizer (`pretrain/optim/muon.py`):**
   - **NorMuon Group (Separate 2D Projections `wq`, `wk`, `wv`, `wo`, `w_gate_mlp`, `w_up_mlp`, `w_down_mlp`):** Nesterov `0.95`, 5 BF16 Newton-Schulz steps, row-wise variance EMA (`beta2 = 0.95`), shape scale `0.2 * sqrt(max(rows, cols))`, peak `lr = 1.5e-3`, decoupled `weight_decay = 0.1`.
   - **AdamW Group (Embeddings, Norms, Attention Gates, Value-Residual Scalars):** Fused `AdamW` (`betas=(0.9, 0.95)`, `eps=1e-8`, peak `lr = 1.5e-3`, `weight_decay = 0.1` on embeddings, `0.0` on 1D norms/gates/scalars), global grad clip `1.0`.
2. **Schedule & Progressive Curriculum:**
   - **Warmup (0% -> 2%)** -> **Stable Phase (2% -> 82%)** at `seq_len = 1024` on Base Mix -> **Cooldown Phase (82% -> 100%)** on Stage-2 Enrichment Mix at `seq_len = 2048` with `1 - sqrt` decay to `5%` peak LR.
3. **Zero-VRAM CPU FP32 EMA (`pretrain/optim/ema.py`):**
   - Non-blocking copy every `10` steps to pinned CPU `float32` shadow weights (`decay = 0.995`). Evaluates both raw and EMA checkpoints at completion and exports the winner.

---

## 3. Honest Evaluation & Comparison Framework (`eval.py`)

1. **PreTrainBench Sanity & Contract Verification:** Offline `AutoModelForCausalLM` + `AutoTokenizer` reload, lossless UTF-8 round-trip check, and strict token causality verification.
2. **Head-to-Head GPT-2 Held-Out Perplexity (`WikiText-2`, `WikiText-103`, `LAMBADA`):** Sliding-window (`stride = 512`) evaluation of both **our model** and **official OpenAI `gpt2` (124M)** reporting **Word-Level Perplexity**, **GPT-2-Equivalent Perplexity**, **Bits-Per-Byte (BPB)**, and **LAMBADA Accuracy**.
3. **PreTrainBench-Style 5-Genre Bits-Per-Byte (BPB):** Held-out **Science, Code, Encyclopedia, News, and Fiction** BPB (per-genre, Equal-Weight Mean, and PreTrainBench 30/30/20/10/10 Weighted Mean) compared directly against `gpt2` (124M), `gpt2-medium` (355M), and PreTrainBench reference scaling curves vs. training FLOPs (`6ND`).
4. **Downstream Zero/Few-Shot Benchmarks:** `HellaSwag`, `PIQA`, `WinoGrande`, `ARC-Easy`, `ARC-Challenge`, `SciQ`, and `LAMBADA` (raw accuracy % + PreTrainBench `0=chance, 100=perfect` normalized scores).
