# Scalable LLM Pre-Training System Design Document (`PreTrain`)

**Objective:** Design and build a clean, single-codebase Large Language Model pre-training system capable of scaling seamlessly from local validation on a desktop **NVIDIA RTX 3080 (10 GB VRAM)** up to multi-GPU / multi-node cloud clusters (**8x H100 / B200**), achieving held-out perplexity and zero-shot reasoning quality **comparable to or better than OpenAI's GPT-2 family (124M Small through 1.55B XL)**.

---

## 1. Executive Summary & Strategic Insight

OpenAI's original **GPT-2** family (Radford et al., 2019) ranged from **124M** (`gpt2`) to **1.558B** (`gpt2-xl`) parameters, trained on **WebText** (~40 GB of Reddit-linked web pages, roughly **9 billion tokens**) at a `1024` context window using a 2019 Transformer recipe.

Because of seven years of compounding breakthroughs in **data curation**, **architecture**, and **optimization**, you do **not** need 2019-era supercomputing budgets to match or beat GPT-2:

1. **Data Efficiency Multiplier (~3x–5x):** Modern classifier-filtered open datasets (`FineWeb-Edu` + `DCLM-Baseline`) dramatically outperform raw 2019 WebText per token.
2. **Architectural Multiplier (~1.5x–2x):** Replacing GPT-2's learned positional embeddings, GELU MLP, and post/vanilla LayerNorm with **RoPE, RMSNorm, QK-Norm, SwiGLU, Grouped-Query Attention (GQA), and 2048+ context** significantly lowers perplexity at identical parameter and FLOP budgets.
3. **Optimization Multiplier (~1.3x):** **Warmup-Stable-Decay (WSD)** learning rate scheduling with cooldown data annealing (and optional **Muon** orthogonalized momentum) allows flexible token-budget branching and faster convergence.

> [!IMPORTANT]
> **What "Beating GPT-2" Means Concretely:**
> - On your **desktop RTX 3080 (10 GB)** alone (**\$0 cloud spend**), an overnight ~12.5-hour run of our **Tier 1 (`135M`)** model on ~2.7B tokens will already match or beat **GPT-2 Small (`124M`)** on neutral held-out perplexity.
> - For **~\$65–\$80** of rented cloud compute (~2.5 hours on 8x H100), our **Tier 2 (`370M`)** model on 15B tokens will beat **GPT-2 Medium (`355M`)** and rival/surpass **GPT-2 Large (`774M`)**.
> - For **~\$250–\$300** (~10.5 hours on 8x H100), our **Tier 3 (`800M`)** model on 30B tokens will **surpass GPT-2 XL (`1.55B`)** across held-out perplexity and zero-shot benchmarks at half the parameter count.
> - For **~\$550–\$650** (~23 hours on 8x H100), our **Tier 4 (`1.6B`)** model on 35B tokens matches GPT-2 XL's full parameter scale while decisively outperforming it on every benchmark.

---

## 2. Reference Baselines & Fair Perplexity Evaluation Design

### 2.1 OpenAI GPT-2 Targets to Beat

To declare victory rigorously, our evaluation harness will run **both our checkpoints and OpenAI's official Hugging Face checkpoints** (`openai-community/gpt2`, `gpt2-medium`, `gpt2-large`, `gpt2-xl`) through the **exact same evaluation code** on strictly held-out test sets:

| Official Baseline | Params | Original Data | WikiText-2 Word PPL (lower is better) | WikiText-103 Word PPL (lower is better) | LAMBADA PPL (lower is better) | LAMBADA Acc (higher is better) | HellaSwag Zero-Shot (higher is better) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **GPT-2 Small** | 124M | ~9B WebText | 29.41 | 37.50 | 35.13 | 45.99% | 29.5% |
| **GPT-2 Medium** | 355M | ~9B WebText | 22.76 | 26.37 | 15.60 | 55.48% | 39.2% |
| **GPT-2 Large** | 774M | ~9B WebText | 19.93 | 22.05 | 10.87 | 60.12% | 45.6% |
| **GPT-2 XL** | 1,558M | ~9B WebText | 18.34 | 17.48 | 8.63 | 63.24% | 50.9% |

*(Note: Radford et al. 2019 reported original non-embedding labels 117M/345M/762M/1542M; total parameter counts including embeddings are 124M/355M/774M/1558M.)*

### 2.2 Avoiding the Two Classic Perplexity Traps

Many LLM comparisons accidentally mismeasure perplexity. Our design explicitly prevents both pitfalls:

1. **Trap 1 — Tokenizer Vocabulary Bias:**
   Raw token-level perplexity `exp(-1/T * sum ln P(x_t | x_<t))` is **not comparable across different tokenizers**. A larger vocabulary (e.g., 100k tokens) packs more characters per token, inflating per-token entropy and making raw token perplexity look artificially *worse* even when the model assigns a higher probability to the document string.
   - **Solution A (Primary Phase 1–2 Tokenizer):** Use the exact **GPT-2 byte-level BPE vocabulary (`50,257` tokens, padded to `50,304` = `128 * 393` in the embedding matrix for Tensor Core alignment, with logits for indices `50257..50303` masked/unused)**. This guarantees **1-to-1 exact token perplexity equivalence** with OpenAI's GPT-2 checkpoints *and* optimal GPU matmul speed.
   - **Solution B (Tokenizer-Invariant Metrics Always Reported):** Our evaluator computes total document negative log-likelihood `NLL_nats(D)` using a sliding context window (`stride = 512`) and normalizes it three tokenizer-agnostic ways:
     - **Bits-Per-Byte (BPB):** `NLL_nats(D) / (ln(2) * N_UTF8_bytes(D))`
     - **Word-Level Perplexity:** `exp(NLL_nats(D) / N_words(D))`
     - **GPT-2-Equivalent Perplexity:** `exp(NLL_nats(D) / N_GPT2_tokens(D))`
     This allows us to optionally switch to a modern `65,536`-vocab (`uint16`) BPE tokenizer for code/math scaling later while retaining **mathematically exact** perplexity comparisons against GPT-2.

2. **Trap 2 — Training-Domain Home-Turf Bias & Test Contamination:**
   GPT-2 looks strongest on `OpenWebText` (its home distribution), while a model trained only on `FineWeb-Edu` looks strongest on `FineWeb-Edu val`.
   - **Solution:** Evaluate on a **neutral multi-domain held-out panel** (`WikiText-103 test`, `WikiText-2 test`, `LAMBADA test`, `Paloma` multi-domain validation subsets covering news/prose/code/forums, and `PG-19` held-out books), paired with **13-gram test-set decontamination** during shard creation and downstream zero-shot tasks (`HellaSwag`, `PIQA`, `ARC-Easy`, `Winogrande`).

---

## 3. Multi-Scale Model, Data & Compute Ladder

Every tier below uses the **exact same `ModernGPT` class and training loop**, controlled purely by a YAML config file.

```mermaid
flowchart LR
    T0["Tier 0: Nano-30M (Desktop 3080, 15 min)"] --> T1["Tier 1: Small-135M (Desktop 3080 overnight OR 1x H100)"]
    T1 --> T2["Tier 2: Medium-370M (8x H100, ~2.5 hrs, ~$65)"]
    T2 --> T3["Tier 3: Large-800M (8x H100, ~10.5 hrs, ~$260)"]
    T3 --> T4["Tier 4: XL-1.6B (8x H100, ~23 hrs, ~$580)"]
    T4 --> T5["Tier 5: Scale-3.2B+ (Multi-Node H100/B200)"]
```

| Tier | Config Name | Params | Layers (`L`) | `d_model` | Query / KV Heads | SwiGLU `d_ff` | Context | Target Tokens | Compute (`6ND` FLOPs) | Target Hardware & Wall Time | Est. Cloud Cost | Expected Quality vs. GPT-2 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: | :--- |
| **Tier 0** | `nano_30m` | ~32M | 6 | 384 | 6 / 2 | 1024 | 1024 | 200M – 600M | `1.1e17` | **Desktop RTX 3080** (~15–45 min) | **$0** | Pipeline, convergence & eval verification |
| **Tier 1a** | `small_135m` | ~136M | 12 | 768 | 12 / 4 | 2048 | 2048 | 2.7B (Chinchilla) | `2.2e18` | **Desktop RTX 3080** (~12.5 hrs) | **$0** | Matches / edges **GPT-2 Small (124M)** |
| **Tier 1b** | `small_135m` | ~136M | 12 | 768 | 12 / 4 | 2048 | 2048 | 10B (Over-trained) | `8.2e18` | **1x H100** (~5 hrs) or **8x H100** (~40 min) | **~$15–$19** | Decisively beats **GPT-2 Small**, approaches **Medium** |
| **Tier 2** | `medium_370m` | ~372M | 24 | 1024 | 16 / 4 | 2816 | 2048 | 15B | `3.3e19` | **8x H100 SXM** (~2.5 hrs) | **~$65–$75** | Beats **GPT-2 Medium (355M)**, matches/beats **Large (774M)** |
| **Tier 3** | `large_800m` | ~810M | 24 | 1536 | 16 / 4 | 4096 | 2048 | 30B | `1.5e20` | **8x H100 SXM** (~10.5 hrs) | **~$250–$300** | **Surpasses GPT-2 XL (1.55B)** on PPL & HellaSwag |
| **Tier 4** | `xl_1.6b` | ~1.62B | 32 | 2048 | 16 / 4 | 5504 | 2048–4096 | 35B ( up to 100B ) | `3.4e20` | **8x H100 SXM** (~23 hrs for 35B) | **~$560–$660** | Full 1.6B scale; **crushes GPT-2 XL** across all metrics |
| **Tier 5** | `scale_3.2b` | ~3.2B | 36 | 2560 | 20 / 4 | 6912 | 4096 | 100B – 300B+ | `1.9e21+` | **2–4x (8x H100 / B200)** nodes | **$3.5k–$10k** | Modern SmolLM2 / Llama-3.2 small-frontier class |

### 3.1 Tailoring Specifically to Your Desktop RTX 3080 (10 GB VRAM)

Hardware inspection of your machine shows an **NVIDIA GeForce RTX 3080 (`10,240 MiB` total VRAM, Ampere SM 8.6)** running Windows WDDM, where **~4.2 GB of VRAM is already reserved by active Windows desktop/display processes**, leaving **~5.8 GB of free usable VRAM** during normal desktop use (up to ~8.8 GB if GPU-heavy desktop apps are closed or displays run off an integrated GPU).

Your RTX 3080 has two huge strengths and one constraint we design around:
- **Strengths:** Ampere SM 8.6 natively supports **`bfloat16`** (preventing `fp16` gradient underflow/overflow without loss-scaling fragility), **TF32**, and **FlashAttention-2** (~119 dense BF16 Tensor Core TFLOPS with FP32 accumulate; ~50–60 achieved TFLOPS at 45–50% MFU).
- **Constraint & Our Engineering Fix (The Logits VRAM Trap):**
  In a standard naive PyTorch GPT implementation, a micro-batch of `4 x 2048 = 8,192` tokens projected to `vocab_size = 50,304` allocates **3.3 GB of VRAM just for the `fp32` logits and softmax backward tensor**, causing immediate CUDA Out-Of-Memory on a 10 GB Windows desktop card!
  - **Fix 1 — Chunked / Fused Linear Cross-Entropy:** Our LM head computes cross-entropy loss over token chunks (e.g., `1024` tokens at a time, or via `Liger-Kernel` fused linear cross-entropy), cutting peak logit VRAM from **3.3 GB -> <100 MB** with zero mathematical difference.
  - **Fix 2 — Configurable Activation Checkpointing + Gradient Accumulation:** `small_135m` runs in **~3.6 GB total VRAM** (`micro_batch_size=2, seq_len=2048`, accumulating to global batch `~0.5M` tokens), fitting effortlessly inside your remaining ~5.8 GB free VRAM while you keep working on your PC.
  - **Fix 3 — WSL2 Ubuntu Execution Recommended:** Running training inside **WSL2 (Ubuntu 24.04)** on your Windows desktop unlocks full Linux `torch.compile` (Triton kernel fusion) and prebuilt `flash-attn` wheels (~35–45% faster tok/s than native Windows eager PyTorch) while guaranteeing **100% environment parity** with remote Linux H100 nodes. (Our codebase will still run cleanly on native Windows PyTorch via SDPA fallback for quick debugging.)

---

## 4. Major Model & Optimization Design Decisions

### 4.1 Architecture Comparison: 2019 GPT-2 vs. Our `ModernGPT`

| Component | Original GPT-2 (2019) | Our `ModernGPT` Choice | Rationale & Impact |
| :--- | :--- | :--- | :--- |
| **Positional Encoding** | Learned absolute (`max_len=1024`) | **RoPE** (`theta = 50,000`) | Relative distance decay, zero extra params, seamless context extension (`2048` -> `4096+`), better long-range LAMBADA/PG-19 perplexity. |
| **Normalization** | LayerNorm (Pre-Norm) | **RMSNorm** (`eps=1e-6`) + **QK-Norm** | RMSNorm is ~12% faster than LayerNorm. **QK-Norm** (RMSNorm on Q & K before RoPE) eliminates attention-entropy collapse and loss spikes at high learning rates. |
| **MLP / Activation** | 2-layer `4d` GELU | **SwiGLU** (`~8/3 d`, multiple of 128) | Consistently lowers validation cross-entropy by ~0.03–0.06 nats (3–6% better PPL) at identical parameter & FLOP count. |
| **Attention** | Full Multi-Head Attention (MHA) | **Grouped-Query Attention (GQA, 3:1 to 4:1)** | Indistinguishable perplexity from MHA when MLP-compensated, 4x smaller KV cache, faster attention memory bandwidth via FlashAttention-2 / `SDPA`. |
| **Linear Biases** | Biases enabled everywhere | **No biases** (`bias=False`) | Improves Tensor Core kernel fusion, slightly stabilizes large-scale BF16 training (Llama/PaLM standard). |
| **Embedding Tying** | Tied Input/Output (`wte == lm_head`) | **Tied for <= 370M; Untied option for >= 800M** | At `135M`, tying saves `38.6M` params so capacity goes into reasoning layers; at `1.6B`, untying gives ~0.015 nat improvement. |
| **Document Packing** | Blind concatenation across `<\|endoftext\|>` | **EOT-delimited packing + optional Intra-Doc Causal Mask** | Prevents a noisy preceding web page from contaminating attention probabilities on the start of the next document. |
| **Weight Init** | `N(0, 0.02)` + `1/sqrt(2L)` residual | **Truncated Normal `sigma=0.02` + `1/sqrt(2L)` output proj** | Smooth step-0 loss (`~ln(50257) = 10.82`), prevents early gradient spikes. |

### 4.2 Optimizer, Precision & Learning Rate Schedule

1. **Precision Recipe:**
   - Compute in **`bfloat16`** (`torch.amp.autocast('cuda', dtype=torch.bfloat16)`).
   - Master weights, optimizer momentum/variance states, RMSNorm reductions, RoPE sin/cos tables, and cross-entropy loss accumulation in **`float32`**.
   - `torch.set_float32_matmul_precision('high')` (enables TF32 where `fp32` matmuls occur).

2. **Learning Rate Schedule — Why We Choose WSD (Warmup–Stable–Decay) Over Fixed Cosine:**
   - **Cosine Decay Problem:** Cosine forces you to commit to an exact final step count before step 1. If you finish a 10B-token run and want to continue training to 25B tokens, resuming a decayed checkpoint performs poorly.
   - **WSD Solution (Warmup 2% -> Constant Peak LR 83% -> `1 - sqrt` Decay 15%):**
     During the **Stable** phase, you can save trunk checkpoints every 5B tokens and **branch off a short 15% decay cooldown at any point** to evaluate final converged perplexity—while keeping the main trunk open to scale further!
     *(Standard Cosine schedule will also be available via `lr_schedule: cosine` in YAML for direct literature comparisons.)*

3. **Optimizer — Decoupled AdamW + Optional `Muon` Accelerator:**
   - **Baseline Default:** Fused **AdamW** (`fused=True`, `beta1 = 0.9, beta2 = 0.95, eps = 1e-8`, `weight_decay = 0.1` applied strictly to `>= 2D` non-embedding matrices; `0.0` on norms/embeddings, global grad norm clip `1.0`).
   - **High-Efficiency Option (`optimizer: muon_adamw`):** Uses **Muon** (Newton-Schulz orthogonalized momentum, popularized by `modded-nanogpt` and Kimi `Moonlight`) on internal 2D Transformer block weights and AdamW on embeddings/LM-head. On `135M–1.6B` models, Muon routinely reaches the **same validation perplexity in 25–35% fewer tokens**.

---

## 5. Training Data Strategy: Free Open Sources vs. Paid Data Roadmap

### 5.1 What We Can Achieve Today With 100% Free Data ($0 Data Cost)

> [!TIP]
> **You can surpass GPT-2 XL (1.55B) — and even scale up to a strong 3B–8B model on trillions of tokens — spending $0 on data.** Modern open-source model-filtered corpora are vastly cleaner and 500x larger than OpenAI's 2019 WebText (~9B tokens).

We design a balanced, permissively available **2-Stage Free Open Mixture (`PreTrain-Open-Mix v1`)**:

| Component Dataset | Hugging Face Source | License | Stage 1 Stable Mix (First 85% Steps) | Stage 2 Cooldown Annealing (Final 15% Steps) | Role in Lowering Perplexity |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **FineWeb-Edu** (Score >= 3, then Score >= 4 in Stage 2) | `HuggingFaceFW/fineweb-edu` (`sample-100BT` / `350BT`) | ODC-By 1.0 | **50%** | **45%** (Score >= 4) | High-density world knowledge, clear exposition, fast reasoning convergence. |
| **DCLM-Baseline** | `mlfoundations/dclm-baseline-1.0` | CC-BY-4.0 | **30%** | **15%** | Broad fluent English prose, journalism, narrative flow (essential for `LAMBADA` & general web PPL). |
| **Encyclopedic, Books & Papers** | `wikimedia/wikipedia` + `allenai/peS2o` + `Common Pile` / PG-19 train | CC-BY-SA / ODC-By / Public Domain | **10%** | **25%** | Long-range document coherence, formal reference facts (`WikiText-103` & `PG-19` boost). |
| **Clean Code & Math** | `HuggingFaceTB/finemath` (`3+`/`4+`) + `HuggingFaceTB/smollm-corpus` (Cosmopedia-v2 & Python-Edu) | ODC-By / Apache-2.0 | **10%** | **15%** | Sharpens structured state tracking, logical deduction, and technical perplexity. |

#### Mandatory Data Hygiene Pipeline (`pretrain/data/prepare.py`)
1. **Exact & Fuzzy Benchmark Decontamination:** Every document is checked against an index of 13-grams extracted from all evaluation test splits (`WikiText-103 test`, `WikiText-2 test`, `LAMBADA test`, `PTB test`, `HellaSwag val`, `ARC`, `PIQA`, `Winogrande`, `Paloma`). Any matching span/document is stripped or dropped before tokenization and logged in a decontamination audit report.
2. **Zero-Copy Flat Binary Shards (`.bin` + `.idx`):** Tokenized into `uint16` shards of `100M` tokens (`~200 MB` per shard) with a 256-byte magic/version header and document-offset index. Loaded via `np.memmap` so a machine with 16–32 GB system RAM can stream across 100B+ tokens with near-zero RAM usage and microsecond startup.

---

### 5.2 What We Can Do Later With Paid / Commercial Data (When, Why, & ROI Tiers)

| Budget Tier | Spend Range | Best Data Strategy & Providers | What It Unlocks Over Free Open Data |
| :--- | :---: | :--- | :--- |
| **Tier A: Synthetic Generation & High-Fidelity PDF Extraction** *(Highest ROI first step)* | **$100 – $2,500** | 1. **Batch LLM Synthesis / Rephrasing:** Run batch jobs via cheap open-weight APIs (DeepSeek/Qwen/Llama batch endpoints at ~$0.10–$0.25 / 1M tokens) or rented 4090s to synthesize **1B–10B tokens** of custom textbooks, multi-step reasoning, and cleaned web rewrites (used during Stage-2 WSD cooldown!).<br>2. **GPU PDF-to-Markdown OCR (`olmOCR` / `Docling`):** Convert millions of public-domain / CC-BY technical PDFs, patents, textbooks, and SEC filings into pristine Markdown + LaTeX (~5–15% perplexity win on technical & long-document prose). | Dramatically improves **Stage-2 cooldown** perplexity, structured knowledge, and domain mastery for pennies on the dollar. |
| **Tier B: Commercial Structured Web & Vertical Feeds** | **$2,500 – $25,000** | - **Bright Data / Diffbot / Zyte** (~$300–$2,500/mo): Pre-cleaned, continuously updated news, technical Q&A, e-commerce, and financial web corpora.<br>- **Vertical Bulk Feeds:** Financial transcripts/filings (Polygon / Quartr), legal corpora (CourtListener / commercial legal feeds), biomedical repositories. | Freshness post-crawl-cutoff, clean structured metadata, and deep vertical specialization (finance, law, medicine, software). |
| **Tier C: Rights-Cleared Publisher & Book Marketplaces** | **$15,000 – $150,000+** | - **Created by Humans** (AI book-licensing marketplace)<br>- **Human Native AI / TollBit / ProRata** (direct licensed publisher & journalism marketplaces built specifically so smaller labs can legally license clean publisher archives without bespoke $50M studio deals). | Professionally edited modern books & journalism (huge boost to long-context narrative perplexity, style, and copyright compliance). |
| **Tier D: Human Expert Post-Training & Curation Engines** | **$25,000 – $250,000+** | - **Surge AI / Scale AI / Turing / Appen:** High-skill human demonstrations for **Post-Training (SFT, RLHF / RLVR)** rather than raw bulk pre-training tokens.<br>- **DatologyAI** (or self-hosted **NVIDIA NeMo Curator** on rented GPUs): Embedding-space semantic deduplication and automated optimal mixture weighting. | Turns your pre-trained base model into an instruction-following, reasoning chat/coding assistant (`GPT-2` -> `ChatGPT` jump). |

---

## 6. Software & Codebase Architecture (`PreTrain`)

```mermaid
flowchart TD
    CFG["YAML Configs (tier0_30m .. tier5_3.2b)"] --> TRN["train.py (Unified Entrypoint)"]
    RAW["HF Datasets / Paid Sources"] --> PREP["pretrain/data/prepare.py (13-gram Decontam + Tiktoken)"]
    PREP --> SHARD["Binary Shards (.bin + .idx) on Local NVMe & Cloudflare R2"]
    SHARD --> LOADER["pretrain/data/dataloader.py (Deterministic Memmap Mixture Sampler)"]
    LOADER --> TRN
    TRN --> MOD["pretrain/model/modern_gpt.py (RoPE, RMSNorm, QK-Norm, GQA, SwiGLU, Chunked CE)"]
    TRN --> OPT["pretrain/optim/ (Fused AdamW, Muon, WSD & Cosine Schedulers)"]
    TRN --> DIST["pretrain/distributed.py (1-GPU / DDP / Multi-Node FSDP2)"]
    TRN --> CKPT["Checkpoints & Telemetry (WandB / JSONL + Async R2 Sync)"]
    CKPT --> EVAL["eval.py (Sliding-Window PPL, BPB, Word-PPL + Official GPT-2 Comparison + lm-eval)"]
```

### Key Reliability & Engineering Features Built In
1. **Deterministic Step-Exact Data Resumption:** Data loader RNG and shard cursor state are saved inside every checkpoint. If a spot/cloud node dies at step `14,200`, resuming starts at exact micro-batch `14,201` without repeating or skipping a single token.
2. **Single-GPU -> DDP -> FSDP2 Zero-Rewrite Scaling:**
   - `1 GPU` (Desktop RTX 3080): Standard single-process compiled `ModernGPT`.
   - `2–8 GPUs` (`Small-135M` through `XL-1.6B` on 8x H100 80GB): `DistributedDataParallel (DDP)` with ZeRO-1 optimizer state sharding (`ZeroRedundancyOptimizer`) — minimal communication overhead, maximum MFU (~50%+).
   - `Multi-Node / 3.2B+`: PyTorch native `FSDP2` (`fully_shard`) across nodes.
3. **Automated Guardrails:** Loss-spike / `NaN` detector, throughput (`tok/s`, `MFU %`), gradient norm telemetry, and an optional cloud **auto-shutdown hook** so a rented $26/hr cluster automatically powers down the instant training + final checkpoint upload complete.

---

## 7. Step-by-Step Guide to Renting Compute, Provider Selection & Budget

### 7.1 Provider Comparison & Specific Recommendations

| Cloud Provider | Best Use Case | 1x RTX 4090 / 5090 | 8x H100 SXM (80GB) | Storage & Egress | Pros & Watchouts |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **RunPod** *(Recommended for Staging & Mid-Scale)* | 1–2x 4090/5090 staging pods & 8x H100 Secure Cloud | **$0.34–$0.89/hr** (4090)<br>**$0.69–$1.29/hr** (5090) | **$21.50–$31.90/hr** | Fast local NVMe; free egress to R2 | Fast Docker template boot, `runpodctl` CLI for scripted auto-stop. Prefer **Secure Cloud** for >8 hr runs. |
| **Lambda** *(Recommended for Hassle-Free 8x H100 Runs)* | Single-node **8x H100 SXM5** (`370M` to `1.6B` runs) | N/A (Datacenter GPUs only) | **$26.32–$30.32/hr** | Local NVMe + Persistent Filesystem | True enterprise **SXM5 900 GB/s NVLink**, non-preemptible, pre-installed CUDA/NCCL stack, zero P2P host lottery. |
| **Prime Intellect** *(Recommended for Best Price/Perf Clusters & Multi-Node)* | Aggregated 8x H100 / H200 / B200 & Multi-Node InfiniBand | Varies | **~$20.00–$25.00/hr** (Spot even lower) | Provider-dependent NVMe | Aggregates vetted Tier-3 datacenters (Crusoe, Hyperstack, Nebius, etc.) with unified SSH/cluster UI built specifically for LLM pre-training. |
| **Vast.ai** *(Budget Sandbox Only)* | Ultra-cheap 1x 4090 data prep / OCR jobs | **$0.25–$0.50/hr** | **$14.00–$20.00/hr** | Watch host bandwidth fees! | **Caution:** P2P marketplace. Many cheap multi-GPU rigs lack NVLink or sit on slow PCIe risers, and unverified hosts can drop mid-run. Filter strictly to **Verified Datacenter + SXM5** if used. |

> [!CAUTION]
> **Two Rules That Save Hundreds of Dollars on GPU Clouds:**
> 1. **Never rent PCIe multi-GPU rigs without NVLink for 8-GPU DDP/FSDP training.** Always verify **H100 SXM5 (NVLink 900 GB/s)** (or H200/B200 SXM). Slow PCIe risers can cut distributed MFU from 50% down to 20%, doubling your bill!
> 2. **Use Cloudflare R2 (not AWS S3) for dataset shards & checkpoints.** AWS S3 charges ~$0.09/GB egress. **Cloudflare R2 is S3-compatible with $0.00 egress fees** (~$0.015/GB-month storage = **~$4.50/month for 300 GB**), streaming to RunPod/Lambda at 3–8 GB/s via `s5cmd` for free.

---

### 7.2 Step-by-Step Operational Runbook (Desktop 3080 -> 8x H100 Scale-Up)

1. **Phase A — Free Local Desktop Validation (Your RTX 3080, $0):**
   - Set up WSL2 Ubuntu 24.04 (or native Windows fallback) with `uv` + PyTorch CUDA + `flash-attn`.
   - Run `prepare.py --preset local_dev --tokens 3B` to stream, decontaminate (13-gram filter), and write `3B` tokens (~6 GB) of `PreTrain-Open-Mix v1` into local `.bin` shards.
   - Train `Nano-30M` (15 mins) to verify convergence, checkpoint bit-exact resume, and `eval.py` against `gpt2`.
   - Train `Small-135M` for `2.7B` tokens overnight on your 3080 (~12.5 hrs, ~3.6 GB VRAM) and verify parity/win over **GPT-2 Small (124M)**.
2. **Phase B — Cloud Data Staging & $2 Multi-GPU Rehearsal:**
   - Set up free **Weights & Biases** + **Cloudflare R2** bucket (`pretrain-artifacts`).
   - Rent a cheap **1x high-CPU / 1x RTX 4090 RunPod instance (~$0.50/hr for ~2 hrs)** to pre-tokenize `35B–50B` decontaminated tokens and push `.bin` shards to Cloudflare R2 via `s5cmd`.
   - Spin up **2x RTX 4090 (~$1.00 for 30 mins)** to rehearse `torchrun --nproc_per_node=2`, kill-and-resume from R2, and automated pod shutdown.
3. **Phase C — Production Scale-Up on 8x H100 SXM5:**
   - Provision **1x 8x H100 SXM5 (80 GB)** node with `>= 1.5 TB` local NVMe on **Lambda**, **Prime Intellect**, or **RunPod Secure Cloud**.
   - Run `scripts/preflight_check.sh` (verifies `NV18` NVLink topology, >300 GB/s NCCL bus bandwidth, >2 GB/s NVMe write speed, and pulls R2 shards in ~90s).
   - Launch `scripts/auto_train_and_shutdown.sh configs/tier3_800m.yaml` (or `tier2_370m.yaml` / `tier4_1.6b.yaml`) inside `tmux` with 30-min async R2 checkpointing and dead-man's-switch auto-termination on completion.
4. **Phase D — Multi-Node Scale-Out (Future `3.2B+` / `100B+` Tokens):**
   - Launch across 2–4 InfiniBand nodes via `torchrun --nnodes=4 --nproc_per_node=8` with `fsdp2: true`.

---

### 7.3 Complete Recommended Budget Roadmap

| Milestone Stage | What You Run | Where It Runs | Compute Cost | Storage / Data Prep | Cumulative Total Spend | Result Achieved |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **Stage 1: Local Proof** | `Nano-30M` + `Small-135M` (2.7B tok) | Your Desktop RTX 3080 | **$0** | **$0** | **$0** | Full codebase proven; matches **GPT-2 Small (124M)** |
| **Stage 2: Cloud Staging & Medium** | Shard prep + 2x4090 test + `Medium-370M` (15B tok) | RunPod / Lambda (2.5 hrs 8x H100) | ~$70 | ~$8 (R2 + 4090 prep) | **~$78** | Beats **GPT-2 Medium (355M)** & matches/beats **GPT-2 Large (774M)** |
| **Stage 3: Beat GPT-2 XL Efficiently** *(Sweet-Spot Target)* | `Large-800M` (30B tok) | Lambda / Prime Intellect (10.5 hrs 8x H100) | ~$275 | Included | **~$353** | **Beats GPT-2 XL (1.55B)** on held-out PPL & zero-shot benchmarks |
| **Stage 4: Full 1.6B XL Domination** | `XL-1.6B` (35B tok) + Optional $50 synthetic cooldown mix | 8x H100 SXM (~23 hrs) | ~$590 | ~$50 (optional synthetic data) | **~$993** *(or ~$670 if skipping Stage 3)* | Full 1.6B scale; **decisively crushes GPT-2 XL** across every metric |
