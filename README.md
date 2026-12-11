# PreTrain: Scalable LLM Pre-Training (Desktop RTX 3080 -> 8x H100 Cloud)

Clean, high-efficiency LLM pre-training stack built from scratch in PyTorch 2.x. Designed to validate and train competitive base models **overnight on a Windows desktop NVIDIA RTX 3080 (10 GB VRAM)** and scale with zero code changes to **8x H100 / B200** cloud clusters—measuring results honestly against **OpenAI's GPT-2 family (`124M` to `1.55B XL`)** and **PreTrainBench's 5-Genre Bits-Per-Byte (BPB) & Downstream Suite**.

- **System Design & Cloud Compute Guide:** [`docs/DESIGN.md`](docs/DESIGN.md)
- **Stage 1 Technical Choices & PreTrainBench Synthesis:** [`docs/STAGE1_CHOICES.md`](docs/STAGE1_CHOICES.md)
- **Stage 1 Overnight Benchmark Results (9h RTX 3080 vs. GPT-2):** [`docs/STAGE1_RESULTS.md`](docs/STAGE1_RESULTS.md)

![PreTrain Live Training Dashboard (`smoke_32m` on Desktop RTX 3080)](docs/assets/live_dashboard_smoke32m.png)
*Zero-dependency live training dashboard (`runs/<run_name>/dashboard.html`, auto-refreshing every 15s) from a ~10-minute `ModernGPT-32M` smoke run on a Windows desktop RTX 3080 (`43,728 tok/s`, `1.95 GB` peak VRAM, `1.3753` held-out 5-genre BPB).*

---

## Key Technical Highlights

- **PreTrainBench-Validated Architecture (`ModernGPT`):** Qwen3/Astra-shaped dense decoder with **Grouped-Query Attention (GQA)**, **Per-Head QK-RMSNorm**, **RoPE (`base=100k`) with per-document position resets**, **Intra-Document Causal Attention Masking**, **Layer-0 Value Residuals**, **Head-wise Sigmoid Attention Output Gates**, and **SwiGLU MLPs**.
- **10 GB RTX 3080 VRAM Engineering (`3.18 GB`–`3.84 GB` Live-Measured Peak):** Checkpointed **Chunked Linear Cross-Entropy**, native Windows C++ **FlashAttention-2** (`repeat_interleave` GQA + fused `F.rms_norm`), and gradient checkpointing run `ModernGPT-139M` at **`~16,800 tok/s` (`3.18 GB` Stage-1 / `3.84 GB` Stage-2 VRAM)**—fitting comfortably inside a Windows 10/11 desktop RTX 3080 even when Windows WDDM reserves ~4.2 GB for desktop displays.
- **Lossless `49,152`-Vocab Digit-Split Byte-Level BPE:** Exact UTF-8 byte-for-byte lossless reconstruction with individual `0–9` digit splitting (~4.0 UTF-8 bytes/token) and native Hugging Face `AutoTokenizer` export.
- **Hybrid `NorMuon + Fused AdamW` + Zero-VRAM CPU FP32 EMA:** Orthogonalizes separate 2D internal projection matrices via 5-step BF16 Newton-Schulz (`NorMuon`), paired with **Warmup-Stable-Decay (`1 - sqrt`)** scheduling, **Stage-2 Enrichment Data Annealing**, **progressive `1024 -> 2048` context extension**, and **CPU-resident FP32 EMA shadow weights**.
- **Strict Decontamination & Honest Dual Evaluation:** 13-gram word overlap + 50-byte chunk decontamination against benchmark test splits before sharding. Exports self-contained offline Hugging Face `AutoModelForCausalLM` checkpoints and compares head-to-head against official `openai-community/gpt2` (`124M`) and `gpt2-medium` (`355M`) on **5-Genre BPB (Science, Code, Encyclopedia, News, Fiction)**, **WikiText-2 / WikiText-103**, **LAMBADA**, and **HellaSwag / PIQA / ARC / WinoGrande / SciQ**.

---

## Running Locally on Your Windows Desktop (RTX 3080) Overnight

Open **Windows PowerShell** in this repository (`c:\Users\akash\Documents\Code\PreTrain`):

### Step 1: One-Time Environment Setup (~2 minutes)
Creates an isolated `.venv` (leaving your global Python/Anaconda untouched) with CUDA-enabled PyTorch 2.x:
```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\setup_windows.ps1
```

### Step 2: 5-Minute End-to-End Smoke Test (Recommended Before Bed)
Streams 30M real multi-genre tokens, trains the `49,152` lossless BPE tokenizer, trains `ModernGPT-32M`, verifies PreTrainBench's lossless/causality checks, and runs a quick head-to-head comparison against `gpt2`:
```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\run_smoke_test.ps1
```

### Step 3: Launch the Overnight RTX 3080 Flagship Run (`ModernGPT-139M`)
```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\run_overnight_3080.ps1 -TargetHours 9.0
```
**What happens automatically while you sleep:**
1. **Windows Sleep Guard:** Temporarily calls `SetThreadExecutionState` so Windows never goes into idle standby mid-run (your monitor can still power off normally; default sleep behavior restores automatically on exit).
2. **Data Prep & Decontamination (~10–15 mins on first run):** Streams our 7-source open 5-genre mix from Hugging Face, reserves deterministic hash-bucketed 5-genre validation/test sets, strips any 13-gram or 50-byte benchmark overlaps, trains the `49,152` BPE tokenizer, and writes globally pack-permuted `.bin` shards (`~880M` unique tokens, `~1.8 GB` on disk; use `--preset extended_3080` for multi-night `2.45B`-token runs).
3. **Wall-Clock-Calibrated Pre-Training (`TargetHours`):** Measures your RTX 3080's sustained `tokens/sec` after warmup and schedules the **final 18% WSD Stage-2 enrichment cooldown + `1024 -> 2048` context extension** so training finishes right on schedule.
4. **Raw vs. CPU-EMA Showdown & HF Export:** Evaluates both raw and CPU FP32 EMA weights on 5-genre validation BPB, exports the winner to `runs\stage1_139m_overnight_3080\final_model\`, and verifies offline `AutoModelForCausalLM` reload + strict causality.
5. **Full Benchmark Report:** Runs `eval.py` against official OpenAI `gpt2` (`124M`) and `gpt2-medium` (`355M`), saving your full side-by-side results table to:
   - `runs\stage1_139m_overnight_3080\eval_report.md`
   - `runs\stage1_139m_overnight_3080\eval_results.json`

*(If interrupted at any point, simply re-run the exact same command—`--resume auto` picks up seamlessly from the latest 500-step checkpoint!)*

### Step 4: Generate Text From Your Trained Model
Interactive multi-prompt mode (loads the model onto your GPU once):
```powershell
.\.venv\Scripts\python.exe generate.py --interactive
```
Or single-prompt CLI generation:
```powershell
.\.venv\Scripts\python.exe generate.py --prompt "In thermodynamics, the second law states that" --temperature 0.7 --repetition-penalty 1.15
```

---

## Stage 1 Local Proof Results (`ModernGPT-139M`, 9 Hours on Desktop RTX 3080)

Trained from scratch in **9.01 hours** on a single Windows desktop RTX 3080 (`581.2M` tokens, `3.84 GB` peak VRAM) across 100% open, strictly decontaminated data. Full report in [`docs/STAGE1_RESULTS.md`](docs/STAGE1_RESULTS.md):

| Benchmark Metric | `ModernGPT-139M` (Ours, `0.58B` tok) | OpenAI `GPT-2 Small` (`124M`, `~9B` tok) | OpenAI `GPT-2 Medium` (`355M`, `~9B` tok) |
| :--- | :---: | :---: | :---: |
| **External Zero-Shot Avg (`0-100` ↑, 6 tasks)** | **14.89** | 14.56 | 19.78 |
| **HellaSwag / SciQ / ARC-Challenge (`%` ↑)** | **37.8% / 49.8% / 21.4%** | 36.0% / 47.6% / 20.0% | 42.0% / 53.4% / 23.4% |
| **Held-Out 5-Genre Weighted BPB (`↓`)** | **0.9593** | 1.0910 | **0.9564** |
| **Held-Out Code / Fiction / Encyclopedia BPB (`↓`)** | **0.6473** / **1.2253** / 1.0354 | 1.1180 / 1.3425 / **1.0254** | 0.9032 / 1.1807 / 0.9281 |
| **WikiText-2/103 BPB (`↓`) / LAMBADA Acc (`%` ↑)** | 1.1093 / 25.93% | **1.0224 / 32.21%** | 0.9264 / 41.84% |

*At `15.5x` fewer tokens (`0.58B` vs `~9B`), `ModernGPT-139M` already beats `GPT-2 Small` on external zero-shot reasoning (`14.89` vs `14.56`) and matches `GPT-2 Medium` on 5-genre BPB (`0.9593` vs `0.9564`).*

---

## Model Scaling Ladder (`configs/`)

| Config | Total Params | Target Tokens | Target Hardware | Purpose |
| :--- | :---: | :---: | :--- | :--- |
| `configs/smoke_32m.yaml` | 31.8M | 30M | Desktop RTX 3080 (~3 min) | End-to-end verification |
| `configs/stage1_139m_overnight_3080.yaml` | 138.6M | ~600M/night (or `-TargetHours`) | Desktop RTX 3080 (overnight) | Local proof (`3.18–3.84 GB` VRAM); multi-night `--resume auto` scales to 2.4B+ |
| `configs/stage2_372m_cloud.yaml` | 372M | 15B | 8x H100 SXM (~2.5 hrs) | Beats GPT-2 Medium (355M) & Large (774M) |
| `configs/stage3_810m_8xh100.yaml` | 810M | 30B | 8x H100 SXM (~10.5 hrs) | Surpasses GPT-2 XL (1.55B) efficiently |
| `configs/stage4_1.6b_8xh100.yaml` | 1.62B | 35B | 8x H100 SXM (~23 hrs) | Full 1.6B scale domination over GPT-2 XL |
| `configs/stage5_2.5b_astra_parity.yaml` | 2.54B | 51.4B | 16x H100 / 8x B200 (~24 hrs) | PreTrainBench #1 BPB (`1121-001205-9804`) geometry parity |

---

## Pushing to Your Personal GitHub Repository

1. Create a new empty repository on GitHub (e.g. `https://github.com/<your-username>/PreTrain.git` — **do not** check "Add a README" or `.gitignore`, since this repo already has them).
2. Run in PowerShell:
```powershell
git remote add origin https://github.com/<your-username>/PreTrain.git
git branch -M main
git push -u origin main
```

---

## Running Unit Tests
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
