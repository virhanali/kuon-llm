# Kuon 1.1 — Master Strategy & Engineering Roadmap

**Last updated:** 2026-12-04  
**Brand / Naming Rule:** Always **`Kuon 1.1`** (never use "Pro" suffix).  
**North Star Goal:** Build a personal & business bilingual (ID/EN) coding + proactive agentic AI system that **replaces a $40/month cloud AI subscription**, matches/beats **Claude Haiku 5.5 Max** on verified repo-level coding & E2E workflows, keeps **production data 100% private & protected**, and runs within **≤ $40/month** serving cost.

---

## 1. Verified Baseline & Benchmark Evidence (Completed)

### 1.1 Kuon 1.1 — `Qwen/Qwen3.5-9B` (CPU / Edge Executor)
- **Kaggle Release (`ready`):** `https://www.kaggle.com/datasets/virhanali/kuon-1-1-qwen35-9b`
- **Artifacts:** `kuon-1.1-qwen35-9b-Q4_K_M.gguf` (5.68 GB), `IQ4_XS.gguf` (5.29 GB), LoRA adapter, `rich_teacher_pairs.jsonl` (149 ID/EN dialogues), `eval_report.json`.
- **Metrics:** MBPP `/no_think` `27/50 (54.0%) → 29/50 (58.0%)`, identity `3/3`, warm ID/EN (`avg_chars=662.0`).
- **Role:** Fast CPU VPS (16 GB RAM) deployment and fast Executor in `PlannerExecutorRouter`.

### 1.2 Kuon 1.1 — `Qwen/Qwen3.8-27B` (Stage 1 Agentic RFT + Opsi 2 Live Benchmark)
- **Kaggle LoRA Release (`ready`):** `https://www.kaggle.com/datasets/virhanali/kuon-1-1-qwen38-27b` (`159.5 MB` LoRA `r=16, alpha=32`, language layers only).
- **Kaggle Opsi 2 Benchmark Report (`ready`):** `https://www.kaggle.com/datasets/virhanali/kuon-1-1-benchmark-report` (local copy: `logs/kuon11_opsi2_benchmark_report.json`).
- **Training Run (Colab NVIDIA L4 24 GB):** 1,473 samples (`300` SWE-smith `resolved=True` compacted multi-turn + `380` Hermes reasoning tool-use + `447` rich ID/EN + `96` identity + `250` MBPP). Loss `2.394 → 0.6127`, token accuracy `59.4% → 85.94%`.
- **Verified Head-to-Head Results (Single 4-bit NF4 Load + `disable_adapter()` Toggle):**

| Evaluation | Base `Qwen3.8-27B` | `Kuon 1.1` (27B LoRA) | Takeaway |
|---|---:|---:|---|
| **Part A: 8 Multi-File Repo Bug-Fix (Visible + Hidden Pytest, N=1)** | `5/8 (62.5%)` | **`7/8 (87.5%)`** | **+25.0 pts gain!** Solved `cron_window_matcher` & `markdown_table_diff` where Base failed |
| **Part B: 15 Held-Out MBPP (`/no_think`)** | `11/15 (73.3%)` | **`11/15 (73.3%)`** | Zero regression in non-thinking mode |
| **Part B: 15 Held-Out MBPP (`enable_thinking=True`, cap 1152)** | — | `1/15 (6.7%)` *(47 min)* | **Critical catch:** 100% `/no_think` training caused `<think>` stop-drift + token cap truncation |

### 1.3 Kuon 1.1 — `Qwen/Qwen4-35B-A3B-FP8` (Stage 2A Native FP8 SFT Completed on Modal H200)
- **Kaggle LoRA Release:** `https://www.kaggle.com/datasets/virhanali/kuon-1-1-qwen4-35b-a3b` (local backup: `checkpoints/kuon-1.1-qwen4-35b-a3b-lora/lora_sft_backup/`, `74 MB` `adapter_model.safetensors`).
- **Training Run (Modal NVIDIA H200 150 GB, `deploy/modal_train_qwen4.py`):** 1,517 samples (`280` SWE-smith + `380` Hermes (`374` with `<think>`) + `60` Proactive Exa/Browser/Safety + `447` rich ID/EN + `70` identity + `280` MBPP 50/50 `/no_think` & `<think>`), authentic Qwen4 protocol tokens (`reasoning_content` → `248068`/`248069`), `19.17M` trainable params (`0.034%`) on 10 native BF16 targets, `adamw_torch_fused`, 95 steps in **19m 30s (~$1.48)**: loss **`3.614 → 1.483`**, token accuracy **`51.4% → 67.9%`**.
- **Harness Upgraded (`$0 GPU`):** Parallel `BestOfNVerifier` (`ThreadPoolExecutor`, `--workers 4`), multi-language instant syntax rollback (`Python`, `JSON`, `Go`, `PHP`), read-only git tools (`git_status`, `git_diff`, `git_log`), and automatic verified RFT trace recorder (`~/.kuon/traces/rft_traces.jsonl`).
- **Verified Mini AA-Style Head-to-Head (`deploy/modal_vllm_qwen4.py`, 1× H100 vLLM FP8 + `--enable-lora`, 396.8s total ≈ `$0.435`, report: `logs/kuon11_qwen4_aa_mini_benchmark.json`):**
  - **8 Multi-File Repo Bug-Fix (visible+hidden `pytest`, N=1):** Base `6/8 (75.0%)` → **`Kuon 1.1` `7/8 (87.5%)`** (**+12.5 pts!** Solved `erp_tax_rounding` & `cron_window_matcher` in 10–15s/task ≈ **10× faster** than dense 27B; ~$0.014/task!).
  - **MBPP Thinking Mode (`reasoning_effort="low"`):** Base `10/15 (66.7%)` → **`Kuon 1.1` `10/15 (66.7%)`** (thinking collapse `1/15` completely fixed!).
  - **MBPP `/no_think`:** Base `14/20 (70.0%)` → `Kuon 1.1` `12/20 (60.0%)` (-2 tasks; trim short MBPP weight in Kuon 1.2).
  - **15 STEM/Math Reasoning:** Base `15/15 (100%)` → **`Kuon 1.1` `15/15 (100%)`** (zero IQ degradation).
  - **10 AA-Omniscience Calibration / Identity / Safety / Tool-Call:** **`10/10`, `3/3`, `1/1`, `3/3` (100%)**.
  - **Throughput:** **`263.8 tok/s`** aggregate (`59.6s` for all 75 evals + 8 multi-file repos!).

### 1.3B Kuon 1.1 — `Qwen/Qwen4-35B-A3B-FP8` Clean Frontier 4K (NEW CHAMPION — Assistant-Only Loss Verified)
- **Modal Volume Artifact:** `/vol/out/qwen4-35b-a3b/kuon11_clean_frontier_lora` (`r=16, alpha=32, lr=8e-6`, `max_len=4096`, `0` truncation).
- **Training Run (Modal H200, `deploy/modal_train_kuon12.py::train_kuon12_h200`):** 1,110 clean un-truncated samples (`glm52_kimi_k3_verified: 360`, `kimi_k3_coding_debug: 260`, `nvidia_finance_agent: 160`, `kuon_rich_id_en: 149`, `glm_5_4: 78`, `kuon_proactive_safety_audit: 60`, `kuon_identity: 40`, `kimi_k3_1_pro: 3`), official `Qwen4ChatEncoder.render_tokens_and_labels()` **assistant-only loss (`55.9%` trainable tokens)**, 70 steps in **19m 28s**: `train_loss=0.835`, final step loss **`0.7796`**.
- **Verified Head-to-Head (`logs/kuon11_clean_4k_aa_mini_benchmark.json`, H100 vLLM FP8, 372.8s ≈ `$0.409`):**
  - **Repo Agentic E2E (N=1):** **`7/8 (87.5%)`** (+12.5 pts vs Base `6/8`; solved `event_journal_balance` & `erp_tax_rounding`!).
  - **Repo Agentic E2E (Parallel Best-of-4 TTS):** **`8/8 (100.0%)`** — first 100% pass across all 8 multi-file repos (`cron_window_matcher` rescued with `2/4` passing candidates!).
  - **MBPP `/no_think`:** **`15/20 (75.0%)`** — cured v1's dip (`12/20`) and **beat Base (`14/20`) by +5.0 pts**!
  - **MBPP Thinking (`reasoning_effort="low"`):** **`11/15 (73.3%)`** (`13/15` non-empty) — **beat both Base and v1 (`10/15`) by +6.6 pts**!
  - **STEM / Calibration / Safety / Tool:** **`15/15 (100%)` · `10/10 (100%)` · `1/1` · `3/3`** (`identity: 2/3`, minor phrasing note).
  - **Team HTML Report:** `reports/kuon11_experiment_report.html` (generated via `scripts/generate_experiment_report.py`; overnight pipeline in `scripts/overnight_experiment.py`).

### 1.4 Critical Engineering Lessons Learned (Must Enforce in Phase 2)
1. **Never train hybrid thinking models on 0% `<think>...</think>` data:** Always mix **25–30% verified `<think>...</think>` reasoning traces** so both `/no_think` fast mode and `enable_thinking=True` deep reasoning mode stay crisp and close `</think>` cleanly.
2. **Dense 27B is too slow for parallel Test-Time Scaling (N=4–8):** On L4 24 GB, 1 dense 27B agentic run takes ~2 min. Moving to a **~3B–3.8B active MoE** gives a **4–6× speedup**, making `BestOfNVerifier` (N=4–8) practical for daily coding.
3. **Never use default `prepare_model_for_kbit_training()` on 27B+ in 24 GB VRAM:** It upcasts `embed_tokens` + `lm_head` to FP32 (+5.1 GB VRAM OOM). Freeze in `bf16` + `gradient_checkpointing_enable()` + `enable_input_require_grads()` + `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
4. **Always set `USE_KERNELS=0` / offline cache after download on Colab** to avoid HF Hub 429 rate-limits on `kernels-community/mamba-ssm`.
5. **Multi-bug repo tasks need `max_steps=12–16`** (8 steps was just shy on `erp_tax_rounding`'s 3 separate bugs).

---

## 2. Base Model Decision (December 2026 Research)

| Candidate (Verified HF, Apache 2.0, `gated=False`) | Active / Stored Params | AA Intelligence Index | Coding / Agentic | Serving Fit (≤$40/mo) | Verdict |
|---|---|---:|---|---|---|
| **`Qwen/Qwen4-35B-A3B`** *(Primary Choice)* | **~3–3.8B active** / ~56.8B stored (35B MoE + 20.5B PLE + 2B MTP) | **25** | **DeepSWE 61.8**, 1M ctx, QSA + HC + PLE + MTP | 1× GPU 24 GB + 48–64 GB RAM (offload PLE to RAM via `llama.cpp`/Unsloth) | **WINNER** — strongest intelligence, DeepSWE, & Indonesian/English fluency |
| **`thinkingmachines/Inkling-2-Mini`** *(Full-VRAM Fallback)* | **~3.4B active** / 26.4B stored (Looped MoE) | 20.1 | SWE-bench Verified **79.2%**, Pro v2 **77.9%**, DeepSWE ~48.2% | **100% fits inside 1× GPU 24 GB VRAM** (~20 GB, no RAM offload needed); trains on L4 24 GB | Best fallback if Colab A100/G4 is unavailable or pure-VRAM serving is required |
| *Reference Target: Claude Haiku 5.5 (Max)* | Cloud API (~162K reasoning tokens) | 43 | SWE-bench Pro **64.8%**, Multilingual **83.7%**, Terminal-Bench ~33% | $0.10/$0.50 (<100K), **5× jump** >100K | Beat via **MoE + GRPO + Execution-Guided TTS (N=4–8) + Exa Search** |

---

## 3. Architecture — How Kuon 1.1 Beats Haiku 5.5 Max in Daily Work

### What We Intentionally Cut (Zero Waste)
- **No trivia memorization in weights:** External/up-to-date facts, library docs, and errors are fetched live via **`exa_search`** and synthesized into Kuon 1.1's warm ID/EN voice.
- **No vision/video serving overhead in coding mode:** Text-only coding serving frees VRAM for KV-cache and parallel TTS.
- **No 162K-token blind monologues:** Short thinking steps paired with **real execution feedback** (`pytest`, `go test`, compiler, browser console).

### What We Add (3-Layer Advantage)
1. **Layer 1 — Stage 2.5 Lightweight Proactive Agentic Harness (BUILT & VERIFIED 20/20 TESTS):**
   - `kuon_agent/safety.py`: Auto-loads local workspace rules (`AGENTS.md`, `.clauderules`, `CLAUDE.md`) + **Prod Data Safety Guard** (blocks `git push`/`commit`/`clean -fdx`, destructive SQL, and mutations against prod DB/API URLs).
   - `kuon_agent/dev_tools.py`: `build_repo_map` (AST Python + Go/TS/JS/PHP), `grep_files` (`rg` + Python fallback), `find_files`, `exa_search` (stdlib Exa API), and `BrowserE2EClient` (`browse` CLI wrapper with Prod URL write guard).
   - `kuon_agent/agentic_harness.py`: `AgenticLoop` + `BestOfNVerifier` (isolated sandboxes, exact search/replace + AST syntax rollback, terminal context compaction, Test-First discipline).
   - `kuon_agent/llm.py`: `OpenAICompatEngine` (`api_key`, `enable_thinking`, `reasoning_effort`) + `PlannerExecutorRouter`.
2. **Layer 2 — Phase 2 Post-Training on `Qwen/Qwen4-35B-A3B` (or `Inkling-2-Mini` fallback):**
   - **Step 2A (Frontier Proactive Distillation SFT/RFT, ~1,500–2,000 verified traces):**
     - Teachers: **Kimi K3.1 Pro** (Index 46–47), **GLM-5.4** (loop bug-finding), **DeepSeek-V4-Pro** (MIT), **SWE-smith-trajectories** (MIT), + **149 rich ID/EN Kuon 1.1 pairs**.
     - **Mix:** **30% verified `<think>...</think>` traces** + **70% fast multi-turn traces** covering: (1) Terminal/Repo Test-First debugging, (2) Exa Search synthesis, (3) Browser E2E test-fix loops, (4) Local rules & Prod Safety refusal + local repro suggestion.
   - **Step 2B (RLVR / GRPO via `trl.GRPOTrainer`):**
     - 1–2 hours of verifiable-reward RL on sandboxed `pytest` bug-fix tasks (SWE-RL / NVIDIA Nemotron Labs recipe) to lock in self-correction and exact patch formatting.
3. **Layer 3 — Phase 3 Daily Deployment (≤ $40/month) + Local `kuon` CLI:**
   - **Serving:** 1× GPU 24 GB (RTX 4090 / L4) + 48–64 GB RAM on RunPod Serverless / Modal / Vast.ai with **10-minute idle auto-stop (scale-to-zero)**.
     - 8 hrs/day coding × 22 workdays ≈ ~45–55 active GPU hours/month × ~$0.30–$0.45/hr = **$17–$25/month**.
     - Exa Search API = **$5–$10/month**.
     - **Total: ~$22–$35/month** (under $40/month budget, 100% private).
   - **Local CLI (`kuon`):** Thin terminal entrypoint wrapping `kuon_agent/agentic_harness.py` so Kuon 1.1 runs directly inside any local repo (`fnb-backend`, `go-core-api`, `phantom-lancer`, etc.) with automatic local rule enforcement, prod guardrails, Exa search, and user-browser E2E testing.

---

## 4. Execution Order (Next Steps)

1. **Step 1 (Local, $0 GPU cost, ~15 min):** Build the local **`kuon` CLI** (`kuon_agent/cli.py`) wiring `AgenticLoop`, `BestOfNVerifier`, `OpenAICompatEngine`, `EXA_API_KEY`, and `BrowserE2EClient` — immediately usable today against any OpenAI-compatible server!
2. **Step 2 (Colab A100/G4 for `Qwen4-35B-A3B`, or L4 for `Inkling-2-Mini`):** Run Phase 2 Distillation (with **30% `<think>` traces**) + **GRPO RLVR** on sandboxed `pytest` tasks, then verify with Opsi 2 Live Benchmark (`max_steps=12`, thinking budget `4096`).
3. **Step 3 (Production Personal Deploy):** Export quantized serving artifact, deploy on 1× GPU 24 GB scale-to-zero (≤$40/mo), connect `kuon` CLI, and cancel the $40/mo cloud AI subscription.
