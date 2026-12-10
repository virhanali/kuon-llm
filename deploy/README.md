# Kuon 1 (`Nanbeige4.3-3B` via llama-server) — VPS production

Production Kuon 1 runs on a 2 vCPU / 7.5 GiB VPS: `llama-server` serves the
Nanbeige4.3-3B `Q4_K_M` GGUF on `127.0.0.1:8081` (`deploy/kuon-llama.service`,
`-t 2 -c 4096 --cache-ram 256`, `MemoryMax=4500M`) and `kuon_agent` serves the
OpenAI-compatible API on `127.0.0.1:8000` (`deploy/kuon-studio.service`,
`--engine llama-server --llama-url http://127.0.0.1:8081`).

```bash
NANBEIGE_GGUF_URL="https://.../Nanbeige4.3-3B-Q4_K_M.gguf" bash deploy/setup-vps.sh
curl -s 127.0.0.1:8000/api/kuon/health   # {"status":"ok","model":"kuon-1",...}
```

Manual steps: [vps.md](vps.md). Thinking mode stays off on the VPS.
The sections below are the older Kuon 1.1 GPU training/serving research,
kept for reference — they are not the Kuon 1 VPS path.

---

# Kuon 1.1 (`Qwen/Qwen4-35B-A3B`) — Training & ≤ $40/mo Serving Guide

## 1. Training `Kuon 1.1` Directly on `Qwen/Qwen4-35B-A3B-FP8`
- **Trained Release Ready:** `https://www.kaggle.com/datasets/virhanali/kuon-1-1-qwen4-35b-a3b` (local backup: `checkpoints/kuon-1.1-qwen4-35b-a3b-lora/lora_sft_backup/`, `74 MB` LoRA `r=16, alpha=32` on 10 native BF16 targets, 95 SFT steps on Modal NVIDIA H200, loss `3.614 → 1.483`, `token_acc 67.9%`).
- **One-Command Modal Launcher (CPU-only prefetch + H200 native FP8, ~19 min SFT ≈ ~$1.48):**
```bash
cd /home/esb/project/kuon
venv/bin/modal secret create kuon-kaggle "KAGGLE_API_TOKEN=$(cat ~/.kaggle/access_token)" --force
venv/bin/modal run deploy/modal_train_qwen4.py --grpo-steps 0
```
*(Tip: keep `--grpo-steps 0` for pure SFT; use vLLM FP8 with CUDA graphs for fast inference/eval rather than `transformers.generate()`.)*

### Alternative One-Command Launcher (RunPod / Vast.ai H100/H200)
```bash
export KAGGLE_API_TOKEN="<your-kaggle-token>"
mkdir -p ~/.kaggle && printf '%s\n' "$KAGGLE_API_TOKEN" > ~/.kaggle/access_token && chmod 600 ~/.kaggle/access_token

pip install -q -U "git+https://github.com/huggingface/transformers.git" peft trl accelerate datasets kaggle sentencepiece protobuf

mkdir -p /workspace/kuon11_qwen4/{script,data,out}
kaggle datasets download -d virhanali/kuon-27b-script -p /workspace/kuon11_qwen4/script --unzip --force
kaggle datasets download -d virhanali/kuon-1-1-qwen35-9b -f rich_teacher_pairs.jsonl -p /workspace/kuon11_qwen4/data --force
cd /workspace/kuon11_qwen4/data && [ -f rich_teacher_pairs.jsonl.zip ] && unzip -qo rich_teacher_pairs.jsonl.zip && rm -f rich_teacher_pairs.jsonl.zip || true

python3 - <<'PY'
import json, pathlib
from datasets import load_dataset
ds = load_dataset("google-research-datasets/mbpp", "full")
rows = sorted(
    [{"task_id": r["task_id"], "text": r["text"], "code": r["code"], "test_list": r["test_list"]}
     for sp in ("train", "test", "validation", "prompt") if sp in ds for r in ds[sp]],
    key=lambda x: x["task_id"],
)
pathlib.Path("/workspace/kuon11_qwen4/data/mbpp.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
print("MBPP ready:", len(rows))
PY

USE_KERNELS=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python3 -u /workspace/kuon11_qwen4/script/phase2_runner.py \
  --model Qwen/Qwen4-35B-A3B-FP8 \
  --rich-path /workspace/kuon11_qwen4/data/rich_teacher_pairs.jsonl \
  --mbpp-path /workspace/kuon11_qwen4/data/mbpp.jsonl \
  --out-dir /workspace/kuon11_qwen4/out \
  --kaggle-slug virhanali/kuon-1-1-qwen4-35b-a3b
```
Outputs uploaded automatically to `https://www.kaggle.com/datasets/virhanali/kuon-1-1-qwen4-35b-a3b` (`kuon-1.1-qwen4-35b-a3b-lora.tar.gz` + `eval_report.json`).

---

## 2. Serving `Kuon 1.1` Daily at ≤ $40/month (Scale-to-Zero)

### Option A — 1× GPU 24 GB (RTX 4090 / L4) + 48–64 GB RAM (`llama-server` + Unsloth Split GGUF)
Uses `unsloth/Qwen4-35B-A3B-GGUF` `UD-IQ4_XS` (**20.52 GB MoE backbone on GPU** + **11.52 GB PLE tables in System RAM**):
```bash
# Download Unsloth UD-IQ4_XS (2 shards: 20.52GB + 11.52GB)
hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-IQ4_XS/*" --local-dir ./models/qwen4-35b-a3b

# Serve OpenAI-compatible API with PLE automatically spilled to System RAM + 32K context
llama-server \
  -m ./models/qwen4-35b-a3b/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --alias kuon-1.1 \
  --host 0.0.0.0 --port 8000 \
  --ctx-size 32768 \
  --n-gpu-layers 99 \
  --api-key "$KUON_API_KEY"
```

### Option B — Serverless vLLM / SGLang (`Qwen/Qwen4-35B-A3B-FP8` + `--enable-lora`)
On RunPod Serverless / Modal (auto-stop after 10 min idle → ~45–55 active hrs/mo ≈ **$17–$25/mo**):
```bash
vllm serve Qwen/Qwen4-35B-A3B-FP8 \
  --enable-lora \
  --lora-modules kuon-1.1=/models/kuon-1.1-qwen4-35b-a3b-lora \
  --served-model-name kuon-1.1 \
  --max-model-len 65536 \
  --api-key "$KUON_API_KEY" \
  --port 8000
```

---

## 3. Connect Local `kuon` CLI (Daily Driver)
```bash
export PATH="/home/esb/project/kuon/bin:$PATH"
export KUON_API_BASE="http://<your-gpu-host>:8000/v1"
export KUON_API_KEY="<your-api-key>"
export KUON_MODEL="kuon-1.1"
export EXA_API_KEY="<your-exa-key>"

# Verify local workspace rules + AST repo map
kuon --repo /home/esb/project/esb/go-core-api --show-rules
kuon --repo /home/esb/project/esb/go-core-api --show-map

# Run proactive bug-fix with Parallel Best-of-N Execution Verifier (TTS) + Auto RFT Trace Recording
kuon --repo . --tts 4 --workers 4 --verify "pytest -q" --thinking "Fix failing checkout calculation tests"
```
