"""Modal launcher for Kuon 1.2 Frontier Multi-Teacher Distillation (Kimi K3.1 Pro + GLM-5.4 + NVIDIA Nemotron).

Budget-safe 2-stage flow:
  Step 1 (CPU-only, ~$0.02): Builds & verifies `/vol/data/kuon12_frontier_sft.jsonl` from HuggingFace/NVIDIA.
  Step 2 (H200 native FP8, ~21-24 min ≈ ~$1.65-$1.85): Trains `r=32` LoRA (`kuon12_frontier_lora`) + uploads to Kaggle.

Usage:
    cd /home/esb/project/kuon
    venv/bin/modal run deploy/modal_train_kuon12.py
"""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys

import modal

APP_NAME = "kuon-1-2-frontier-distill"
VOL_NAME = "kuon-1-1-vol"
REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
RUNNER_LOCAL = REPO_ROOT / "notebooks" / "kuon12_frontier_distill_runner.py"

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=False)

# Reuses 100% of cached layers from modal_train_qwen4.py (zero pip rebuild!)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "unzip", "curl")
    .pip_install(
        "torch>=2.7.0",
        "triton>=3.3.0",
        "accelerate>=1.6.0",
        "peft>=0.15.0",
        "trl>=0.17.0",
        "datasets>=3.4.0",
        "kaggle>=1.7.0",
        "hf_transfer>=0.1.9",
        "hf_xet>=1.1.0",
        "huggingface_hub>=0.30.0",
        "sentencepiece",
        "protobuf",
        "pillow",
    )
    .run_commands(
        "pip install --no-cache-dir -U git+https://github.com/huggingface/transformers.git",
        "python -c \"import transformers; from transformers.models.qwen4_moe import Qwen4MoeForConditionalGeneration; print('transformers OK:', transformers.__version__)\"",
    )
    .pip_install("six")
    .pip_install("tiktoken", "xgrammar")
    .env(
        {
            "HF_HOME": "/vol/hf_cache",
            "HF_XET_HIGH_PERFORMANCE": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "USE_KERNELS": "0",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    .add_local_file(str(RUNNER_LOCAL), remote_path="/app/kuon12_runner.py")
)


def _configure_kaggle() -> None:
    tok = os.environ.get("KAGGLE_API_TOKEN", "").strip()
    if tok:
        kd = pathlib.Path("/root/.kaggle")
        kd.mkdir(parents=True, exist_ok=True)
        (kd / "access_token").write_text(tok + "\n", encoding="utf-8")
        (kd / "access_token").chmod(0o600)


@app.function(
    image=image,
    cpu=8.0,
    memory=32768,
    volumes={"/vol": vol},
    secrets=[modal.Secret.from_name("kuon-kaggle")],
    timeout=1200,
)
def build_kuon12_dataset_cpu(force_rebuild: bool = True) -> dict:
    vol.reload()
    corpus = pathlib.Path("/vol/data/kuon11_clean_4k_sft.jsonl")
    if force_rebuild and corpus.is_file():
        corpus.unlink()
    cmd = [
        sys.executable,
        "-u",
        "/app/kuon12_runner.py",
        "--build-only",
        "--rich-path",
        "/vol/data/rich_teacher_pairs.jsonl",
        "--corpus-path",
        str(corpus),
    ]
    out = subprocess.check_output(cmd, text=True)
    print(out, flush=True)
    vol.commit()
    last_line = [ln for ln in out.splitlines() if ln.strip().startswith("{")][-1]
    return json.loads(last_line)


@app.function(
    image=image,
    gpu="H200",
    cpu=8.0,
    memory=65536,
    volumes={"/vol": vol},
    secrets=[modal.Secret.from_name("kuon-kaggle")],
    timeout=2100,
)
def train_kuon12_h200(
    lora_r: int = 16,
    lr: float = 8e-6,
    epochs: float = 1.0,
    max_len: int = 4096,
    kaggle_slug: str = "virhanali/kuon-1-1-qwen4-35b-a3b",
) -> dict:
    _configure_kaggle()
    vol.reload()
    cmd = [
        sys.executable,
        "-u",
        "/app/kuon12_runner.py",
        "--model",
        "Qwen/Qwen4-35B-A3B-FP8",
        "--corpus-path",
        "/vol/data/kuon11_clean_4k_sft.jsonl",
        "--out-dir",
        "/vol/out/qwen4-35b-a3b",
        "--lora-r",
        str(lora_r),
        "--lr",
        str(lr),
        "--epochs",
        str(epochs),
        "--max-len",
        str(max_len),
        "--kaggle-slug",
        kaggle_slug,
    ]
    print("[modal-kuon11-clean] Running:", " ".join(cmd), flush=True)
    try:
        subprocess.check_call(cmd)
    finally:
        vol.commit()
    sum_path = pathlib.Path("/vol/out/qwen4-35b-a3b/kaggle_release_kuon11_clean/training_summary.json")
    return json.loads(sum_path.read_text(encoding="utf-8")) if sum_path.is_file() else {"status": "done"}


@app.local_entrypoint()
def main(lora_r: int = 16, lr: float = 8e-6, epochs: float = 1.0, max_len: int = 4096, build_only: bool = False) -> None:
    print("[modal-kuon11-clean] Step 1/2: Building clean 4K frontier dataset on CPU ($0 GPU)...", flush=True)
    stats = build_kuon12_dataset_cpu.remote(force_rebuild=True)
    print(f"[modal-kuon11-clean] Dataset ready: {json.dumps(stats, indent=2)}", flush=True)
    assert stats.get("total", 0) >= 500, f"Dataset too small: {stats}"
    if build_only:
        return

    print("[modal-kuon11-clean] Step 2/2: Training Clean Kuon 1.1 on H200 native FP8...", flush=True)
    summary = train_kuon12_h200.remote(lora_r=lora_r, lr=lr, epochs=epochs, max_len=max_len)
    out_local = REPO_ROOT / "logs" / "kuon11_clean_4k_training_summary.json"
    out_local.parent.mkdir(parents=True, exist_ok=True)
    out_local.write_text(json.dumps({"dataset": stats, "training": summary}, indent=2), encoding="utf-8")
    print(f"[modal-kuon11-clean] Saved summary: {out_local}", flush=True)
