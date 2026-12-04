"""Modal.com one-command trainer for Kuon 1.1 on Qwen/Qwen4-35B-A3B-FP8 (H200 141GB).

Usage:
    cd /home/esb/project/kuon
    venv/bin/modal run deploy/modal_train_qwen4.py
"""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys

import modal

APP_NAME = "kuon-1-1-qwen4-train"
VOL_NAME = "kuon-1-1-vol"
REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
RUNNER_LOCAL = REPO_ROOT / "notebooks" / "kuon11_phase2_thinking_grpo_runner.py"

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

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
    .add_local_file(str(RUNNER_LOCAL), remote_path="/app/phase2_runner.py")
)


def _configure_kaggle() -> None:
    kaggle_token = os.environ.get("KAGGLE_API_TOKEN", "").strip()
    if kaggle_token:
        kd = pathlib.Path("/root/.kaggle")
        kd.mkdir(parents=True, exist_ok=True)
        (kd / "access_token").write_text(kaggle_token + "\n", encoding="utf-8")
        (kd / "access_token").chmod(0o600)


@app.function(
    image=image,
    cpu=8.0,
    memory=32768,
    volumes={"/vol": vol},
    secrets=[modal.Secret.from_name("kuon-kaggle")],
    timeout=1800,
)
def prefetch_assets(model_id: str = "Qwen/Qwen4-35B-A3B-FP8") -> dict:
    """CPU-only prefetch so H200 GPU billing is NEVER spent waiting on downloads."""
    _configure_kaggle()
    data_dir = pathlib.Path("/vol/data")
    data_dir.mkdir(parents=True, exist_ok=True)

    rich_path = data_dir / "rich_teacher_pairs.jsonl"
    if not rich_path.is_file() or rich_path.stat().st_size < 1000:
        print("[prefetch] Downloading rich_teacher_pairs.jsonl from Kaggle...", flush=True)
        subprocess.check_call(
            [
                "kaggle",
                "datasets",
                "download",
                "-d",
                "virhanali/kuon-1-1-qwen35-9b",
                "-f",
                "rich_teacher_pairs.jsonl",
                "-p",
                str(data_dir),
                "--force",
            ]
        )
        z = data_dir / "rich_teacher_pairs.jsonl.zip"
        if z.is_file():
            subprocess.check_call(["unzip", "-qo", str(z), "-d", str(data_dir)])
            z.unlink()

    mbpp_path = data_dir / "mbpp.jsonl"
    if not mbpp_path.is_file() or mbpp_path.stat().st_size < 1000:
        print("[prefetch] Preparing MBPP full dataset...", flush=True)
        from datasets import load_dataset

        ds = load_dataset("google-research-datasets/mbpp", "full")
        rows = sorted(
            [
                {
                    "task_id": r["task_id"],
                    "text": r["text"],
                    "code": r["code"],
                    "test_list": r["test_list"],
                }
                for sp in ("train", "test", "validation", "prompt")
                if sp in ds
                for r in ds[sp]
            ],
            key=lambda x: x["task_id"],
        )
        mbpp_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        print(f"[prefetch] MBPP ready: {len(rows)} tasks", flush=True)

    print(f"[prefetch] Downloading {model_id} to /vol/hf_cache (CPU-only)...", flush=True)
    from huggingface_hub import snapshot_download

    snap = snapshot_download(repo_id=model_id)
    # CPU preflight check: verify tokenizer + config + Qwen4 protocol encoding BEFORE booting H200!
    from transformers import AutoConfig, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    test_ids = tok.apply_chat_template(
        [
            {"role": "system", "content": "You are Kuon 1.1."},
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "reasoning_content": "Short plan.", "content": "Hello!"},
        ],
        tokenize=True,
        add_generation_prompt=False,
        enable_thinking=True,
        preserve_thinking=True,
    )
    print(f"[prefetch] CPU preflight OK: arch={cfg.architectures} test_tokens={len(test_ids)}", flush=True)
    vol.commit()
    print(f"[prefetch] Cached cleanly at {snap}", flush=True)
    return {"snapshot": snap, "rich_bytes": rich_path.stat().st_size, "mbpp_bytes": mbpp_path.stat().st_size, "test_tokens": len(test_ids)}


@app.function(
    image=image,
    gpu="H200",
    cpu=8.0,
    memory=65536,
    volumes={"/vol": vol},
    secrets=[modal.Secret.from_name("kuon-kaggle")],
    timeout=2400,
)
def train_kuon11_qwen4(
    model_id: str = "Qwen/Qwen4-35B-A3B-FP8",
    epochs: float = 1.0,
    grpo_steps: int = 20,
    lr: float = 2e-5,
    kaggle_slug: str = "virhanali/kuon-1-1-qwen4-35b-a3b",
) -> dict:
    _configure_kaggle()
    vol.reload()
    data_dir = pathlib.Path("/vol/data")
    out_dir = pathlib.Path("/vol/out/qwen4-35b-a3b")
    out_dir.mkdir(parents=True, exist_ok=True)
    rich_path = data_dir / "rich_teacher_pairs.jsonl"
    mbpp_path = data_dir / "mbpp.jsonl"

    # Run Phase 2 SFT + GRPO + Dual-Mode Eval + Kaggle upload
    cmd = [
        sys.executable,
        "-u",
        "/app/phase2_runner.py",
        "--model",
        model_id,
        "--rich-path",
        str(rich_path),
        "--mbpp-path",
        str(mbpp_path),
        "--out-dir",
        str(out_dir),
        "--lr",
        str(lr),
        "--epochs",
        str(epochs),
        "--grpo-steps",
        str(grpo_steps),
        "--kaggle-slug",
        kaggle_slug,
    ]
    print("[modal] Running:", " ".join(cmd), flush=True)
    try:
        subprocess.check_call(cmd)
    finally:
        vol.commit()

    report_path = out_dir / "kaggle_release" / "eval_report.json"
    if report_path.is_file():
        return json.loads(report_path.read_text(encoding="utf-8"))
    return {"status": "completed_without_report"}


@app.local_entrypoint()
def main(
    model: str = "Qwen/Qwen4-35B-A3B-FP8",
    epochs: float = 1.0,
    grpo_steps: int = 20,
    lr: float = 2e-5,
    kaggle_slug: str = "virhanali/kuon-1-1-qwen4-35b-a3b",
) -> None:
    print("[modal] Step 1/2: CPU-only asset & model prefetch...", flush=True)
    pref = prefetch_assets.remote(model_id=model)
    print(f"[modal] Prefetch done: {pref}", flush=True)
    print("[modal] Step 2/2: H200 training + GRPO + eval...", flush=True)
    report = train_kuon11_qwen4.remote(
        model_id=model,
        epochs=epochs,
        grpo_steps=grpo_steps,
        lr=lr,
        kaggle_slug=kaggle_slug,
    )
    out_local = REPO_ROOT / "logs" / "kuon11_qwen4_35b_a3b_eval_report.json"
    out_local.parent.mkdir(parents=True, exist_ok=True)
    out_local.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[modal] Saved local report to {out_local}")
    after = report.get("after", {})
    print(
        f"[modal] SUMMARY: mbpp_nt={after.get('mbpp_no_think')} | "
        f"mbpp_think={after.get('mbpp_thinking')} (closed={after.get('thinking_closed_rate')}) | "
        f"id={after.get('identity_pass')} | safety={after.get('safety_pass')} | "
        f"tool={after.get('agentic_tool_pass')}"
    )
