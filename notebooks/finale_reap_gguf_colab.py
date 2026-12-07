"""Colab / Cloud GPU one-shot pipeline: Merge Kuon 1.1 LoRA + REAP Prune + Split GGUF (--no-ple).

Produces a compact 4-bit (or 3-bit) Kuon 1.1 Finale GGUF shard (~5.6-7.7 GiB) that runs
inside an 8 GB RAM / 4 vCPU VPS when paired with Unsloth's lazy-mmap PLE table (`10.73 GiB`).

Usage on Colab (A100 High-RAM or L4 High-RAM):
    !git clone -q https://github.com/virhanali/kuon-llm /content/kuon-repo
    !python -u /content/kuon-repo/notebooks/finale_reap_gguf_colab.py \
        --target-experts 64 --quant IQ4_XS --adapter-from-kaggle
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
import urllib.request
from pathlib import Path

WORK = Path("/tmp/kuon_reap")
LLAMA_TAG = "b12977"


def sh(cmd: str, check: bool = True) -> subprocess.CompletedProcess:
    print(f"$ {cmd}", flush=True)
    proc = subprocess.run(cmd, shell=True, text=True)
    if check and proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {cmd}")
    return proc


def get_kaggle_token() -> str:
    try:
        from google.colab import userdata

        return (userdata.get("KAGGLE_API_TOKEN") or "").strip()
    except Exception:
        return os.environ.get("KAGGLE_API_TOKEN", "").strip()


def fetch_adapter(dest: Path) -> Path:
    token = get_kaggle_token()
    assert token, "KAGGLE_API_TOKEN is required (Colab Secrets or env)"
    Path("/root/.kaggle").mkdir(parents=True, exist_ok=True)
    Path("/root/.kaggle/access_token").write_text(token + "\n", encoding="utf-8")
    os.chmod("/root/.kaggle/access_token", 0o600)
    sh("pip -q install -U kaggle")
    dest.mkdir(parents=True, exist_ok=True)
    sh(f"kaggle datasets download -d virhanali/kuon-1-1-qwen4-35b-a3b -p {dest} --unzip -q")
    found = sorted(dest.rglob("adapter_config.json"))
    assert found, f"adapter_config.json not found in {dest}"
    return found[0].parent


def prepare_llama_cpp(repo_root: Path) -> Path:
    llama_dir = WORK / "llama.cpp"
    if not llama_dir.is_dir():
        sh(f"git clone --depth 1 --branch {LLAMA_TAG} https://github.com/ggml-org/llama.cpp {llama_dir}")
        patch_sh = repo_root / "scripts" / "patch_llama_looped_qwen4.sh"
        if patch_sh.is_file():
            sh(f"bash {patch_sh} {llama_dir}")
    quant_bin = llama_dir / "build" / "bin" / "llama-quantize"
    if not quant_bin.is_file():
        sh(
            f"cmake -S {llama_dir} -B {llama_dir}/build -DGGML_CUDA=OFF -DLLAMA_CURL=OFF "
            "-DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF"
        )
        sh(f"cmake --build {llama_dir}/build --target llama-quantize llama-imatrix llama-server -j 4")
    return llama_dir


def download_ple_table(out_dir: Path) -> Path:
    from huggingface_hub import hf_hub_download

    out_dir.mkdir(parents=True, exist_ok=True)
    path = hf_hub_download(
        repo_id="unsloth/Qwen4-35B-A3B-GGUF",
        filename="engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file",
        local_dir=str(out_dir),
    )
    return Path(path)


def smoke_test_server(llama_dir: Path, model_gguf: Path, ple_file: Path) -> dict:
    bin_dir = llama_dir / "build" / "bin"
    env = {**os.environ, "LD_LIBRARY_PATH": f"{bin_dir}:{os.environ.get('LD_LIBRARY_PATH', '')}"}
    cmd = [
        str(bin_dir / "llama-server"),
        "-m", str(model_gguf),
        "--ple", str(ple_file),
        "-ot", "per_layer_token_embd=CPU",
        "-c", "4096",
        "-ngl", "0",
        "-t", "4",
        "--host", "127.0.0.1",
        "--port", "8089",
    ]
    log_path = WORK / "smoke_server.log"
    proc = subprocess.Popen(cmd, stdout=open(log_path, "w"), stderr=subprocess.STDOUT, env=env)
    try:
        ready = False
        for _ in range(90):
            time.sleep(2)
            if proc.poll() is not None:
                raise RuntimeError("llama-server exited early:\n" + log_path.read_text()[-1500:])
            try:
                with urllib.request.urlopen("http://127.0.0.1:8089/health", timeout=2) as r:
                    if r.status == 200:
                        ready = True
                        break
            except Exception:
                continue
        assert ready, "llama-server health timeout"

        body = json.dumps({
            "messages": [{"role": "user", "content": "Jelaskan singkat fungsi double-entry di akuntansi."}],
            "max_tokens": 96,
            "temperature": 0,
        }).encode()
        req = urllib.request.Request(
            "http://127.0.0.1:8089/v1/chat/completions",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=180) as resp:
            out = json.loads(resp.read())
        return {
            "seconds": round(time.time() - t0, 2),
            "answer": str(out["choices"][0]["message"]["content"])[:400],
        }
    finally:
        if proc.poll() is None:
            proc.terminate()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B-FP8")
    ap.add_argument("--target-experts", type=int, default=64)
    ap.add_argument("--quant", default="IQ4_XS", help="IQ4_XS (recommended for 64 exp) or IQ3_XS (for 96 exp)")
    ap.add_argument("--adapter-from-kaggle", action="store_true")
    ap.add_argument("--adapter-dir", type=Path, default=None)
    ap.add_argument("--max-calib-samples", type=int, default=64)
    ap.add_argument("--skip-smoke", action="store_true")
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    WORK.mkdir(parents=True, exist_ok=True)
    sh(
        "pip -q install -U safetensors accelerate peft huggingface_hub xgrammar "
        "git+https://github.com/huggingface/transformers.git"
    )

    adapter_dir = args.adapter_dir
    if args.adapter_from_kaggle and adapter_dir is None:
        adapter_dir = fetch_adapter(WORK / "adapter")

    pruned_dir = WORK / f"hf-reap-{args.target_experts}"
    reap_cmd = (
        f"python -u {repo_root / 'scripts' / 'reap_prune_qwen4.py'} "
        f"--model {args.model} --target-experts {args.target_experts} "
        f"--calib-jsonl {repo_root / 'data' / 'kuon11-nemo3-distill' / 'sft_train.jsonl'} "
        f"--max-calib-samples {args.max_calib_samples} --stream-shards "
        f"--offload-dir {WORK / 'offload'} --out-dir {pruned_dir}"
    )
    if adapter_dir is not None:
        reap_cmd += f" --adapter-dir {adapter_dir}"
    sh(reap_cmd)

    llama_dir = prepare_llama_cpp(repo_root)
    bf16_gguf = WORK / f"kuon11-reap{args.target_experts}-no-ple-bf16.gguf"
    sh(
        f"python -u {llama_dir / 'convert_hf_to_gguf.py'} {pruned_dir} "
        f"--no-ple --no-mtp --outtype bf16 --outfile {bf16_gguf}"
    )

    bin_dir = llama_dir / "build" / "bin"
    env_prefix = f"LD_LIBRARY_PATH={bin_dir}:${{LD_LIBRARY_PATH:-}}"
    imatrix_dat = WORK / f"kuon11-reap{args.target_experts}.imatrix"
    sh(
        f"{env_prefix} {bin_dir / 'llama-imatrix'} -m {bf16_gguf} "
        f"-f {pruned_dir / 'imatrix_calib.txt'} -c 512 --chunks 32 -t 4 -o {imatrix_dat}"
    )

    quant_gguf = WORK / f"kuon11-finale-reap{args.target_experts}-{args.quant}.gguf"
    sh(
        f"{env_prefix} {bin_dir / 'llama-quantize'} --imatrix {imatrix_dat} "
        f"{bf16_gguf} {quant_gguf} {args.quant} 4"
    )
    if bf16_gguf.is_file():
        bf16_gguf.unlink()
    print(f"[done] GGUF ready: {quant_gguf} ({quant_gguf.stat().st_size / 2**30:.2f} GiB)", flush=True)

    if not args.skip_smoke:
        ple_file = download_ple_table(WORK / "ple")
        smoke = smoke_test_server(llama_dir, quant_gguf, ple_file)
        print("[smoke]", json.dumps(smoke, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
