"""Kaggle T4 x2 feasibility run for Kuon 1.1 Finale in GGUF form.

Builds llama.cpp with CUDA, downloads the smallest Qwen4-35B-A3B GGUF shards
(IQ1_S, ~19.8 GiB), optionally applies the Kuon 1.1 LoRA, starts llama-server
split across both T4s, then measures a smoke response and a few MBPP tasks.

Everything runs inside this Kaggle session; no public URL is exposed.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.request
from pathlib import Path

OUT = Path("/kaggle/working")
WORK = Path("/tmp/finale")
MODELS = WORK / "gguf"
OUT.mkdir(parents=True, exist_ok=True)
WORK.mkdir(parents=True, exist_ok=True)
HF_REPO = "unsloth/Qwen4-35B-A3B-GGUF"
QUANT_DIR = "UD-IQ1_S"
PORT = 8080
CTX = 8192


def sh(cmd: str, timeout: int | None = None) -> subprocess.CompletedProcess:
    print(f"$ {cmd[:160]}", flush=True)
    return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)


def download_gguf() -> None:
    from huggingface_hub import list_repo_files, hf_hub_download

    MODELS.mkdir(parents=True, exist_ok=True)
    files = [f for f in list_repo_files(HF_REPO) if f.startswith(QUANT_DIR + "/")]
    print(f"[dl] {len(files)} shards: {files}", flush=True)
    for name in files:
        target = MODELS / Path(name).name
        if target.is_file() and target.stat().st_size > 0:
            continue
        hf_hub_download(repo_id=HF_REPO, filename=name, local_dir=str(MODELS),
                        local_dir_use_symlinks=False)
    print("[dl] done", flush=True)


LLAMA_TAG = "b12977"


def build_llama() -> Path:
    """Fetch the official prebuilt CUDA binary; building from source exceeds Kaggle limits."""
    dest = Path("/tmp/llama-bin")
    binary = dest / f"llama-{LLAMA_TAG}" / "llama-server"
    if binary.is_file():
        return binary
    dest.mkdir(parents=True, exist_ok=True)
    sh("apt-get -qq install -y libgomp1 >/dev/null 2>&1")
    base = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}"
    pkgs = [f"llama-{LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz",
            f"llama-{LLAMA_TAG}-bin-ubuntu-cuda-13.5-x64.tar.gz"]
    for pkg in pkgs:
        r = sh(f"curl -fL --retry 3 -o {dest}/{pkg} {base}/{pkg} && tar xzf {dest}/{pkg} -C {dest}")
        if r.returncode == 0 and binary.is_file():
            print(f"[llama] using {pkg}", flush=True)
            break
    if not binary.is_file():
        found = list(dest.rglob("llama-server"))
        assert found, "no llama-server binary in release archives"
        binary = found[0]
    binary.chmod(0o755)
    # ship the matching CUDA runtime alongside the binary
    r = sh(f"curl -fL --retry 3 -o {dest}/cudart.tar.gz {base}/cudart-llama-{LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz"
           f" && tar xzf {dest}/cudart.tar.gz -C {dest}")
    print("[llama] cudart:", r.returncode, flush=True)
    return binary


def fetch_adapter() -> Path | None:
    """Use an attached Kaggle dataset input when present, else try the API token."""
    for attached in Path("/kaggle/input").rglob("adapter_model.safetensors"):
        print(f"[lora] attached input {attached.parent}", flush=True)
        return attached.parent
    try:
        from kaggle_secrets import UserSecretClient

        token = UserSecretClient().get_secret("KAGGLE_API_TOKEN")
    except Exception:
        token = os.environ.get("KAGGLE_API_TOKEN", "")
    if not token:
        print("[lora] no Kaggle token, skipping adapter", flush=True)
        return None
    Path("/root/.kaggle").mkdir(parents=True, exist_ok=True)
    Path("/root/.kaggle/access_token").write_text(token.strip() + "\n")
    os.chmod("/root/.kaggle/access_token", 0o600)
    out = WORK / "adapter"
    sh("pip -q install -U kaggle >/dev/null 2>&1")
    r = sh(f"kaggle datasets download -d virhanali/kuon-1-1-qwen4-35b-a3b -p {out} --unzip -q")
    print(r.stdout[-400:], r.stderr[-400:], flush=True)
    cands = list(out.rglob("adapter_model.safetensors"))
    return cands[0].parent if cands else None


def convert_lora(adapter_dir: Path) -> Path | None:
    """Convert the PEFT adapter to GGUF so llama-server can load it."""
    try:
        script = Path("/tmp/llama.cpp/convert_lora_to_gguf.py")
        if not script.is_file():
            return None
        sh("pip -q install torch safetensors numpy >/dev/null 2>&1")
        out = WORK / "kuon11-lora-f16.gguf"
        r = sh(f"python {script} {adapter_dir} --outfile {out} --outtype f16")
        if out.is_file():
            print(f"[lora] converted {out.stat().st_size/2**20:.0f} MiB", flush=True)
            return out
        print("[lora] convert failed:", (r.stdout or r.stderr)[-500:], flush=True)
    except Exception as exc:  # noqa: BLE001
        print("[lora] error:", exc, flush=True)
    return None


def start_server(binary: Path, lora: Path | None) -> subprocess.Popen:
    shards = sorted(MODELS.rglob("*00001-of*.gguf")) or sorted(MODELS.rglob("*.gguf"))
    assert shards, f"no gguf under {MODELS}: {list(MODELS.rglob(chr(42)))[:5]}"
    first = shards[0]
    cmd = [str(binary), "-m", str(first), "--host", "127.0.0.1", "--port", str(PORT),
           "-c", str(CTX), "-np", "1", "--jinja"]
    import os as _os
    _os.environ["LD_LIBRARY_PATH"] = str(Path(f"/tmp/llama-bin/llama-{LLAMA_TAG}")) + ":" + _os.environ.get("LD_LIBRARY_PATH", "")
    attempts = [["-ngl", "99", "--split-mode", "layer"],
                ["-ngl", "99", "--split-mode", "row"],
                ["-ngl", "0"]]
    last_err = ""
    for flags in attempts:
        log = open(WORK / "llama.log", "w")
        proc = subprocess.Popen(cmd + flags + (["--lora", str(lora), "--lora-scaled", f"{lora.name}:0.5"] if lora else []),
                                stdout=log, stderr=subprocess.STDOUT,
                                env={**_os.environ})
        ready = _wait_ready(proc)
        if ready:
            print(f"[srv] ready with {flags}", flush=True)
            return proc
        last_err = (WORK / "llama.log").read_text()[-500:]
        print(f"[srv] failed {flags}: {last_err}", flush=True)
        if proc.poll() is None:
            proc.terminate()
    raise RuntimeError("server failed on all splits: " + (WORK / "llama.log").read_text()[-2500:])


def _wait_ready(proc) -> bool:
    for _ in range(150):
        time.sleep(4)
        if proc.poll() is not None:
            raise RuntimeError("llama-server exited: " + (WORK / "llama.log").read_text()[-800:])
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=3) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            continue
    return False


def chat(prompt: str, max_tokens: int = 320) -> str:
    body = json.dumps({"messages": [{"role": "user", "content": prompt}],
                       "max_tokens": max_tokens, "temperature": 0}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as resp:
        data = json.loads(resp.read())
    return str(((data.get("choices") or [{}])[0].get("message") or {}).get("content") or "")


def mbpp_probe(limit: int = 3) -> list[dict]:
    from datasets import load_dataset

    ds = load_dataset("google-research-datasets/mbpp", "full", split="test")
    def _tid(row: dict) -> int:
        raw = str(row.get("task_id", "")).strip()
        digits = "".join(ch for ch in raw if ch.isdigit())
        return int(digits) if digits else -1
    rows = [r for r in ds if 601 <= _tid(r) <= 610][:limit]
    print(f"[mbpp] {len(rows)} rows selected from {len(ds)} | sample id={ds[0].get('task_id')!r}", flush=True)
    if not rows:
        return [{"error": "no mbpp rows", "total": len(ds)}]
    out = []
    for row in rows:
        code = chat(row["text"].strip() + "\nReply with Python code only.", 400)
        snippet = code.split("```")[1] if "```" in code else code
        ok = False
        try:
            scope: dict = {}
            exec(compile(snippet, "<gen>", "exec"), scope)  # noqa: S102
            ok = all(eval(t, scope) is not False for t in row["test_list"][:2])  # noqa: S307
        except Exception:
            ok = False
        out.append({"task_id": row["task_id"], "passed": ok, "head": code[:200]})
        print(f"[mbpp] {row['task_id']} passed={ok}", flush=True)
    return out


def main() -> None:
    print("GPU:", sh("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader").stdout, flush=True)
    print("DISK:", sh("df -h /tmp /kaggle/working | tail -3").stdout, flush=True)
    download_gguf()
    binary = build_llama()
    lora = None
    try:
        adapter_dir = fetch_adapter()
        lora = convert_lora(adapter_dir) if adapter_dir else None
    except Exception as exc:  # noqa: BLE001
        print("[lora] skipped:", exc, flush=True)
    proc = start_server(binary, lora)
    t0 = time.time()
    answer = chat("Jelaskan dalam dua kalimat perbedaan cuaca dan iklim.", 160)
    results = {"gpu": sh("nvidia-smi --query-gpu=name --format=csv,noheader").stdout.strip(),
               "quant": QUANT_DIR, "lora_loaded": lora is not None,
               "smoke_seconds": round(time.time() - t0, 1), "smoke_answer": answer[:600],
               "mbpp": mbpp_probe()}
    (OUT / "finale_gguf_report.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print("SUMMARY", json.dumps({k: results[k] for k in ("quant", "lora_loaded", "smoke_seconds")}),
          flush=True)
    proc.terminate()


if __name__ == "__main__":
    main()
