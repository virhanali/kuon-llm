"""Run Kuon 1.1 Finale (base FP8 + PEFT LoRA) on a single Colab GPU.

Why this and not GGUF: llama.cpp supports the `qwen4exp` model, but its LoRA
converter has no tensor mapping for that architecture yet, so a GGUF adapter
cannot be attached. PEFT loads the adapter directly.

Requirements that actually matter:
  - Qwen4-35B-A3B-FP8 weights are ~56 GiB. A 4-bit NF4 load (~17 GiB) fits on
    a 24 GB card, but that is no longer the FP8 model. Set EXPECT_FP8=False to
    accept that trade-off knowingly.

Usage (inside Colab, after uploading this file and a Kaggle token secret):
    python finale_peft_colab.py --adapter-from-kaggle
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

BASE = "Qwen/Qwen4-35B-A3B-FP8"
OUT = Path("/content/out")


def get_token() -> str:
    try:
        from google.colab import userdata

        return (userdata.get("KAGGLE_API_TOKEN") or "").strip()
    except Exception:
        return os.environ.get("KAGGLE_API_TOKEN", "").strip()


def fetch_adapter() -> Path:
    """Download the Kuon 1.1 LoRA dataset from Kaggle."""
    token = get_token()
    assert token, "KAGGLE_API_TOKEN missing (Colab Secrets or env)"
    Path("/root/.kaggle").mkdir(parents=True, exist_ok=True)
    Path("/root/.kaggle/access_token").write_text(token + "\n")
    os.chmod("/root/.kaggle/access_token", 0o600)
    os.system("pip -q install -U kaggle >/dev/null 2>&1")
    dest = OUT / "adapter"
    os.system(f"kaggle datasets download -d virhanali/kuon-1-1-qwen4-35b-a3b -p {dest} --unzip -q")
    found = sorted(dest.rglob("adapter_config.json"))
    assert found, f"adapter not found under {dest}"
    return found[0].parent


def load(quantize_4bit: bool) -> tuple[object, object, str]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    kwargs: dict = {"trust_remote_code": True, "device_map": "auto", "low_cpu_mem_usage": True}
    mode = "fp8-native"
    if quantize_4bit:
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        mode = "nf4-4bit"
    tok = AutoTokenizer.from_pretrained(BASE, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(BASE, **kwargs).eval()
    return model, tok, mode


def attach(model, adapter_dir: Path):
    from peft import PeftModel

    model = PeftModel.from_pretrained(model, str(adapter_dir))
    model.eval()
    lora_params = sum(p.numel() for n, p in model.named_parameters() if "lora" in n.lower())
    return model, lora_params


def ask(model, tok, prompt: str, max_new: int = 256) -> dict:
    import torch

    text = tok.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
    )
    ids = tok(text, return_tensors="pt").to(model.device)
    t0 = time.time()
    with torch.inference_mode():
        out = model.generate(**ids, max_new_tokens=max_new, do_sample=False)
    new = out[0][ids["input_ids"].shape[1]:]
    return {
        "seconds": round(time.time() - t0, 1),
        "tokens": int(new.shape[0]),
        "answer": tok.decode(new, skip_special_tokens=True)[:800],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter-from-kaggle", action="store_true")
    ap.add_argument("--adapter-dir", type=Path, default=None)
    ap.add_argument("--quantize-4bit", action="store_true",
                    help="use NF4 so it fits 24 GB; this is NOT the FP8 model")
    ap.add_argument("--prompt", default="Jelaskan dalam dua kalimat perbedaan cuaca dan iklim.")
    ap.add_argument("--max-new", type=int, default=256)
    args = ap.parse_args()

    import torch

    print("GPU:", torch.cuda.get_device_name(0),
          round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1), "GiB", flush=True)

    adapter = args.adapter_dir or (fetch_adapter() if args.adapter_from_kaggle else None)
    model, tok, mode = load(args.quantize_4bit)
    lora_params = 0
    if adapter:
        model, lora_params = attach(model, Path(adapter))
    print(f"LOADED mode={mode} lora={bool(adapter)} lora_params={lora_params/1e6:.1f}M", flush=True)

    result = {"gpu": torch.cuda.get_device_name(0), "mode": mode,
              "lora_attached": bool(adapter), "lora_params_m": round(lora_params / 1e6, 2),
              "vram_gib": round(torch.cuda.memory_allocated() / 2**30, 1),
              "probe": ask(model, tok, args.prompt, args.max_new)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "finale_peft_report.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print("RESULT", json.dumps({k: result[k] for k in ("mode", "lora_attached", "vram_gib")}), flush=True)
    print("ANSWER", result["probe"]["answer"][:400], flush=True)


if __name__ == "__main__":
    main()
