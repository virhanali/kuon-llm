#!/usr/bin/env python3
"""Train Level-2 Identity + Pruning-Healing LoRA on REAP-96 and merge into shards on CPU.

Designed to fit comfortably inside a single 22.5 GB Colab L4 GPU:
- Pins the ~20 GB PLE ngram table (layers.1) to CPU with pure-PyTorch FP8 fallback.
- Trains LoRA across dense projections + 40 MoE routers (mlp.gate) + lm_head.
- Uses chunked Cross-Entropy loss (~120 MB peak instead of ~3 GB for 248k vocab).
- Merges trained LoRA back into untouched BF16/FP8 pruned shards in <4 GB CPU RAM.
"""
from __future__ import annotations

import argparse
import gc
import importlib
import json
import math
import os
import random
import re
import shutil
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

LORA_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj_qkv",
    "in_proj_z",
    "out_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
    "lm_head",
]
LORA_EXCLUDE_REGEX = r".*(visual|vision|merger|patch_embed|mtp|experts|ple|ngram_embedding).*"


def chunked_cross_entropy_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    chunk_size: int = 128,
) -> torch.Tensor:
    """Compute causal-LM Cross-Entropy over active non-masked tokens in small chunks."""
    shift_logits = logits[:, :-1, :].contiguous().view(-1, logits.size(-1))
    shift_labels = labels[:, 1:].contiguous().view(-1)
    active_mask = shift_labels != -100
    n_active = int(active_mask.sum().item())
    if n_active == 0:
        return logits.sum() * 0.0

    active_logits = shift_logits[active_mask]
    active_labels = shift_labels[active_mask]
    total_loss = logits.new_zeros((), dtype=torch.float32)
    for start in range(0, n_active, chunk_size):
        end = min(start + chunk_size, n_active)
        total_loss = total_loss + F.cross_entropy(
            active_logits[start:end].float(),
            active_labels[start:end],
            reduction="sum",
        )
    return total_loss / float(n_active)


def _dequant_fp8_blockwise(
    weight: torch.Tensor,
    scale_inv: torch.Tensor,
    block_size: tuple[int, int] = (128, 128),
) -> torch.Tensor:
    """Dequantize a 2D blockwise FP8 weight tensor + scale_inv to float32 on CPU."""
    rows, cols = weight.shape
    bm, bn = block_size
    s = scale_inv.float()
    s_rep = s.repeat_interleave(bm, dim=0).repeat_interleave(bn, dim=1)[:rows, :cols]
    return weight.float() * s_rep


def sanitize_chat_template_header(text: str) -> str:
    """Strip Qwen/Alibaba vendor comment headers inside Jinja templates without altering logic."""
    return re.sub(
        r"\{#-?[^#]*(?:qwen|alibaba)[^#]*-#\}",
        "{#- Kuon 1.1 chat template -#}",
        text,
        flags=re.IGNORECASE,
    )


def merge_lora_into_shards(
    src_dir: Path,
    lora_dir: Path,
    dst_dir: Path,
    *,
    symlink_ple: bool = True,
) -> dict[str, Any]:
    """Stream safetensors shards on CPU (<4 GB RAM), merging LoRA deltas (dense + gate + lm_head)."""
    from safetensors.torch import load_file, save_file

    dst_dir.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((lora_dir / "adapter_config.json").read_text(encoding="utf-8"))
    r = int(cfg["r"])
    alpha = float(cfg.get("lora_alpha", r))
    scaling = alpha / math.sqrt(r) if cfg.get("use_rslora") else alpha / r

    lora_sd = load_file(str(lora_dir / "adapter_model.safetensors"), device="cpu")
    pairs: dict[str, dict[str, torch.Tensor]] = {}
    for k, v in lora_sd.items():
        if ".lora_A." in k:
            base_k = k.split(".lora_A.")[0].removeprefix("base_model.model.") + ".weight"
            pairs.setdefault(base_k, {})["A"] = v
        elif ".lora_B." in k:
            base_k = k.split(".lora_B.")[0].removeprefix("base_model.model.") + ".weight"
            pairs.setdefault(base_k, {})["B"] = v

    index_path = src_dir / "model.safetensors.index.json"
    if index_path.is_file():
        weight_map: dict[str, str] = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        shard_files = sorted(set(weight_map.values()))
    else:
        weight_map = {}
        shard_files = ["model.safetensors"]

    shard_keys: dict[str, list[str]] = {}
    for k, sh in weight_map.items():
        shard_keys.setdefault(sh, []).append(k)

    # Resolve alternate key prefixes (e.g. model.layers.* vs model.language_model.layers.*)
    all_src_keys = set(weight_map.keys())
    resolved_pairs: dict[str, dict[str, torch.Tensor]] = {}
    for base_k, ab in pairs.items():
        if "A" not in ab or "B" not in ab:
            continue
        candidates = [base_k]
        if base_k.startswith("model.layers."):
            candidates.append("model.language_model." + base_k[len("model."):])
        elif base_k.startswith("model.language_model.layers."):
            candidates.append("model." + base_k[len("model.language_model."):])
        elif base_k == "model.lm_head.weight":
            candidates.append("lm_head.weight")
        elif base_k == "lm_head.weight":
            candidates.append("model.lm_head.weight")
        matched = next((c for c in candidates if not all_src_keys or c in all_src_keys), base_k)
        resolved_pairs[matched] = ab

    router_overrides: dict[str, torch.Tensor] = {}
    router_path = lora_dir / "router_weights.safetensors"
    if router_path.is_file():
        router_sd = load_file(str(router_path), device="cpu")
        for raw_k, rv in router_sd.items():
            base_k = raw_k.removeprefix("base_model.model.")
            candidates = [base_k]
            if base_k.startswith("model.layers."):
                candidates.append("model.language_model." + base_k[len("model."):])
            elif base_k.startswith("model.language_model.layers."):
                candidates.append("model." + base_k[len("model.language_model."):])
            matched = next((c for c in candidates if not all_src_keys or c in all_src_keys), base_k)
            router_overrides[matched] = rv

    new_weight_map: dict[str, str] = {}
    total_size = 0
    merged_tensors = 0
    merged_gates = 0
    merged_lm_head = 0
    dequantized_fp8 = 0
    dropped_scale_inv = 0

    for shard_name in shard_files:
        src_shard = src_dir / shard_name
        dst_shard = dst_dir / shard_name
        keys_in_shard = shard_keys.get(shard_name, [])
        if (
            symlink_ple
            and keys_in_shard
            and all(".ngram_embedding.shard_" in k or k.endswith(".ngram_embedding.weight_scale") for k in keys_in_shard)
            and not any(k in resolved_pairs or k in router_overrides for k in keys_in_shard)
        ):
            if dst_shard.exists() or dst_shard.is_symlink():
                dst_shard.unlink()
            dst_shard.symlink_to(src_shard.resolve())
            for k in keys_in_shard:
                new_weight_map[k] = shard_name
                total_size += 0
            total_size += src_shard.stat().st_size
            continue

        tensors = load_file(str(src_shard), device="cpu")
        out_tensors: dict[str, torch.Tensor] = {}
        skip_scale_keys: set[str] = set()

        for base_k in tensors:
            if base_k in resolved_pairs or base_k in router_overrides:
                sc_key = f"{base_k}_scale_inv"
                if sc_key in tensors:
                    skip_scale_keys.add(sc_key)

        for key, tensor in tensors.items():
            if key in skip_scale_keys:
                dropped_scale_inv += 1
                continue
            if key in resolved_pairs:
                ab = resolved_pairs[key]
                delta = (ab["B"].float() @ ab["A"].float()) * scaling
                sc_key = f"{key}_scale_inv"
                if sc_key in tensors:
                    w_f32 = _dequant_fp8_blockwise(tensor, tensors[sc_key])
                    out_t = (w_f32 + delta).to(dtype=torch.bfloat16).contiguous()
                    dequantized_fp8 += 1
                else:
                    out_dtype = tensor.dtype if tensor.dtype in (torch.bfloat16, torch.float16, torch.float32) else torch.bfloat16
                    out_t = (tensor.float() + delta).to(dtype=out_dtype).contiguous()
                out_tensors[key] = out_t
                merged_tensors += 1
                if key.endswith(".mlp.gate.weight"):
                    merged_gates += 1
                elif key.endswith("lm_head.weight"):
                    merged_lm_head += 1
            elif key in router_overrides:
                out_dtype = tensor.dtype if tensor.dtype in (torch.bfloat16, torch.float16, torch.float32) else torch.bfloat16
                out_tensors[key] = router_overrides[key].to(dtype=out_dtype).contiguous()
                merged_tensors += 1
                merged_gates += 1
            else:
                out_tensors[key] = tensor

        save_file(out_tensors, str(dst_shard))
        for k, t in out_tensors.items():
            new_weight_map[k] = shard_name
            total_size += t.numel() * t.element_size()

    if index_path.is_file():
        (dst_dir / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {"total_size": total_size}, "weight_map": new_weight_map}, indent=2),
            encoding="utf-8",
        )

    for item in src_dir.iterdir():
        if item.name.endswith(".safetensors") or item.name == "model.safetensors.index.json":
            continue
        dst_item = dst_dir / item.name
        if item.name == "tokenizer_config.json":
            tok_cfg = json.loads(item.read_text(encoding="utf-8"))
            if isinstance(tok_cfg.get("chat_template"), str):
                tok_cfg["chat_template"] = sanitize_chat_template_header(tok_cfg["chat_template"])
            dst_item.write_text(json.dumps(tok_cfg, indent=2, ensure_ascii=False), encoding="utf-8")
        elif item.name == "chat_template.jinja" and item.is_file():
            dst_item.write_text(sanitize_chat_template_header(item.read_text(encoding="utf-8")), encoding="utf-8")
        elif item.is_dir():
            shutil.copytree(item, dst_item, dirs_exist_ok=True)
        elif item.is_file():
            shutil.copy2(item, dst_item)

    return {
        "merged_tensors": merged_tensors,
        "merged_gate_tensors": merged_gates,
        "merged_lm_head": merged_lm_head,
        "dequantized_fp8_tensors": dequantized_fp8,
        "dropped_scale_inv": dropped_scale_inv,
        "total_bytes": total_size,
    }


def _get_qwen4_encoder(tok: Any) -> Any:
    mod_name = tok.__class__.__module__
    pkg = mod_name.rsplit(".", 1)[0]
    enc_mod = importlib.import_module(f"{pkg}.encoding_qwen4")
    return enc_mod.Qwen4ChatEncoder(tok)


def _install_torch_fp8_fallback() -> bool:
    try:
        import transformers.integrations.finegrained_fp8 as ffp8
    except ImportError:
        return False
    dequant_fn = getattr(ffp8, "_dequantize_fp8_weight", None)
    if dequant_fn is None:
        return False
    os.environ["TRANSFORMERS_DISABLE_DEEPGEMM_LINEAR"] = "1"

    def _torch_fp8_linear(
        input: torch.Tensor,
        weight: torch.Tensor,
        weight_scale_inv: torch.Tensor,
        block_size: list[int] | None = None,
        bias: torch.Tensor | None = None,
        activation_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        dev = input.device
        w = dequant_fn(weight.to(dev), weight_scale_inv.to(dev), block_size, input.dtype)
        b = bias.to(device=dev, dtype=input.dtype) if bias is not None else None
        return F.linear(input, w, b)

    ffp8.finegrained_fp8_linear = _torch_fp8_linear
    return True


def _build_hybrid_device_map(model_src: Path, offload_early_layers: int = 4) -> dict[str, int | str] | None:
    from transformers import AutoConfig, AutoModelForCausalLM

    if not torch.cuda.is_available():
        return None
    cfg = AutoConfig.from_pretrained(str(model_src), trust_remote_code=True)
    with torch.device("meta"):
        meta_model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True)

    layer_prefix = None
    n_layers = 0
    cur_mod: nn.Module = meta_model
    for mod_name, mod_obj in meta_model.named_modules():
        if isinstance(mod_obj, nn.ModuleList) and mod_name.endswith("layers") and len(mod_obj) > 0:
            layer_prefix = mod_name
            n_layers = len(mod_obj)
            break
    if not layer_prefix or n_layers == 0:
        del meta_model
        return None

    dmap: dict[str, int | str] = {}
    chain = layer_prefix.split(".")
    cur_mod = meta_model
    cur_prefix = ""
    for step in chain:
        for child_name, _ in cur_mod.named_children():
            full_child = f"{cur_prefix}.{child_name}" if cur_prefix else child_name
            if child_name != step:
                # Keep embed_tokens, norm, and lm_head on GPU 0; pin visual/vision/mtp off GPU.
                if any(k in child_name.lower() for k in ("visual", "vision", "merger", "mtp", "ple", "ngram")):
                    dmap[full_child] = "cpu"
                else:
                    dmap[full_child] = 0
        cur_mod = getattr(cur_mod, step)
        cur_prefix = f"{cur_prefix}.{step}" if cur_prefix else step

    ple_layers: list[int] = []
    cpu_layers: list[int] = []
    for li in range(n_layers):
        layer_mod = cur_mod[li]
        ple_mod = getattr(layer_mod, "ple", None)
        has_ple = ple_mod is not None
        if li < offload_early_layers:
            dmap[f"{layer_prefix}.{li}"] = "cpu"
            cpu_layers.append(li)
            if has_ple:
                ple_layers.append(li)
        elif has_ple:
            ple_layers.append(li)
            for cn, _ in layer_mod.named_children():
                if cn != "ple":
                    dmap[f"{layer_prefix}.{li}.{cn}"] = 0
            ple_emb = getattr(ple_mod, "ple_embedding", None)
            if ple_emb is not None and hasattr(ple_emb, "ngram_embedding"):
                for gn, _ in ple_mod.named_children():
                    if gn != "ple_embedding":
                        dmap[f"{layer_prefix}.{li}.ple.{gn}"] = 0
                dmap[f"{layer_prefix}.{li}.ple.ple_embedding.ngram_embedding"] = "cpu"
            else:
                dmap[f"{layer_prefix}.{li}.ple"] = "cpu"
        else:
            dmap[f"{layer_prefix}.{li}"] = 0

    del meta_model
    print(
        f"[level2] hybrid device_map: ple_layers={ple_layers} (CPU ngram_embedding only), "
        f"cpu_layers={cpu_layers}, gpu_layers={n_layers - len(cpu_layers)}/{n_layers}",
        flush=True,
    )
    return dmap


def _pin_ngram_embedding_cpu(model: nn.Module) -> None:
    """Keep huge ngram_embedding table pinned in CPU RAM while placing tiny index buffers on CUDA."""
    for mod_name, mod_obj in model.named_modules():
        if not (mod_name.endswith(".ple_embedding") and hasattr(mod_obj, "ngram_embedding")):
            continue
        ng = mod_obj.ngram_embedding
        pinned = 0
        for sub in ng.modules():
            top_hook = getattr(sub, "_hf_hook", None)
            if top_hook is not None:
                for hook in getattr(top_hook, "hooks", [top_hook]):
                    if hasattr(hook, "execution_device"):
                        hook.execution_device = torch.device("cpu")
                        if getattr(hook, "offload", False):
                            onload = getattr(hook, "_onload_weights", None)
                            if onload is not None:
                                onload(sub)
                            hook.offload = False
                        pinned += 1
        ng.to("cpu")
        if torch.cuda.is_available():
            target_dev = torch.device("cuda:0")
            for bname, buf in list(mod_obj.named_buffers(recurse=False)):
                mod_obj.register_buffer(bname, buf.to(target_dev))
        print(
            f"[level2] pinned {mod_name}.ngram_embedding to CPU "
            f"(weight.device={ng.weight.device}, hooks={pinned}); moved ple_embedding index buffers to cuda:0",
            flush=True,
        )


def _is_off_gpu_device(dev: Any) -> bool:
    """Return True only when an accelerate device spec represents CPU/disk/meta (not CUDA ordinal)."""
    if dev is None:
        return False
    if isinstance(dev, int):
        return False  # accelerate uses integer GPU ordinals (0, 1, ...) for CUDA devices
    s = str(dev).strip().lower()
    if s.isdigit() or s.startswith("cuda"):
        return False
    if getattr(dev, "type", None) == "cuda":
        return False
    return True


def _find_cpu_layer_indices(model: nn.Module) -> list[int]:
    """Return sorted decoder layer indices placed off-GPU (e.g., PLE layers.1)."""
    cpu_idxs: set[int] = set()
    for mod_name, mod_obj in model.named_modules():
        m = re.search(r"(?:^|\.)layers\.(\d+)$", mod_name)
        if not m:
            continue
        li = int(m.group(1))
        hook = getattr(mod_obj, "_hf_hook", None)
        if hook is not None:
            for h in getattr(hook, "hooks", [hook]):
                ex_dev = getattr(h, "execution_device", None)
                if _is_off_gpu_device(ex_dev):
                    cpu_idxs.add(li)
        for pn, p in mod_obj.named_parameters():
            if ".ple." in pn or ".ngram_embedding." in pn:
                continue
            if p.device.type != "cuda":
                cpu_idxs.add(li)
                break
    return sorted(cpu_idxs)


def _from_pretrained_configured(
    pretrained_cls: Any,
    model_src: Path,
    *,
    use_kernels: bool,
    **kwargs: Any,
) -> nn.Module:
    try:
        return pretrained_cls.from_pretrained(str(model_src), use_kernels=use_kernels, **kwargs)
    except TypeError as exc:
        if "use_kernels" not in str(exc):
            raise
        return pretrained_cls.from_pretrained(str(model_src), **kwargs)


def _load_model_for_training(
    model_src: Path,
    *,
    offload_early_layers: int = 0,
    force_4bit: bool = False,
    use_kernels: bool = True,
    experts_impl: str = "auto",
) -> tuple[nn.Module, str]:
    if not use_kernels:
        os.environ["USE_HUB_KERNELS"] = "0"
        os.environ["USE_KERNELS"] = "0"
    else:
        os.environ.pop("USE_HUB_KERNELS", None)
        os.environ.pop("USE_KERNELS", None)
    from transformers import AutoModelForCausalLM

    _install_torch_fp8_fallback()
    dmap = _build_hybrid_device_map(model_src, offload_early_layers=offload_early_layers)
    selected_experts = experts_impl if experts_impl != "auto" else ("eager" if offload_early_layers > 0 else None)

    if not force_4bit and dmap is not None:
        try:
            model = _from_pretrained_configured(
                AutoModelForCausalLM,
                model_src,
                use_kernels=use_kernels,
                device_map=dmap,
                trust_remote_code=True,
                low_cpu_mem_usage=True,
                torch_dtype="auto",
            )
            _pin_ngram_embedding_cpu(model)
            if selected_experts and hasattr(model, "set_experts_implementation"):
                model.set_experts_implementation(selected_experts)
            vram_gib = torch.cuda.memory_allocated() / (2**30)
            print(
                f"[level2] loaded native hybrid model | VRAM={vram_gib:.2f} GiB | "
                f"use_kernels={use_kernels} | experts_impl={selected_experts or 'default'}",
                flush=True,
            )
            total_vram_gib = torch.cuda.get_device_properties(0).total_memory / (2**30)
            vram_limit_gib = max(19.8, total_vram_gib - 3.0)
            if vram_gib <= vram_limit_gib:
                return model, "hybrid-fp8-bf16"
            print(f"[level2] VRAM {vram_gib:.2f} GiB > {vram_limit_gib:.1f} GiB; falling back to 4-bit NF4", flush=True)
            del model
            gc.collect()
            torch.cuda.empty_cache()
        except Exception as exc:
            print(f"[level2] native hybrid load fell back ({exc}); trying 4-bit NF4", flush=True)
            gc.collect()
            torch.cuda.empty_cache()

    from transformers import BitsAndBytesConfig

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        llm_int8_skip_modules=["ple", "ngram_embedding", "gate", "lm_head"],
    )
    dmap_4bit = _build_hybrid_device_map(model_src, offload_early_layers=0)
    model = _from_pretrained_configured(
        AutoModelForCausalLM,
        model_src,
        use_kernels=use_kernels,
        device_map=dmap_4bit or {"": 0},
        quantization_config=bnb_cfg,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )
    _pin_ngram_embedding_cpu(model)
    if selected_experts and hasattr(model, "set_experts_implementation"):
        model.set_experts_implementation(selected_experts)
    vram_gib = torch.cuda.memory_allocated() / (2**30)
    print(
        f"[level2] loaded 4-bit NF4 model | VRAM={vram_gib:.2f} GiB | "
        f"use_kernels={use_kernels} | experts_impl={selected_experts or 'default'}",
        flush=True,
    )
    return model, "nf4-4bit"


def train_and_merge(
    *,
    model_dir: Path,
    dataset_path: Path,
    out_lora: Path,
    merge_out: Path | None,
    epochs: int = 2,
    lr: float = 1.5e-4,
    max_seq_len: int = 1024,
    max_samples: int | None = None,
    grad_accum: int = 8,
    lora_r: int = 16,
    offload_early_layers: int = 0,
    force_4bit: bool = False,
    use_kernels: bool = True,
    experts_impl: str = "auto",
    seed: int = 42,
) -> dict[str, Any]:
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer

    random.seed(seed)
    torch.manual_seed(seed)

    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    encoder = _get_qwen4_encoder(tok)

    raw_rows = [json.loads(l) for l in dataset_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    id_samples: list[tuple[list[int], list[int]]] = []
    heal_samples: list[tuple[list[int], list[int]]] = []
    dropped_len = 0
    for r in raw_rows:
        try:
            ids, labels = encoder.render_tokens_and_labels(
                r["messages"],
                tools=r.get("tools"),
                add_generation_prompt=False,
                enable_thinking=bool(r.get("enable_thinking", False)),
                preserve_thinking=True,
            )
        except Exception:
            continue
        if len(ids) > max_seq_len:
            dropped_len += 1
            continue
        if sum(1 for x in labels if x != -100) < 4:
            continue
        if str(r.get("source", "")).startswith("kuon_level2"):
            id_samples.append((ids, labels))
        else:
            heal_samples.append((ids, labels))

    rng = random.Random(seed)
    rng.shuffle(id_samples)
    rng.shuffle(heal_samples)
    if max_samples is not None and (len(id_samples) + len(heal_samples)) > max_samples:
        keep_id = id_samples[:max_samples]
        keep_heal = heal_samples[: max(0, max_samples - len(keep_id))]
        samples = keep_id + keep_heal
    else:
        samples = id_samples + heal_samples
    rng.shuffle(samples)

    avg_toks = round(sum(len(ids) for ids, _ in samples) / max(1, len(samples)), 1)
    print(
        f"[level2] tokenized {len(samples)}/{len(raw_rows)} samples "
        f"(id={min(len(id_samples), len(samples))}, heal={max(0, len(samples) - min(len(id_samples), len(samples)))}, "
        f"dropped>{max_seq_len}={dropped_len}, avg_tokens={avg_toks})",
        flush=True,
    )
    assert len(samples) >= 250, f"Too few tokenized samples: {len(samples)}"

    model, load_mode = _load_model_for_training(
        model_dir,
        offload_early_layers=offload_early_layers,
        force_4bit=force_4bit,
        use_kernels=use_kernels,
        experts_impl=experts_impl,
    )
    for p in model.parameters():
        p.requires_grad = False
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    cpu_layer_idxs = _find_cpu_layer_indices(model) if torch.cuda.is_available() else []
    exclude_regex = LORA_EXCLUDE_REGEX
    if cpu_layer_idxs:
        layer_alt = "|".join(str(i) for i in cpu_layer_idxs)
        exclude_regex = (
            rf".*(?:visual|vision|merger|patch_embed|mtp|experts|ple|ngram_embedding|layers\.(?:{layer_alt})\.).*"
        )
        print(f"[level2] excluding off-GPU layers from LoRA & router grads: {cpu_layer_idxs}", flush=True)

    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_r * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=LORA_TARGET_MODULES,
        exclude_modules=exclude_regex,
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    lora_params = [p for p in model.parameters() if p.requires_grad]
    router_named: list[tuple[str, nn.Parameter]] = []
    router_params: list[nn.Parameter] = []
    cpu_layer_set = set(cpu_layer_idxs)
    for n, p in model.named_parameters():
        if not n.endswith(".mlp.gate.weight"):
            continue
        if torch.cuda.is_available():
            m_layer = re.search(r"layers\.(\d+)\.", n)
            if p.device.type != "cuda" or (m_layer and int(m_layer.group(1)) in cpu_layer_set):
                continue
        p.requires_grad = True
        router_named.append((n, p))
        router_params.append(p)

    lm_head_lora_cnt = sum(1 for n, p in model.named_parameters() if p.requires_grad and "lm_head" in n)
    router_param_elems = sum(p.numel() for p in router_params)
    print(
        f"[level2] router_fullrank_tensors={len(router_params)} ({router_param_elems / 1e6:.2f}M params) | "
        f"lm_head_lora_tensors={lm_head_lora_cnt}",
        flush=True,
    )
    assert len(router_params) > 0 and lm_head_lora_cnt > 0, (
        f"Expected trainable full-rank routers and lm_head LoRA "
        f"(got routers={len(router_params)}, lm_head={lm_head_lora_cnt})"
    )

    param_groups = [
        {"params": lora_params, "lr": lr, "weight_decay": 0.01},
        {"params": router_params, "lr": lr * 0.25, "weight_decay": 0.0},
    ]
    trainable_params = lora_params + router_params
    if torch.cuda.is_available():
        assert all(p.device.type == "cuda" for p in trainable_params), "Found off-GPU trainable parameter"
    try:
        from bitsandbytes.optim import PagedAdamW8bit

        opt = PagedAdamW8bit(param_groups, lr=lr, weight_decay=0.01)
        opt_name = "PagedAdamW8bit"
    except Exception:
        opt = torch.optim.AdamW(param_groups, lr=lr, weight_decay=0.01)
        opt_name = "AdamW"

    total_micro = len(samples) * epochs
    total_opt_steps = max(1, (total_micro + grad_accum - 1) // grad_accum)
    warmup_steps = max(5, int(0.05 * total_opt_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[level2] starting SFT ({opt_name}, epochs={epochs}, opt_steps={total_opt_steps}, lr={lr})", flush=True)

    model.train()
    opt.zero_grad(set_to_none=True)
    t_start = time.time()
    opt_step = 0
    running_loss = 0.0
    running_cnt = 0
    oom_skips = 0
    micro_step = 0

    for ep in range(epochs):
        order = list(range(len(samples)))
        random.shuffle(order)
        for idx in order:
            ids, lbls = samples[idx]
            inp = torch.tensor([ids], dtype=torch.long, device=device)
            mask = torch.ones_like(inp)
            lbl = torch.tensor([lbls], dtype=torch.long, device=device)
            try:
                out = model(input_ids=inp, attention_mask=mask, use_cache=False)
                loss = chunked_cross_entropy_loss(out.logits, lbl, chunk_size=128)
                del out
                if torch.isnan(loss) or torch.isinf(loss):
                    oom_skips += 1
                    continue
                (loss / float(grad_accum)).backward()
                running_loss += float(loss.item())
                running_cnt += 1
            except torch.OutOfMemoryError:
                oom_skips += 1
                opt.zero_grad(set_to_none=True)
                gc.collect()
                torch.cuda.empty_cache()
                continue
            finally:
                del inp, mask, lbl

            micro_step += 1
            if micro_step % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                opt.step()
                scheduler.step()
                opt.zero_grad(set_to_none=True)
                opt_step += 1
                if opt_step == 1 or opt_step % 5 == 0 or opt_step == total_opt_steps:
                    avg_l = running_loss / max(1, running_cnt)
                    vram_gb = torch.cuda.memory_allocated() / (2**30) if torch.cuda.is_available() else 0.0
                    elapsed_s = max(1e-6, time.time() - t_start)
                    eta_s = (elapsed_s / opt_step) * max(0, total_opt_steps - opt_step)
                    print(
                        f"[level2] ep={ep + 1}/{epochs} step={opt_step}/{total_opt_steps} "
                        f"loss={avg_l:.4f} lr={scheduler.get_last_lr()[0]:.2e} vram={vram_gb:.2f}GiB "
                        f"oom_skips={oom_skips} elapsed={elapsed_s:.0f}s eta={eta_s:.0f}s",
                        flush=True,
                    )
                    running_loss = 0.0
                    running_cnt = 0

    if micro_step % grad_accum != 0:
        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        opt.step()
        scheduler.step()
        opt.zero_grad(set_to_none=True)
        opt_step += 1

    train_s = round(time.time() - t_start, 1)
    if out_lora.exists():
        shutil.rmtree(out_lora)
    out_lora.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_lora))
    if router_named:
        from safetensors.torch import save_file

        router_sd = {
            n.removeprefix("base_model.model."): p.detach().cpu().contiguous()
            for n, p in router_named
        }
        save_file(router_sd, str(out_lora / "router_weights.safetensors"))

    # Strip base_model_name_or_path vendor string in saved adapter_config.json.
    cfg_file = out_lora / "adapter_config.json"
    if cfg_file.is_file():
        ad_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
        ad_cfg["base_model_name_or_path"] = None
        cfg_file.write_text(json.dumps(ad_cfg, indent=2) + "\n", encoding="utf-8")

    # Release GPU model before CPU shard merge so RAM/VRAM stay clean.
    del model, opt, scheduler
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"[level2] saved LoRA -> {out_lora} in {train_s}s (mode={load_mode}, opt_steps={opt_step})", flush=True)
    result: dict[str, Any] = {
        "load_mode": load_mode,
        "optimizer": opt_name,
        "train_seconds": train_s,
        "opt_steps": opt_step,
        "samples": len(samples),
        "oom_skips": oom_skips,
        "router_fullrank_tensors": len(router_params),
        "lm_head_lora_tensors": lm_head_lora_cnt,
    }

    if merge_out is not None:
        t_m = time.time()
        merge_stats = merge_lora_into_shards(model_dir, out_lora, merge_out, symlink_ple=True)
        result["merge_stats"] = merge_stats
        result["merge_seconds"] = round(time.time() - t_m, 1)
        print(f"[level2] === MERGE_V2_DONE === {json.dumps(merge_stats)}", flush=True)

    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--out-lora", type=Path, required=True)
    ap.add_argument("--merge-out", type=Path, default=None)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--max-seq-len", type=int, default=1024)
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--offload-early-layers", type=int, default=0)
    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--no-kernels", action="store_true", help="Disable CUDA hub kernels (causal_conv1d / fla)")
    ap.add_argument(
        "--experts-impl",
        default="auto",
        choices=["auto", "eager", "batched_mm", "grouped_mm"],
        help="Experts implementation ('auto' leaves native GPU implementation when all layers fit on GPU)",
    )
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    res = train_and_merge(
        model_dir=args.model_dir,
        dataset_path=args.dataset,
        out_lora=args.out_lora,
        merge_out=args.merge_out,
        epochs=args.epochs,
        lr=args.lr,
        max_seq_len=args.max_seq_len,
        max_samples=args.max_samples,
        grad_accum=args.grad_accum,
        lora_r=args.lora_r,
        offload_early_layers=args.offload_early_layers,
        force_4bit=args.load_4bit,
        use_kernels=not args.no_kernels,
        experts_impl=args.experts_impl,
        seed=args.seed,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
