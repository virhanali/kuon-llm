"""Merge Kuon 1.1 LoRA and apply REAP expert pruning on Qwen4-35B-A3B for 8 GB VPS / 24 GB GPU deployment.

Implements Router-weighted Expert Activation Pruning (REAP):
    S_j = (1 / |T_j|) * sum_{t in T_j} g_j(x_t) * ||f_j(x_t)||_2

Because Kuon 1.1 Finale's LoRA (`adapter_config.json`) modifies only the ~2.88B dense core
(`attn`, `linear_attn`, `shared_expert`) and leaves all 256 routed experts untouched, merging LoRA
first and pruning low-saliency experts on Kuon's bilingual coding/agentic calibration mix preserves
Kuon 1.1's domain behavior while cutting transformer weight size by 50%-75%:
  - 128/256 experts (~18.98B) -> ~9.72 GiB (IQ4_XS) / ~7.43 GiB (IQ3_XS)
  -  96/256 experts (~14.96B) -> ~7.66 GiB (IQ4_XS) / ~5.85 GiB (IQ3_XS)
  -  64/256 experts (~10.93B) -> ~5.60 GiB (IQ4_XS) -- fits inside 8 GB RAM VPS

The 20.5B N-gram PLE table stays untouched and is excluded from the main GGUF via
`convert_hf_to_gguf.py --no-ple --no-mtp`, then lazy-streamed from NVMe SSD via `--ple`.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F


DEFAULT_CODING_ANCHORS = [
    (
        "Fix the rounding bug in `erp_tax_rounding`: compute line tax using Decimal HALF_UP "
        "to 2 decimal places before summing invoice totals, and verify negative quantities raise ValueError."
    ),
    (
        "func CalculateTax(amount int64, bps int64) (int64, error) {\n"
        "    if amount < 0 || bps < 0 { return 0, errors.New(\"negative input\") }\n"
        "    return (amount*bps + 5000) / 10000, nil\n"
        "}"
    ),
    (
        "Tolong audit query MySQL yii2 di `PurchaseOrderController.php`: cek kenapa total grand_total "
        "selisih Rp 1 ketika diskon persentase digabung dengan PPN 11%."
    ),
    (
        '{"tool": "read_file", "args": {"path": "tests/test_ledger.py", "start_line": 1, "end_line": 120}}'
    ),
]


def build_calibration_texts(
    calib_jsonl: Path | None,
    *,
    max_samples: int = 128,
    min_chars: int = 32,
    max_chars: int = 3500,
) -> list[str]:
    """Extract clean bilingual + coding calibration texts from a Kuon JSONL dataset."""
    texts: list[str] = list(DEFAULT_CODING_ANCHORS)
    if calib_jsonl is None or not calib_jsonl.is_file():
        return texts[:max_samples]

    with calib_jsonl.open("r", encoding="utf-8") as fh:
        for line in fh:
            if len(texts) >= max_samples:
                break
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue

            text = ""
            if isinstance(row.get("messages"), list):
                parts = []
                for msg in row["messages"]:
                    if isinstance(msg, dict):
                        role = str(msg.get("role") or msg.get("from") or "user")
                        content = str(msg.get("content") or msg.get("value") or "").strip()
                        if content:
                            parts.append(f"{role}: {content}")
                text = "\n".join(parts)
            elif row.get("user") and row.get("assistant"):
                text = f"User: {str(row['user']).strip()}\nAssistant: {str(row['assistant']).strip()}"
            elif isinstance(row.get("text"), str):
                text = row["text"].strip()

            if len(text) < min_chars:
                continue
            texts.append(text[:max_chars])
    return texts[:max_samples]


@dataclass
class ReapLayerStats:
    """Accumulates per-expert REAP saliency numerator and routing counts for one MoE layer."""

    layer_name: str
    num_experts: int
    saliency_sum: torch.Tensor = field(init=False)
    router_weight_sum: torch.Tensor = field(init=False)
    hit_count: torch.Tensor = field(init=False)

    def __post_init__(self) -> None:
        self.saliency_sum = torch.zeros(self.num_experts, dtype=torch.float64)
        self.router_weight_sum = torch.zeros(self.num_experts, dtype=torch.float64)
        self.hit_count = torch.zeros(self.num_experts, dtype=torch.long)

    def update(self, expert_idx: int, weights: torch.Tensor, expert_out: torch.Tensor) -> None:
        """Record gate-weighted L2 output norms for tokens routed to `expert_idx`."""
        if weights.numel() == 0:
            return
        w = weights.detach().to(dtype=torch.float64, device="cpu").reshape(-1)
        norms = expert_out.detach().to(dtype=torch.float32, device="cpu").norm(dim=-1).to(torch.float64).reshape(-1)
        self.saliency_sum[expert_idx] += (w * norms).sum()
        self.router_weight_sum[expert_idx] += w.sum()
        self.hit_count[expert_idx] += w.numel()

    def scores(self) -> torch.Tensor:
        """Return conditional mean REAP saliency per expert (0 for unhit experts)."""
        out = torch.zeros(self.num_experts, dtype=torch.float64)
        mask = self.hit_count > 0
        out[mask] = self.saliency_sum[mask] / self.hit_count[mask].to(torch.float64)
        return out


def select_experts_to_keep(
    scores: torch.Tensor,
    target_experts: int,
    tie_breaker: torch.Tensor | None = None,
) -> list[int]:
    """Return sorted expert indices of length `target_experts` ranked by REAP saliency."""
    n = int(scores.numel())
    if target_experts < 1 or target_experts > n:
        raise ValueError(f"target_experts={target_experts} must be between 1 and {n}")
    if target_experts == n:
        return list(range(n))

    tb = tie_breaker.to(torch.float64) if tie_breaker is not None else torch.zeros_like(scores, dtype=torch.float64)
    ranked = sorted(
        range(n),
        key=lambda j: (float(scores[j]), float(tb[j]), -j),
        reverse=True,
    )
    return sorted(ranked[:target_experts])


def _is_moe_block(module: nn.Module) -> bool:
    return hasattr(module, "gate") and hasattr(module, "experts")


def _infer_num_experts(moe_block: nn.Module) -> int:
    experts = moe_block.experts
    if hasattr(experts, "num_experts"):
        return int(experts.num_experts)
    if hasattr(experts, "gate_up_proj"):
        return int(experts.gate_up_proj.shape[0])
    if isinstance(experts, nn.ModuleList):
        return len(experts)
    return int(moe_block.gate.weight.shape[0])


def _compute_3d_expert_out(experts: nn.Module, x: torch.Tensor, expert_idx: int) -> torch.Tensor:
    gate, up = F.linear(x, experts.gate_up_proj[expert_idx]).chunk(2, dim=-1)
    act_fn = getattr(experts, "act_fn", F.silu)
    return F.linear(act_fn(gate) * up, experts.down_proj[expert_idx])


def attach_reap_hooks(
    model: nn.Module,
    *,
    include_mtp: bool = False,
) -> tuple[dict[str, ReapLayerStats], Callable[[], None]]:
    """Attach REAP calibration hooks to every Qwen4 MoE block and return `(stats_map, remove_fn)`."""
    stats_map: dict[str, ReapLayerStats] = {}
    handles: list[Any] = []
    cached_routing: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    for name, mod in model.named_modules():
        if not _is_moe_block(mod):
            continue
        if not include_mtp and name.startswith("mtp."):
            continue

        n_experts = _infer_num_experts(mod)
        stats = ReapLayerStats(layer_name=name, num_experts=n_experts)
        stats_map[name] = stats

        def _make_gate_hook(layer_key: str):
            def _gate_hook(_module: nn.Module, _inp: Any, out: Any) -> None:
                if not isinstance(out, tuple) or len(out) < 3:
                    return
                _, routing_weights, selected_experts = out[0], out[1], out[2]
                cached_routing[layer_key] = (
                    selected_experts.detach().reshape(-1, selected_experts.shape[-1]),
                    routing_weights.detach().reshape(-1, routing_weights.shape[-1]),
                )
            return _gate_hook

        handles.append(mod.gate.register_forward_hook(_make_gate_hook(name)))

        if isinstance(mod.experts, nn.ModuleList):
            def _make_single_expert_hook(layer_key: str, expert_j: int, layer_stats: ReapLayerStats):
                def _expert_hook(_expert_mod: nn.Module, _inp: tuple[Any, ...], out: Any) -> None:
                    if layer_key not in cached_routing:
                        return
                    idx2, w2 = cached_routing[layer_key]
                    token_idx, top_k_pos = torch.where(idx2 == expert_j)
                    if token_idx.numel() == 0:
                        return
                    out_t = out[0] if isinstance(out, tuple) else out
                    if out_t.shape[0] != token_idx.numel():
                        return
                    layer_stats.update(expert_j, w2[token_idx, top_k_pos], out_t)
                return _expert_hook

            for j_idx, exp_mod in enumerate(mod.experts):
                handles.append(exp_mod.register_forward_hook(_make_single_expert_hook(name, j_idx, stats)))
        else:
            def _make_experts_pre_hook(layer_key: str, layer_stats: ReapLayerStats):
                def _experts_pre_hook(experts_mod: nn.Module, args: tuple[Any, ...]) -> None:
                    if not args:
                        return
                    hidden_states = args[0]
                    if len(args) >= 3:
                        idx2 = args[1].reshape(-1, args[1].shape[-1])
                        w2 = args[2].reshape(-1, args[2].shape[-1])
                    elif layer_key in cached_routing:
                        idx2, w2 = cached_routing.pop(layer_key)
                    else:
                        return

                    with torch.no_grad():
                        x2 = hidden_states.reshape(-1, hidden_states.shape[-1])
                        is_3d = hasattr(experts_mod, "gate_up_proj") and hasattr(experts_mod, "down_proj")
                        if not is_3d:
                            return
                        for j in idx2.unique().tolist():
                            j_int = int(j)
                            if j_int < 0 or j_int >= layer_stats.num_experts:
                                continue
                            token_idx, top_k_pos = torch.where(idx2 == j_int)
                            if token_idx.numel() == 0:
                                continue
                            out_j = _compute_3d_expert_out(experts_mod, x2[token_idx], j_int)
                            layer_stats.update(j_int, w2[token_idx, top_k_pos], out_j)
                return _experts_pre_hook

            handles.append(mod.experts.register_forward_pre_hook(_make_experts_pre_hook(name, stats)))

    def remove_hooks() -> None:
        for h in handles:
            h.remove()
        handles.clear()
        cached_routing.clear()

    return stats_map, remove_hooks


def build_keep_plan(stats_map: dict[str, ReapLayerStats], target_experts: int) -> dict[str, list[int]]:
    """Build `{moe_layer_name: [sorted kept expert indices]}` from accumulated REAP statistics."""
    return {
        name: select_experts_to_keep(st.scores(), target_experts, st.router_weight_sum)
        for name, st in stats_map.items()
    }


def _update_config_experts(config: Any, target_experts: int) -> None:
    if hasattr(config, "num_experts"):
        config.num_experts = target_experts
    tc = getattr(config, "text_config", None)
    if tc is not None and hasattr(tc, "num_experts"):
        tc.num_experts = target_experts


def prune_in_memory_model(
    model: nn.Module,
    keep_plan: dict[str, list[int]],
    *,
    drop_mtp: bool = True,
    drop_vision: bool = True,
) -> dict[str, Any]:
    """Slice routed expert weights and router rows in-place on a loaded Qwen4Moe model."""
    pruned_layers = 0
    target_experts: int | None = None

    for name, mod in model.named_modules():
        if name not in keep_plan:
            continue
        keep = keep_plan[name]
        if target_experts is None:
            target_experts = len(keep)
        keep_t = torch.tensor(keep, dtype=torch.long, device=mod.gate.weight.device)

        with torch.no_grad():
            mod.gate.weight = nn.Parameter(mod.gate.weight.data[keep_t].contiguous(), requires_grad=False)
            if hasattr(mod.gate, "num_experts"):
                mod.gate.num_experts = len(keep)

            experts = mod.experts
            if hasattr(experts, "gate_up_proj") and hasattr(experts, "down_proj"):
                dev_e = experts.gate_up_proj.device
                keep_e = keep_t.to(dev_e)
                experts.gate_up_proj = nn.Parameter(experts.gate_up_proj.data[keep_e].contiguous(), requires_grad=False)
                experts.down_proj = nn.Parameter(experts.down_proj.data[keep_e].contiguous(), requires_grad=False)
                experts.num_experts = len(keep)
            elif isinstance(experts, nn.ModuleList):
                kept_modules = nn.ModuleList([experts[idx] for idx in keep])
                mod.experts = kept_modules
            pruned_layers += 1

    if drop_mtp and hasattr(model, "mtp"):
        delattr(model, "mtp")
    if drop_vision:
        for attr in ("visual", "vision_tower"):
            if hasattr(model, attr):
                delattr(model, attr)
        lm = getattr(model, "model", None)
        if lm is not None and hasattr(lm, "visual"):
            delattr(lm, "visual")

    if target_experts is not None and hasattr(model, "config"):
        _update_config_experts(model.config, target_experts)

    return {"pruned_layers": pruned_layers, "target_experts": target_experts}


_PER_EXPERT_RE = re.compile(r"^(.*)\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.(weight|weight_scale_inv)$")
_FUSED_EXPERT_RE = re.compile(r"^(.*)\.experts\.(gate_up_proj|down_proj)(_scale_inv)?$")
_GATE_WEIGHT_RE = re.compile(r"^(.*)\.gate\.weight$")


def prune_safetensors_dir(
    src_dir: Path,
    dst_dir: Path,
    keep_plan: dict[str, list[int]],
    *,
    drop_mtp: bool = True,
    drop_vision: bool = True,
    dense_overrides: dict[str, torch.Tensor] | None = None,
    symlink_ple: bool = True,
) -> dict[str, Any]:
    """Stream safetensors shards from `src_dir` to `dst_dir`, applying `keep_plan` with low RAM.

    Supports both BF16 fused 3D tensors (`experts.gate_up_proj` / `experts.down_proj`)
    and FP8 per-expert tensors (`experts.<id>.{gate,up,down}_proj.weight[_scale_inv]`).
    When `dense_overrides` is provided, replaces matching dense weights (e.g. merged Kuon LoRA
    weights) in-stream, and when `symlink_ple` is True, symlinks pure PLE shards to save ~20 GB disk.
    """
    from safetensors.torch import load_file, save_file

    dst_dir.mkdir(parents=True, exist_ok=True)
    index_path = src_dir / "model.safetensors.index.json"
    if index_path.is_file():
        index_data = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map: dict[str, str] = index_data["weight_map"]
        shard_files = sorted(set(weight_map.values()))
    else:
        shard_files = ["model.safetensors"]
        weight_map = {}

    overrides = dense_overrides or {}
    remap_by_prefix: dict[str, dict[int, int]] = {}
    keep_by_prefix: dict[str, list[int]] = {}
    target_experts = 0
    for k, keep in keep_plan.items():
        target_experts = len(keep)
        keep_by_prefix[k] = keep
        remap_by_prefix[k] = {old_idx: new_idx for new_idx, old_idx in enumerate(keep)}

    new_weight_map: dict[str, str] = {}
    total_size = 0
    kept_tensors = 0
    dropped_tensors = 0
    overridden_tensors = 0

    # Identify shards containing only PLE ngram_embedding.shard_* tensors so they can be symlinked.
    shard_keys: dict[str, list[str]] = {}
    for k, sh in weight_map.items():
        shard_keys.setdefault(sh, []).append(k)

    for shard_name in shard_files:
        src_shard = src_dir / shard_name
        dst_shard = dst_dir / shard_name
        keys_in_shard = shard_keys.get(shard_name, [])
        if (
            symlink_ple
            and keys_in_shard
            and all(".ngram_embedding.shard_" in k or k.endswith(".ngram_embedding.weight_scale") for k in keys_in_shard)
            and not any(k in overrides for k in keys_in_shard)
        ):
            if dst_shard.exists() or dst_shard.is_symlink():
                dst_shard.unlink()
            dst_shard.symlink_to(src_shard.resolve())
            for k in keys_in_shard:
                new_weight_map[k] = shard_name
                kept_tensors += 1
            total_size += src_shard.stat().st_size
            continue

        tensors = load_file(str(src_shard), device="cpu")
        out_tensors: dict[str, torch.Tensor] = {}

        for key, tensor in tensors.items():
            if drop_mtp and (key.startswith("mtp.") or ".mtp." in key):
                dropped_tensors += 1
                continue
            if drop_vision and (
                key.startswith("visual.") or key.startswith("model.visual.") or ".vision_tower." in key
            ):
                dropped_tensors += 1
                continue
            if key in overrides:
                out_tensors[key] = overrides[key].contiguous()
                kept_tensors += 1
                overridden_tensors += 1
                continue

            m_per = _PER_EXPERT_RE.match(key)
            if m_per:
                mlp_prefix, exp_str, proj, suffix = m_per.groups()
                remap = remap_by_prefix.get(mlp_prefix)
                if remap is not None:
                    old_idx = int(exp_str)
                    if old_idx not in remap:
                        dropped_tensors += 1
                        continue
                    new_key = f"{mlp_prefix}.experts.{remap[old_idx]}.{proj}.{suffix}"
                    out_tensors[new_key] = tensor.contiguous()
                    kept_tensors += 1
                    continue

            m_fused = _FUSED_EXPERT_RE.match(key)
            if m_fused:
                mlp_prefix = m_fused.group(1)
                keep = keep_by_prefix.get(mlp_prefix)
                if keep is not None:
                    keep_t = torch.tensor(keep, dtype=torch.long)
                    out_tensors[key] = tensor[keep_t].contiguous()
                    kept_tensors += 1
                    continue

            m_gate = _GATE_WEIGHT_RE.match(key)
            if m_gate:
                mlp_prefix = m_gate.group(1)
                keep = keep_by_prefix.get(mlp_prefix)
                if keep is not None:
                    keep_t = torch.tensor(keep, dtype=torch.long)
                    out_tensors[key] = tensor[keep_t].contiguous()
                    kept_tensors += 1
                    continue

            out_tensors[key] = tensor
            kept_tensors += 1

        if out_tensors:
            save_file(out_tensors, str(dst_dir / shard_name))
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
        if item.name == "config.json":
            cfg = json.loads(item.read_text(encoding="utf-8"))
            if "num_experts" in cfg:
                cfg["num_experts"] = target_experts
            if isinstance(cfg.get("text_config"), dict) and "num_experts" in cfg["text_config"]:
                cfg["text_config"]["num_experts"] = target_experts
            if drop_mtp and isinstance(cfg.get("text_config"), dict):
                cfg["text_config"]["mtp_num_hidden_layers"] = 0
            dst_item.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        elif item.is_dir():
            shutil.copytree(item, dst_item, dirs_exist_ok=True)
        elif item.is_file():
            shutil.copy2(item, dst_item)

    return {
        "target_experts": target_experts,
        "kept_tensors": kept_tensors,
        "dropped_tensors": dropped_tensors,
        "overridden_tensors": overridden_tensors,
        "total_bytes": total_size,
    }


def _run_calibration(
    model: nn.Module,
    tokenizer: Any,
    texts: list[str],
    *,
    max_seq_len: int,
) -> dict[str, ReapLayerStats]:
    stats_map, remove_hooks = attach_reap_hooks(model)
    device = next((p.device for p in model.parameters() if p.device.type != "meta"), torch.device("cpu"))
    try:
        model.eval()
        with torch.no_grad():
            for i, text in enumerate(texts):
                enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_seq_len)
                input_ids = enc["input_ids"].to(device)
                attn_mask = enc.get("attention_mask")
                kwargs: dict[str, Any] = {"input_ids": input_ids, "use_cache": False}
                if attn_mask is not None:
                    kwargs["attention_mask"] = attn_mask.to(device)
                model(**kwargs)
                if (i + 1) % 16 == 0 or (i + 1) == len(texts):
                    print(f"[reap] calibrated {i + 1}/{len(texts)} samples", flush=True)
    finally:
        remove_hooks()
    return stats_map


def summarize_reap(stats_map: dict[str, ReapLayerStats], keep_plan: dict[str, list[int]]) -> dict[str, Any]:
    """Produce compact per-layer REAP diagnostics (hit coverage and saliency ratio)."""
    per_layer = {}
    dead_total = 0
    experts_total = 0
    for name, st in stats_map.items():
        sc = st.scores()
        kept = keep_plan[name]
        dead = int((st.hit_count == 0).sum().item())
        dead_total += dead
        experts_total += st.num_experts
        kept_mass = float(sc[kept].sum().item())
        total_mass = float(sc.sum().item())
        per_layer[name] = {
            "num_experts": st.num_experts,
            "kept_experts": len(kept),
            "dead_experts": dead,
            "saliency_retention": round(kept_mass / max(total_mass, 1e-12), 4),
        }
    return {
        "layers": len(stats_map),
        "dead_experts_total": dead_total,
        "experts_total": experts_total,
        "per_layer": per_layer,
    }


def estimate_gguf_bytes(target_experts: int) -> dict[str, float]:
    """Return analytical parameter count (B) and approximate non-PLE GGUF GiB sizes for Qwen4-35B-A3B."""
    dense_and_head = 2.88e9
    routed_full = 32.21e9
    active_params = dense_and_head + routed_full * (target_experts / 256.0)
    return {
        "params_b": round(active_params / 1e9, 2),
        "iq4_xs_gib": round(active_params * 0.55 / (2**30), 2),
        "iq3_xs_gib": round(active_params * 0.42 / (2**30), 2),
        "iq2_xxs_gib": round(active_params * 0.31 / (2**30), 2),
        "ple_iq4_nl_ssd_gib": 10.73,
    }


def extract_lora_target_weights(model: nn.Module, target_modules: list[str]) -> dict[str, torch.Tensor]:
    """Collect CPU BF16 weights for merged LoRA target projections so shards can be patched cleanly."""
    targets = set(target_modules)
    out: dict[str, torch.Tensor] = {}
    for name, mod in model.named_modules():
        leaf = name.rsplit(".", 1)[-1]
        if leaf not in targets or "experts" in name or name.startswith("mtp.") or "visual" in name:
            continue
        w = getattr(mod, "weight", None)
        if isinstance(w, torch.Tensor) and w.device.type != "meta":
            out[f"{name}.weight"] = w.detach().to(dtype=torch.bfloat16, device="cpu").contiguous()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B-FP8", help="Base HF model ID or local path")
    ap.add_argument("--adapter-dir", type=Path, default=None, help="Optional Kuon 1.1 PEFT LoRA directory to merge")
    ap.add_argument("--target-experts", type=int, default=64, help="Kept experts per layer (e.g. 64, 96, 128)")
    ap.add_argument("--calib-jsonl", type=Path, default=Path("data/kuon11-nemo3-distill/sft_train.jsonl"))
    ap.add_argument("--max-calib-samples", type=int, default=64)
    ap.add_argument("--max-seq-len", type=int, default=512)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--drop-mtp", action="store_true", default=True)
    ap.add_argument("--drop-vision", action="store_true", default=True)
    ap.add_argument("--save-plan-only", action="store_true", help="Write reap_plan.json + imatrix_calib.txt without saving model")
    ap.add_argument("--apply-plan", type=Path, default=None, help="Apply an existing reap_plan.json shard-by-shard")
    ap.add_argument("--src-snapshot", type=Path, default=None, help="Local HF snapshot dir for --apply-plan")
    ap.add_argument("--stream-shards", action="store_true", help="Export via low-RAM shard streaming + PLE symlinks instead of save_pretrained")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.apply_plan is not None:
        plan = json.loads(args.apply_plan.read_text(encoding="utf-8"))
        src = args.src_snapshot or Path(args.model)
        res = prune_safetensors_dir(src, args.out_dir, plan, drop_mtp=args.drop_mtp, drop_vision=args.drop_vision)
        print(json.dumps({"applied_plan": res, "estimate": estimate_gguf_bytes(res["target_experts"])}, indent=2))
        return

    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    texts = build_calibration_texts(args.calib_jsonl, max_samples=args.max_calib_samples)
    imatrix_path = args.out_dir / "imatrix_calib.txt"
    imatrix_path.write_text("\n\n".join(texts) + "\n", encoding="utf-8")
    print(f"[reap] prepared {len(texts)} calibration texts -> {imatrix_path}", flush=True)

    model_src = Path(args.model)
    if not model_src.is_dir():
        model_src = Path(snapshot_download(repo_id=args.model))

    tok = AutoTokenizer.from_pretrained(str(model_src), trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(model_src),
        trust_remote_code=True,
        device_map="auto",
        low_cpu_mem_usage=True,
        torch_dtype="auto",
    )

    dense_overrides: dict[str, torch.Tensor] = {}
    if args.adapter_dir is not None:
        from peft import PeftModel

        cfg_data = json.loads((Path(args.adapter_dir) / "adapter_config.json").read_text(encoding="utf-8"))
        target_modules = list(cfg_data.get("target_modules") or [])
        print(f"[reap] loading and merging LoRA from {args.adapter_dir}...", flush=True)
        model = PeftModel.from_pretrained(model, str(args.adapter_dir))
        model = model.merge_and_unload()
        if args.stream_shards and target_modules:
            dense_overrides = extract_lora_target_weights(model, target_modules)
            print(f"[reap] extracted {len(dense_overrides)} merged dense tensors for shard streaming", flush=True)

    stats_map = _run_calibration(model, tok, texts, max_seq_len=args.max_seq_len)
    keep_plan = build_keep_plan(stats_map, args.target_experts)
    report = summarize_reap(stats_map, keep_plan)
    report["size_estimate"] = estimate_gguf_bytes(args.target_experts)

    (args.out_dir / "reap_plan.json").write_text(json.dumps(keep_plan, indent=2), encoding="utf-8")
    (args.out_dir / "reap_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[reap] report saved -> {args.out_dir / 'reap_report.json'}", flush=True)

    if args.save_plan_only:
        print(json.dumps(report["size_estimate"], indent=2))
        return

    if args.stream_shards:
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        prune_stats = prune_safetensors_dir(
            model_src,
            args.out_dir,
            keep_plan,
            drop_mtp=args.drop_mtp,
            drop_vision=args.drop_vision,
            dense_overrides=dense_overrides,
            symlink_ple=True,
        )
        print(json.dumps({"stream_pruned": prune_stats, "estimate": report["size_estimate"]}, indent=2))
        return

    prune_stats = prune_in_memory_model(model, keep_plan, drop_mtp=args.drop_mtp, drop_vision=args.drop_vision)
    model.save_pretrained(str(args.out_dir), safe_serialization=True)
    tok.save_pretrained(str(args.out_dir))
    print(json.dumps({"pruned": prune_stats, "estimate": report["size_estimate"]}, indent=2))


if __name__ == "__main__":
    main()
