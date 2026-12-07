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
import os
import re
import shutil
import time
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
                non_sys_parts = []
                all_parts = []
                for msg in row["messages"]:
                    if isinstance(msg, dict):
                        role = str(msg.get("role") or msg.get("from") or "user").strip()
                        content = str(msg.get("content") or msg.get("value") or "").strip()
                        if content:
                            formatted = f"{role}: {content}"
                            all_parts.append(formatted)
                            if role.lower() != "system":
                                non_sys_parts.append(formatted)
                text = "\n".join(non_sys_parts if non_sys_parts else all_parts)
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

    def scores(self, mode: str = "frequency_weighted") -> torch.Tensor:
        """Return per-expert REAP saliency scores.

        - ``frequency_weighted`` (default): total gate-weighted activation mass
          ``sum_t g_j(x_t) * ||f_j(x_t)||_2``. Prevents 1-hit rare outliers from
          outranking workhorse experts when calibration tokens are limited.
        - ``conditional_mean``: original REAP mean over hit tokens only.
        """
        if mode == "frequency_weighted":
            return self.saliency_sum.clone()
        if mode == "conditional_mean":
            out = torch.zeros(self.num_experts, dtype=torch.float64)
            mask = self.hit_count > 0
            out[mask] = self.saliency_sum[mask] / self.hit_count[mask].to(torch.float64)
            return out
        raise ValueError(f"Unsupported REAP scoring mode: {mode}")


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
    if hasattr(experts, "gate_up_proj_scale_inv") and hasattr(experts, "linear"):
        gate_up = experts.linear(
            x,
            experts.gate_up_proj[expert_idx],
            experts.gate_up_proj_scale_inv[expert_idx],
        )
        if hasattr(experts, "_apply_gate"):
            inter = experts._apply_gate(gate_up)
        else:
            gate, up = gate_up.chunk(2, dim=-1)
            inter = getattr(experts, "act_fn", F.silu)(gate) * up
        return experts.linear(
            inter,
            experts.down_proj[expert_idx],
            experts.down_proj_scale_inv[expert_idx],
        )
    w_gu = experts.gate_up_proj[expert_idx].to(device=x.device, dtype=x.dtype)
    w_dn = experts.down_proj[expert_idx].to(device=x.device, dtype=x.dtype)
    gate, up = F.linear(x, w_gu).chunk(2, dim=-1)
    act_fn = getattr(experts, "act_fn", F.silu)
    return F.linear(act_fn(gate) * up, w_dn)


def _install_torch_fp8_fallback() -> bool:
    """Replace Triton finegrained_fp8_linear with a pure-PyTorch dequant+matmul fallback.

    Avoids both Triton CPU-tensor errors on hybrid CPU/GPU device maps and missing
    `kernels-community/finegrained-fp8` wheels for newer PyTorch/CUDA builds.
    """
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
        w = dequant_fn(
            weight.to(dev),
            weight_scale_inv.to(dev),
            block_size,
            input.dtype,
        )
        b = bias.to(device=dev, dtype=input.dtype) if bias is not None else None
        return F.linear(input, w, b)

    ffp8.finegrained_fp8_linear = _torch_fp8_linear
    return True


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

            pre_hook = _make_experts_pre_hook(name, stats)
            is_fp8_experts = hasattr(mod.experts, "gate_up_proj_scale_inv") and hasattr(mod.experts, "linear")
            if is_fp8_experts:
                attr_name = "_old_forward" if hasattr(mod.experts, "_old_forward") else "forward"
                orig_fn = getattr(mod.experts, attr_name)

                def _make_fused_fp8_forward(exp_mod: nn.Module, layer_stats: ReapLayerStats):
                    def _fused_forward(
                        hidden_states: torch.Tensor,
                        top_k_index: torch.Tensor,
                        top_k_weights: torch.Tensor,
                    ) -> torch.Tensor:
                        x2 = hidden_states.reshape(-1, hidden_states.shape[-1])
                        idx2 = top_k_index.reshape(-1, top_k_index.shape[-1])
                        w2 = top_k_weights.reshape(-1, top_k_weights.shape[-1])
                        out2 = torch.zeros_like(x2, dtype=torch.float32)
                        with torch.no_grad():
                            for j in idx2.unique().tolist():
                                j_int = int(j)
                                if j_int < 0 or j_int >= layer_stats.num_experts:
                                    continue
                                token_idx, top_k_pos = torch.where(idx2 == j_int)
                                if token_idx.numel() == 0:
                                    continue
                                proj_out = _compute_3d_expert_out(exp_mod, x2[token_idx], j_int)
                                rw = w2[token_idx, top_k_pos]
                                layer_stats.update(j_int, rw, proj_out)
                                weighted_out = proj_out * rw.unsqueeze(-1).to(proj_out.dtype)
                                out2.index_add_(0, token_idx, weighted_out.to(out2.dtype))
                        return out2.reshape(hidden_states.shape).to(hidden_states.dtype)
                    return _fused_forward

                setattr(mod.experts, attr_name, _make_fused_fp8_forward(mod.experts, stats))

                class _RestoreAttrHandle:
                    def __init__(self, target_mod: nn.Module, attr: str, fn: Callable[..., Any]) -> None:
                        self._mod = target_mod
                        self._attr = attr
                        self._fn = fn

                    def remove(self) -> None:
                        setattr(self._mod, self._attr, self._fn)

                handles.append(_RestoreAttrHandle(mod.experts, attr_name, orig_fn))
            elif hasattr(mod.experts, "_old_forward"):
                orig_old_forward = mod.experts._old_forward

                def _make_wrapped_old_forward(exp_mod: nn.Module, orig_fn: Callable[..., Any], hook_fn: Callable[..., Any]):
                    def _wrapped(*f_args: Any, **f_kwargs: Any) -> Any:
                        call_args = f_args
                        if not call_args and "hidden_states" in f_kwargs:
                            call_args = tuple(
                                x for x in (
                                    f_kwargs.get("hidden_states"),
                                    f_kwargs.get("top_k_index"),
                                    f_kwargs.get("top_k_weights"),
                                ) if x is not None
                            )
                        hook_fn(exp_mod, call_args)
                        return orig_fn(*f_args, **f_kwargs)
                    return _wrapped

                mod.experts._old_forward = _make_wrapped_old_forward(mod.experts, orig_old_forward, pre_hook)

                class _RestoreHandle:
                    def __init__(self, target_mod: nn.Module, orig_fn: Callable[..., Any]) -> None:
                        self._mod = target_mod
                        self._orig = orig_fn

                    def remove(self) -> None:
                        self._mod._old_forward = self._orig

                handles.append(_RestoreHandle(mod.experts, orig_old_forward))
            else:
                handles.append(mod.experts.register_forward_pre_hook(pre_hook))

    def remove_hooks() -> None:
        for h in handles:
            h.remove()
        handles.clear()
        cached_routing.clear()

    return stats_map, remove_hooks


def build_keep_plan(
    stats_map: dict[str, ReapLayerStats],
    target_experts: int,
    *,
    scoring: str = "frequency_weighted",
) -> dict[str, list[int]]:
    """Build `{moe_layer_name: [sorted kept expert indices]}` from accumulated REAP statistics."""
    return {
        name: select_experts_to_keep(st.scores(mode=scoring), target_experts, st.router_weight_sum)
        for name, st in stats_map.items()
    }


def save_reap_stats(stats_map: dict[str, ReapLayerStats], path: Path) -> None:
    """Persist full unpruned per-layer REAP statistics for fast multi-cutoff experimentation."""
    payload = {
        name: {
            "num_experts": st.num_experts,
            "saliency_sum": [float(x) for x in st.saliency_sum.tolist()],
            "router_weight_sum": [float(x) for x in st.router_weight_sum.tolist()],
            "hit_count": [int(x) for x in st.hit_count.tolist()],
        }
        for name, st in stats_map.items()
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_reap_stats(path: Path) -> dict[str, ReapLayerStats]:
    """Load persisted per-layer REAP statistics back into `ReapLayerStats` objects."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    out: dict[str, ReapLayerStats] = {}
    for name, item in raw.items():
        st = ReapLayerStats(layer_name=name, num_experts=int(item["num_experts"]))
        st.saliency_sum = torch.tensor(item["saliency_sum"], dtype=torch.float64)
        st.router_weight_sum = torch.tensor(item["router_weight_sum"], dtype=torch.float64)
        st.hit_count = torch.tensor(item["hit_count"], dtype=torch.long)
        out[name] = st
    return out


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
        remap = {old_idx: new_idx for new_idx, old_idx in enumerate(keep)}
        variants = {k}
        if k.startswith("model.layers."):
            variants.add("model.language_model." + k[len("model."):])
        elif k.startswith("model.language_model.layers."):
            variants.add("model." + k[len("model.language_model."):])
        for v in variants:
            keep_by_prefix[v] = keep
            remap_by_prefix[v] = remap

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


def _assert_single_device(model: nn.Module, *, allow_split: bool = False) -> None:
    """Warn/fail when layers are spread across devices.

    Qwen4's MoE blocks prefer Triton FP8 grouped-GEMM kernels that only accept CUDA
    tensors, so a model sharded by device_map="auto" onto CPU breaks at the first
    forward pass. With an eager experts implementation the same layers run as plain
    PyTorch ops, which tolerate CPU placement (slower, but valid for calibration).
    """
    devices = {p.device.type for p in model.parameters() if p.device.type != "meta"}
    if "cpu" in devices and "cuda" in devices:
        message = (
            "model is split across CPU and CUDA (device_map sharding). Qwen4's Triton FP8 "
            "MoE kernels require every layer on the GPU; pass --experts-impl eager to use "
            "plain PyTorch ops, or use a GPU whose VRAM fits the whole model (~40 GB for FP8)."
        )
        if not allow_split:
            raise RuntimeError(message)
        print(f"[reap] warning: {message}", flush=True)


def _run_calibration(
    model: nn.Module,
    tokenizer: Any,
    texts: list[str],
    *,
    max_seq_len: int,
    allow_split: bool = False,
) -> dict[str, ReapLayerStats]:
    stats_map, remove_hooks = attach_reap_hooks(model)
    _assert_single_device(model, allow_split=allow_split)
    device = next((p.device for p in model.parameters() if p.device.type != "meta"), torch.device("cpu"))
    try:
        model.eval()
        with torch.no_grad():
            for i, text in enumerate(texts):
                t_s = time.perf_counter()
                enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_seq_len)
                input_ids = enc["input_ids"].to(device)
                attn_mask = enc.get("attention_mask")
                kwargs: dict[str, Any] = {"input_ids": input_ids, "use_cache": False}
                if attn_mask is not None:
                    kwargs["attention_mask"] = attn_mask.to(device)
                model(**kwargs)
                print(
                    f"[reap] calibrated {i + 1}/{len(texts)} samples ({time.perf_counter() - t_s:.1f}s)",
                    flush=True,
                )
    finally:
        remove_hooks()
    return stats_map


def summarize_reap(
    stats_map: dict[str, ReapLayerStats],
    keep_plan: dict[str, list[int]],
    *,
    scoring: str = "frequency_weighted",
) -> dict[str, Any]:
    """Produce compact per-layer REAP diagnostics (hit coverage, mass retention, and saliency ratio)."""
    per_layer = {}
    dead_total = 0
    experts_total = 0
    mass_rets: list[float] = []
    sal_rets: list[float] = []
    for name, st in stats_map.items():
        sc = st.scores(mode=scoring)
        mass = st.saliency_sum
        kept = keep_plan[name]
        dead = int((st.hit_count == 0).sum().item())
        dead_total += dead
        experts_total += st.num_experts
        kept_mass = float(mass[kept].sum().item())
        total_mass = float(mass.sum().item())
        m_ret = round(kept_mass / max(total_mass, 1e-12), 4)
        kept_sal = float(sc[kept].sum().item())
        total_sal = float(sc.sum().item())
        s_ret = round(kept_sal / max(total_sal, 1e-12), 4)
        mass_rets.append(m_ret)
        sal_rets.append(s_ret)
        per_layer[name] = {
            "num_experts": st.num_experts,
            "kept_experts": len(kept),
            "dead_experts": dead,
            "mass_retention": m_ret,
            "saliency_retention": s_ret,
        }
    return {
        "layers": len(stats_map),
        "scoring": scoring,
        "dead_experts_total": dead_total,
        "experts_total": experts_total,
        "mean_mass_retention": round(sum(mass_rets) / max(len(mass_rets), 1), 4),
        "min_mass_retention": min(mass_rets) if mass_rets else 0.0,
        "mean_saliency_retention": round(sum(sal_rets) / max(len(sal_rets), 1), 4),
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


def merge_lora_to_dense_overrides(
    model_src: Path,
    adapter_dir: Path,
) -> dict[str, torch.Tensor]:
    """Merge PEFT LoRA weights directly against base dense safetensors on CPU (<4 GB RAM)."""
    from safetensors.torch import load_file

    cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    r = int(cfg["r"])
    alpha = float(cfg.get("lora_alpha", r))
    scaling = alpha / math.sqrt(r) if cfg.get("use_rslora") else alpha / r

    lora_sd = load_file(str(adapter_dir / "adapter_model.safetensors"), device="cpu")
    pairs: dict[str, dict[str, torch.Tensor]] = {}
    for k, v in lora_sd.items():
        if ".lora_A." in k:
            base_k = k.split(".lora_A.")[0].removeprefix("base_model.model.") + ".weight"
            pairs.setdefault(base_k, {})["A"] = v
        elif ".lora_B." in k:
            base_k = k.split(".lora_B.")[0].removeprefix("base_model.model.") + ".weight"
            pairs.setdefault(base_k, {})["B"] = v

    index_path = model_src / "model.safetensors.index.json"
    if index_path.is_file():
        wm = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        by_shard: dict[str, list[str]] = {}
        for base_k in pairs:
            sh = wm.get(base_k)
            if sh:
                by_shard.setdefault(sh, []).append(base_k)
    else:
        by_shard = {"model.safetensors": list(pairs.keys())}

    overrides: dict[str, torch.Tensor] = {}
    for sh, keys in by_shard.items():
        sd = load_file(str(model_src / sh), device="cpu")
        for base_k in keys:
            if base_k not in sd or "A" not in pairs[base_k] or "B" not in pairs[base_k]:
                continue
            w = sd[base_k]
            delta = (pairs[base_k]["B"].float() @ pairs[base_k]["A"].float()) * scaling
            overrides[base_k] = (w.float() + delta).to(dtype=w.dtype).contiguous()
    return overrides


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
    ap.add_argument("--imatrix-samples", type=int, default=256, help="Total calibration texts written to imatrix_calib.txt")
    ap.add_argument(
        "--scoring",
        default="frequency_weighted",
        choices=["frequency_weighted", "conditional_mean"],
        help="REAP expert scoring method",
    )
    ap.add_argument("--max-seq-len", type=int, default=512)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--drop-mtp", action="store_true", default=True)
    ap.add_argument("--drop-vision", action="store_true", default=True)
    ap.add_argument("--save-plan-only", action="store_true", help="Write reap_stats.json + reap_plan.json + imatrix_calib.txt without saving model")
    ap.add_argument("--apply-plan", type=Path, default=None, help="Apply an existing reap_plan.json shard-by-shard")
    ap.add_argument("--from-stats", type=Path, default=None, help="Recompute keep_plan for --target-experts from saved reap_stats.json and apply to shards")
    ap.add_argument("--src-snapshot", type=Path, default=None, help="Local HF snapshot dir for --apply-plan / --from-stats")
    ap.add_argument("--stream-shards", action="store_true", help="Export via low-RAM shard streaming + PLE symlinks instead of save_pretrained")
    ap.add_argument("--offload-dir", type=Path, default=None, help="Disk offload dir for low-RAM machines (<48 GB RAM)")
    ap.add_argument(
        "--load-4bit",
        action="store_true",
        help="Load the base model in NF4 (bitsandbytes) for calibration so it fits in GPU VRAM; "
        "shard export still reads the original weights, so pruning quality is unaffected by the quantized calibration copy",
    )
    ap.add_argument(
        "--experts-impl",
        default=None,
        choices=["eager", "batched_mm", "grouped_mm"],
        help="Experts kernel implementation for calibration. 'eager' uses plain PyTorch ops, "
        "which is the only option that tolerates layers offloaded to CPU",
    )
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.apply_plan is not None:
        from huggingface_hub import snapshot_download

        plan = json.loads(args.apply_plan.read_text(encoding="utf-8"))
        src = args.src_snapshot or Path(args.model)
        if not src.is_dir():
            src = Path(snapshot_download(repo_id=str(src)))
        dense_overrides_apply: dict[str, torch.Tensor] = {}
        if args.adapter_dir is not None:
            print(f"[reap] merging LoRA on CPU shards from {args.adapter_dir}...", flush=True)
            dense_overrides_apply = merge_lora_to_dense_overrides(src, Path(args.adapter_dir))
            print(f"[reap] merged {len(dense_overrides_apply)} dense tensors (<4 GB RAM)", flush=True)
        res = prune_safetensors_dir(
            src,
            args.out_dir,
            plan,
            drop_mtp=args.drop_mtp,
            drop_vision=args.drop_vision,
            dense_overrides=dense_overrides_apply,
            symlink_ple=True,
        )
        print(json.dumps({"applied_plan": res, "estimate": estimate_gguf_bytes(res["target_experts"])}, indent=2))
        return

    if args.from_stats is not None:
        from huggingface_hub import snapshot_download

        stats_map = load_reap_stats(args.from_stats)
        keep_plan = build_keep_plan(stats_map, args.target_experts, scoring=args.scoring)
        report = summarize_reap(stats_map, keep_plan, scoring=args.scoring)
        report["size_estimate"] = estimate_gguf_bytes(args.target_experts)
        (args.out_dir / "reap_plan.json").write_text(json.dumps(keep_plan, indent=2), encoding="utf-8")
        (args.out_dir / "reap_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(
            f"[reap] from-stats target={args.target_experts} scoring={args.scoring} "
            f"mean_mass_retention={report['mean_mass_retention']} min_mass_retention={report['min_mass_retention']}",
            flush=True,
        )
        if args.save_plan_only:
            print(json.dumps({"estimate": report["size_estimate"], "mean_mass_retention": report["mean_mass_retention"]}, indent=2))
            return

        src = args.src_snapshot or Path(args.model)
        if not src.is_dir():
            src = Path(snapshot_download(repo_id=str(src)))
        dense_overrides_stats: dict[str, torch.Tensor] = {}
        if args.adapter_dir is not None:
            print(f"[reap] merging LoRA on CPU shards from {args.adapter_dir}...", flush=True)
            dense_overrides_stats = merge_lora_to_dense_overrides(src, Path(args.adapter_dir))
            print(f"[reap] merged {len(dense_overrides_stats)} dense tensors (<4 GB RAM)", flush=True)
        res = prune_safetensors_dir(
            src,
            args.out_dir,
            keep_plan,
            drop_mtp=args.drop_mtp,
            drop_vision=args.drop_vision,
            dense_overrides=dense_overrides_stats,
            symlink_ple=True,
        )
        print(json.dumps({"from_stats_pruned": res, "estimate": report["size_estimate"]}, indent=2))
        return

    from huggingface_hub import snapshot_download
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    imatrix_n = max(args.max_calib_samples, args.imatrix_samples)
    all_texts = build_calibration_texts(args.calib_jsonl, max_samples=imatrix_n)
    texts = all_texts[: args.max_calib_samples]
    imatrix_path = args.out_dir / "imatrix_calib.txt"
    imatrix_path.write_text("\n\n".join(all_texts) + "\n", encoding="utf-8")
    print(
        f"[reap] prepared {len(texts)} forward-calib texts & {len(all_texts)} imatrix texts "
        f"({imatrix_path.stat().st_size / 1024:.1f} KB) -> {imatrix_path}",
        flush=True,
    )

    model_src = Path(args.model)
    if not model_src.is_dir():
        model_src = Path(snapshot_download(repo_id=args.model))

    tok = AutoTokenizer.from_pretrained(str(model_src), trust_remote_code=True)
    load_kwargs: dict[str, Any] = {
        "trust_remote_code": True,
        "device_map": "auto",
        "low_cpu_mem_usage": True,
        "torch_dtype": "auto",
    }
    if args.load_4bit:
        from transformers import BitsAndBytesConfig

        # FP8 checkpoints dequantize to bf16 on <8.9 GPUs and do not fit in 24 GB.
        # NF4 keeps the full model on one GPU (~20 GB) so every layer stays on CUDA,
        # which is required because the custom Triton MoE kernels cannot take CPU tensors.
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        load_kwargs.pop("torch_dtype", None)
        load_kwargs.pop("low_cpu_mem_usage", None)
        load_kwargs.pop("device_map", None)
        load_kwargs["device_map"] = {"": torch.cuda.current_device()}
    elif args.offload_dir is not None:
        total_ram_gib = 12.0
        if hasattr(os, "sysconf") and "SC_PAGE_SIZE" in os.sysconf_names and "SC_PHYS_PAGES" in os.sysconf_names:
            total_ram_gib = (os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")) / (2**30)
        hybrid_map = None
        if args.experts_impl == "eager" and torch.cuda.is_available() and total_ram_gib >= 44.0:
            vram_total_gib = torch.cuda.get_device_properties(0).total_memory / (2**30)
            try:
                cfg = AutoConfig.from_pretrained(str(model_src), trust_remote_code=True)
                with torch.device("meta"):
                    meta_model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True)
                layer_prefix = None
                n_layers = 0
                for mod_name, mod_obj in meta_model.named_modules():
                    if isinstance(mod_obj, nn.ModuleList) and mod_name.endswith("layers") and len(mod_obj) > 0:
                        layer_prefix = mod_name
                        n_layers = len(mod_obj)
                        break
                if layer_prefix and n_layers > 0:
                    n_gpu = min(n_layers, max(0, int((vram_total_gib - 6.5) / 0.90)))
                    dmap: dict[str, int | str] = {}
                    # Walk down the container chain leading to layer_prefix; put every sibling on CPU.
                    chain = layer_prefix.split(".")
                    cur_mod: nn.Module = meta_model
                    cur_prefix = ""
                    for step in chain:
                        for child_name, _ in cur_mod.named_children():
                            full_child = f"{cur_prefix}.{child_name}" if cur_prefix else child_name
                            if child_name != step:
                                dmap[full_child] = "cpu"
                        cur_mod = getattr(cur_mod, step)
                        cur_prefix = f"{cur_prefix}.{step}" if cur_prefix else step
                    gpu_assigned = 0
                    ple_layers: list[int] = []
                    for li in range(n_layers):
                        layer_mod = cur_mod[li]
                        has_ple = any(
                            "ple" in cn.lower() or "ngram" in cn.lower()
                            for cn, _ in layer_mod.named_children()
                        )
                        if has_ple:
                            dmap[f"{layer_prefix}.{li}"] = "cpu"
                            ple_layers.append(li)
                        elif gpu_assigned < n_gpu:
                            dmap[f"{layer_prefix}.{li}"] = 0
                            gpu_assigned += 1
                        else:
                            dmap[f"{layer_prefix}.{li}"] = "cpu"
                    hybrid_map = dmap
                    print(
                        f"[reap] hybrid device_map ({type(meta_model).__name__}): "
                        f"{gpu_assigned}/{n_layers} layers on GPU 0 ({layer_prefix}.*), "
                        f"PLE layers on CPU={ple_layers}, "
                        f"CPU modules={sorted(k for k, v in dmap.items() if v == 'cpu' and not k.startswith(layer_prefix + '.'))}",
                        flush=True,
                    )
                del meta_model
            except Exception as exc:
                print(f"[reap] warning: could not build hybrid device_map ({exc}); falling back to auto", flush=True)
        if hybrid_map is not None:
            load_kwargs["device_map"] = hybrid_map
        else:
            args.offload_dir.mkdir(parents=True, exist_ok=True)
            load_kwargs["offload_folder"] = str(args.offload_dir)
            load_kwargs["offload_state_dict"] = True
            cpu_gib = max(8, int(total_ram_gib * 0.78))
            max_mem: dict[int | str, str] = {"cpu": f"{cpu_gib}GiB"}
            if torch.cuda.is_available():
                vram_gib = max(1, int(torch.cuda.get_device_properties(0).total_memory / (2**30)) - 2)
                max_mem[0] = f"{vram_gib}GiB"
            load_kwargs["max_memory"] = max_mem

    dense_overrides: dict[str, torch.Tensor] = {}
    if args.adapter_dir is not None and (args.stream_shards or args.offload_dir is not None):
        print(f"[reap] merging LoRA on CPU shards from {args.adapter_dir}...", flush=True)
        dense_overrides = merge_lora_to_dense_overrides(model_src, Path(args.adapter_dir))
        print(f"[reap] merged {len(dense_overrides)} dense tensors (<4 GB RAM)", flush=True)

    model = AutoModelForCausalLM.from_pretrained(str(model_src), **load_kwargs)
    # Pin any PLE/ngram-bearing layer (e.g. Qwen4 layers.1 with 19.07 GiB ngram table)
    # to execute on CPU instead of letting accelerate's AlignDevicesHook onload 19 GiB to GPU.
    for mod_name, mod_obj in model.named_modules():
        if any("ple" in cn.lower() or "ngram" in cn.lower() for cn, _ in mod_obj.named_children()):
            pinned = 0
            for sub in mod_obj.modules():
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
            mod_obj.to("cpu")
            for sub in mod_obj.modules():
                for attr_k, attr_v in list(vars(sub).items()):
                    if isinstance(attr_v, torch.Tensor) and attr_v.device.type != "cpu" and attr_v.device.type != "meta":
                        setattr(sub, attr_k, attr_v.to("cpu"))
                    elif isinstance(attr_v, list) and attr_v and all(isinstance(x, torch.Tensor) for x in attr_v):
                        setattr(sub, attr_k, [x.to("cpu") if x.device.type not in ("cpu", "meta") else x for x in attr_v])
            if pinned:
                print(f"[reap] pinned {mod_name} ({pinned} hooks + buffers) to CPU execution (no GPU onload)", flush=True)
    if args.experts_impl is not None:
        setter = getattr(model, "set_experts_implementation", None)
        if setter is None:
            raise RuntimeError(
                "this transformers build has no set_experts_implementation; "
                "update transformers or drop --experts-impl"
            )
        setter(args.experts_impl)
        print(f"[reap] experts implementation -> {args.experts_impl}", flush=True)
        if args.experts_impl == "eager" and _install_torch_fp8_fallback():
            print("[reap] installed pure-PyTorch FP8 linear fallback", flush=True)
    if args.adapter_dir is not None:
        from peft import PeftModel

        cfg_data = json.loads((Path(args.adapter_dir) / "adapter_config.json").read_text(encoding="utf-8"))
        target_modules = list(cfg_data.get("target_modules") or [])
        if args.load_4bit:
            # Quantized weights cannot be merged in place; keep the adapter active for calibration.
            print(f"[reap] attaching LoRA adapter (4-bit calibration, not merged): {args.adapter_dir}", flush=True)
            model = PeftModel.from_pretrained(model, str(args.adapter_dir))
        elif dense_overrides:
            # Patch non-meta in-memory tensors so REAP calibration sees Kuon 1.1 routing
            patched = 0
            for k, w_new in dense_overrides.items():
                candidates = [k]
                if k.startswith("model.language_model."):
                    candidates.append("model." + k[len("model.language_model."):])
                for cand in candidates:
                    parts = cand.split(".")
                    cur: Any = model
                    for p in parts[:-1]:
                        cur = getattr(cur, p, None)
                        if cur is None:
                            break
                    if cur is not None and hasattr(cur, parts[-1]):
                        param = getattr(cur, parts[-1])
                        if isinstance(param, torch.Tensor) and param.device.type != "meta":
                            with torch.no_grad():
                                param.copy_(w_new.to(device=param.device, dtype=param.dtype))
                            patched += 1
                            break
            print(f"[reap] patched {patched}/{len(dense_overrides)} in-memory tensors with LoRA", flush=True)
        else:
            print(f"[reap] loading and merging LoRA from {args.adapter_dir}...", flush=True)
            model = PeftModel.from_pretrained(model, str(args.adapter_dir))
            model = model.merge_and_unload()
            if args.stream_shards and target_modules:
                dense_overrides = extract_lora_target_weights(model, target_modules)
                print(f"[reap] extracted {len(dense_overrides)} merged dense tensors for shard streaming", flush=True)

    stats_map = _run_calibration(
        model,
        tok,
        texts,
        max_seq_len=args.max_seq_len,
        allow_split=args.experts_impl == "eager",
    )
    save_reap_stats(stats_map, args.out_dir / "reap_stats.json")
    keep_plan = build_keep_plan(stats_map, args.target_experts, scoring=args.scoring)
    report = summarize_reap(stats_map, keep_plan, scoring=args.scoring)
    report["size_estimate"] = estimate_gguf_bytes(args.target_experts)

    (args.out_dir / "reap_plan.json").write_text(json.dumps(keep_plan, indent=2), encoding="utf-8")
    (args.out_dir / "reap_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[reap] stats & report saved -> {args.out_dir / 'reap_stats.json'}", flush=True)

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
