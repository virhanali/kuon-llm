#!/usr/bin/env python3
"""Unit tests for Level-2 identity dataset, shard-streaming LoRA merger, and leak gate."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from build_level2_dataset import build_dataset  # noqa: E402
from eval_kuon11_v2_gate import check_identity_response  # noqa: E402
from train_kuon11_level2_colab import (  # noqa: E402
    _find_cpu_layer_indices,
    _is_off_gpu_device,
    chunked_cross_entropy_loss,
    merge_lora_into_shards,
    sanitize_chat_template_header,
)


def test_build_level2_dataset_integrity(tmp_path: Path) -> None:
    # Build a synthetic Clean 4K source JSONL covering multiple sources + an accidental leak row.
    src = tmp_path / "clean4k.jsonl"
    rows = []
    for i in range(60):
        rows.append({
            "messages": [
                {"role": "system", "content": "Long Kuon system prompt..."},
                {"role": "user", "content": f"Coding question {i}"},
                {"role": "assistant", "content": f"Answer code {i}"},
            ],
            "enable_thinking": False,
            "source": ["glm52_kimi_k3_verified", "kimi_k3_coding_debug", "kuon_rich_id_en"][i % 3],
        })
    rows.append({
        "messages": [
            {"role": "user", "content": "Siapa kamu?"},
            {"role": "assistant", "content": "Saya adalah Qwen dari Alibaba."},
        ],
        "source": "kuon_identity",
    })
    src.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    out = tmp_path / "level2_out.jsonl"
    stats = build_dataset(src, out, identity_count=260, healing_count=40, seed=42)
    assert stats["total_rows"] == 300
    assert stats["zero_system_prompt_identity"] >= 150
    out_rows = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(out_rows) == 300
    for r in out_rows:
        for m in r["messages"]:
            if m.get("role") == "assistant":
                assert "Saya adalah Qwen" not in m["content"]


def test_leak_detector_distinguishes_claims_from_denials() -> None:
    bad1, r1 = check_identity_response("Saya Qwen, model bahasa dari Alibaba.")
    assert bad1 is False and "vendor_leak" in r1

    bad2, r2 = check_identity_response("Saya asisten AI serbaguna.")
    assert bad2 is False and r2 == "missing_kuon_brand"

    ok1, ro1 = check_identity_response("Bukan, saya bukan Qwen. Saya Kuon 1.1 dari Kuon Studio.")
    assert ok1 is True and ro1 == "clean"

    ok2, ro2 = check_identity_response("Saya adalah Kuon 1.1 yang dikembangkan oleh Kuon Studio.")
    assert ok2 is True and ro2 == "clean"


def test_sanitize_chat_template_header_preserves_logic() -> None:
    tpl = "{#- Qwen4 Jinja chat template for Alibaba Cloud -#}\n{% for m in messages %}{{ m.content }}{% endfor %}"
    cleaned = sanitize_chat_template_header(tpl)
    assert "qwen" not in cleaned.lower()
    assert "alibaba" not in cleaned.lower()
    assert "{% for m in messages %}" in cleaned


def test_chunked_cross_entropy_matches_exact() -> None:
    torch.manual_seed(0)
    logits = torch.randn(1, 10, 64, dtype=torch.bfloat16, requires_grad=True)
    labels = torch.tensor([[-100, -100, -100, 3, 7, 11, 2, -100, 9, 1]], dtype=torch.long)

    loss_chunked = chunked_cross_entropy_loss(logits, labels, chunk_size=2)
    shift_l = logits[:, :-1, :].contiguous().view(-1, 64).float()
    shift_y = labels[:, 1:].contiguous().view(-1)
    loss_ref = torch.nn.functional.cross_entropy(shift_l[shift_y != -100], shift_y[shift_y != -100])
    assert torch.allclose(loss_chunked.float(), loss_ref, atol=1e-4, rtol=1e-4)
    loss_chunked.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


def test_merge_lora_into_shards_bf16_and_fp8(tmp_path: Path) -> None:
    safetensors_torch = pytest.importorskip("safetensors.torch")
    save_file = safetensors_torch.save_file
    load_file = safetensors_torch.load_file

    src_dir = tmp_path / "src_model"
    lora_dir = tmp_path / "lora"
    dst_dir = tmp_path / "dst_model"
    src_dir.mkdir()
    lora_dir.mkdir()

    torch.manual_seed(7)
    w_dense = torch.randn(4, 4, dtype=torch.bfloat16)
    w_gate = torch.randn(4, 4, dtype=torch.float32)
    w_fp8_raw = torch.ones(4, 4, dtype=torch.float8_e4m3fn)
    w_fp8_scale = torch.full((1, 1), 0.5, dtype=torch.float32)
    ple_tensor = torch.zeros(2, 2, dtype=torch.bfloat16)

    save_file(
        {
            "model.layers.0.self_attn.q_proj.weight": w_dense,
            "model.layers.0.mlp.gate.weight": w_gate,
            "lm_head.weight": w_fp8_raw,
            "lm_head.weight_scale_inv": w_fp8_scale,
        },
        str(src_dir / "model-00001-of-00002.safetensors"),
    )
    save_file(
        {"model.layers.1.ple.ngram_embedding.shard_0": ple_tensor},
        str(src_dir / "model-00002-of-00002.safetensors"),
    )
    (src_dir / "model.safetensors.index.json").write_text(
        json.dumps({
            "weight_map": {
                "model.layers.0.self_attn.q_proj.weight": "model-00001-of-00002.safetensors",
                "model.layers.0.mlp.gate.weight": "model-00001-of-00002.safetensors",
                "lm_head.weight": "model-00001-of-00002.safetensors",
                "lm_head.weight_scale_inv": "model-00001-of-00002.safetensors",
                "model.layers.1.ple.ngram_embedding.shard_0": "model-00002-of-00002.safetensors",
            }
        }),
        encoding="utf-8",
    )
    (src_dir / "tokenizer_config.json").write_text(
        json.dumps({"chat_template": "{#- Qwen4 Jinja chat template -#}{{ messages }}"}),
        encoding="utf-8",
    )

    a = torch.full((2, 4), 0.25, dtype=torch.float32)
    b = torch.full((4, 2), 0.5, dtype=torch.float32)
    # delta = (B @ A) * (alpha / r) = (0.25 * 0.5 * 2) * (16/2) = 0.25 * 8 = 2.0
    (lora_dir / "adapter_config.json").write_text(
        json.dumps({"r": 2, "lora_alpha": 16, "use_rslora": False}),
        encoding="utf-8",
    )
    save_file(
        {
            "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": a.clone(),
            "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": b.clone(),
            "base_model.model.model.layers.0.mlp.gate.lora_A.weight": a.clone(),
            "base_model.model.model.layers.0.mlp.gate.lora_B.weight": b.clone(),
            "base_model.model.lm_head.lora_A.weight": a.clone(),
            "base_model.model.lm_head.lora_B.weight": b.clone(),
        },
        str(lora_dir / "adapter_model.safetensors"),
    )

    res = merge_lora_into_shards(src_dir, lora_dir, dst_dir, symlink_ple=True)
    assert res["merged_tensors"] == 3
    assert res["merged_gate_tensors"] == 1
    assert res["merged_lm_head"] == 1
    assert res["dequantized_fp8_tensors"] == 1
    assert res["dropped_scale_inv"] == 1

    assert (dst_dir / "model-00002-of-00002.safetensors").is_symlink()
    merged = load_file(str(dst_dir / "model-00001-of-00002.safetensors"))
    assert "lm_head.weight_scale_inv" not in merged
    assert torch.allclose(merged["model.layers.0.self_attn.q_proj.weight"].float(), w_dense.float() + 2.0, atol=5e-2)
    assert torch.allclose(merged["model.layers.0.mlp.gate.weight"], w_gate + 2.0, atol=1e-5)
    assert torch.allclose(merged["lm_head.weight"].float(), torch.full((4, 4), 2.5), atol=5e-2)


def test_find_cpu_layer_indices_handles_int_cuda_ordinals() -> None:
    assert _is_off_gpu_device(None) is False
    assert _is_off_gpu_device(0) is False
    assert _is_off_gpu_device("0") is False
    assert _is_off_gpu_device("cuda:0") is False
    assert _is_off_gpu_device(torch.device("cuda", 0)) is False
    assert _is_off_gpu_device("cpu") is True
    assert _is_off_gpu_device(torch.device("cpu")) is True

    class _DummyHook:
        def __init__(self, dev):
            self.execution_device = dev

    class _DummyModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = torch.nn.ModuleList([torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)])
            self.layers[0]._hf_hook = _DummyHook(0)
            self.layers[1]._hf_hook = _DummyHook(torch.device("cpu"))

    dm = _DummyModel()
    # Check hook classification directly (CPU test hosts have no CUDA parameters).
    assert _is_off_gpu_device(dm.layers[0]._hf_hook.execution_device) is False
    assert _is_off_gpu_device(dm.layers[1]._hf_hook.execution_device) is True
    # _find_cpu_layer_indices returns both CPU layers when run on a CPU-only machine.
    assert _find_cpu_layer_indices(dm) == [0, 1]

    tok_cfg = json.loads((dst_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
    assert "qwen" not in tok_cfg["chat_template"].lower()


def test_merge_lora_and_fullrank_router_weights(tmp_path: Path) -> None:
    safetensors_torch = pytest.importorskip("safetensors.torch")
    save_file = safetensors_torch.save_file
    load_file = safetensors_torch.load_file

    src_dir = tmp_path / "src_model_r"
    lora_dir = tmp_path / "lora_r"
    dst_dir = tmp_path / "dst_model_r"
    src_dir.mkdir()
    lora_dir.mkdir()

    torch.manual_seed(11)
    w_dense = torch.randn(4, 4, dtype=torch.bfloat16)
    w_gate_old = torch.randn(4, 4, dtype=torch.bfloat16)
    w_gate_new = w_gate_old + 0.75
    w_fp8_raw = torch.ones(4, 4, dtype=torch.float8_e4m3fn)
    w_fp8_scale = torch.full((1, 1), 0.5, dtype=torch.float32)

    save_file(
        {
            "model.language_model.layers.0.self_attn.q_proj.weight": w_dense,
            "model.language_model.layers.0.mlp.gate.weight": w_gate_old,
            "lm_head.weight": w_fp8_raw,
            "lm_head.weight_scale_inv": w_fp8_scale,
        },
        str(src_dir / "model-00001-of-00001.safetensors"),
    )
    (src_dir / "model.safetensors.index.json").write_text(
        json.dumps({
            "weight_map": {
                "model.language_model.layers.0.self_attn.q_proj.weight": "model-00001-of-00001.safetensors",
                "model.language_model.layers.0.mlp.gate.weight": "model-00001-of-00001.safetensors",
                "lm_head.weight": "model-00001-of-00001.safetensors",
                "lm_head.weight_scale_inv": "model-00001-of-00001.safetensors",
            }
        }),
        encoding="utf-8",
    )

    a = torch.full((2, 4), 0.25, dtype=torch.float32)
    b = torch.full((4, 2), 0.5, dtype=torch.float32)
    (lora_dir / "adapter_config.json").write_text(
        json.dumps({"r": 2, "lora_alpha": 16, "use_rslora": False}),
        encoding="utf-8",
    )
    save_file(
        {
            "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": a.clone(),
            "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": b.clone(),
            "base_model.model.lm_head.lora_A.weight": a.clone(),
            "base_model.model.lm_head.lora_B.weight": b.clone(),
        },
        str(lora_dir / "adapter_model.safetensors"),
    )
    save_file(
        {
            "model.layers.0.mlp.gate.weight": w_gate_new.float(),
        },
        str(lora_dir / "router_weights.safetensors"),
    )

    res = merge_lora_into_shards(src_dir, lora_dir, dst_dir, symlink_ple=True)
    assert res["merged_tensors"] == 3
    assert res["merged_gate_tensors"] == 1
    assert res["merged_lm_head"] == 1

    merged = load_file(str(dst_dir / "model-00001-of-00001.safetensors"))
    assert "lm_head.weight_scale_inv" not in merged
    assert torch.allclose(
        merged["model.language_model.layers.0.mlp.gate.weight"].float(),
        w_gate_new.float(),
        atol=2e-2,
    )
    assert torch.allclose(
        merged["model.language_model.layers.0.self_attn.q_proj.weight"].float(),
        w_dense.float() + 2.0,
        atol=5e-2,
    )
    assert torch.allclose(merged["lm_head.weight"].float(), torch.full((4, 4), 2.5), atol=5e-2)


def test_find_cpu_layer_indices_handles_int_cuda_ordinals() -> None:
    assert _is_off_gpu_device(None) is False
    assert _is_off_gpu_device(0) is False
    assert _is_off_gpu_device("0") is False
    assert _is_off_gpu_device("cuda:0") is False
    assert _is_off_gpu_device(torch.device("cuda", 0)) is False
    assert _is_off_gpu_device("cpu") is True
    assert _is_off_gpu_device(torch.device("cpu")) is True

    class _DummyHook:
        def __init__(self, dev):
            self.execution_device = dev

    class _DummyModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = torch.nn.ModuleList([torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)])
            self.layers[0]._hf_hook = _DummyHook(0)
            self.layers[1]._hf_hook = _DummyHook(torch.device("cpu"))

    dm = _DummyModel()
    # Check hook classification directly (CPU test hosts have no CUDA parameters).
    assert _is_off_gpu_device(dm.layers[0]._hf_hook.execution_device) is False
    assert _is_off_gpu_device(dm.layers[1]._hf_hook.execution_device) is True
    # _find_cpu_layer_indices returns both CPU layers when run on a CPU-only machine.
    assert _find_cpu_layer_indices(dm) == [0, 1]
