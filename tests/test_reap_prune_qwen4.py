"""Unit tests for REAP expert pruning and shard streaming on Qwen4-MoE."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from scripts.reap_prune_qwen4 import (
    ReapLayerStats,
    attach_reap_hooks,
    build_calibration_texts,
    build_keep_plan,
    estimate_gguf_bytes,
    load_reap_stats,
    prune_in_memory_model,
    prune_safetensors_dir,
    save_reap_stats,
    select_experts_to_keep,
    summarize_reap,
)


class _DummyRouter(nn.Module):
    def __init__(self, hidden: int, num_experts: int, top_k: int) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.weight = nn.Parameter(torch.randn(num_experts, hidden) * 0.05)

    def forward(self, x: torch.Tensor):
        logits = F.linear(x, self.weight)
        probs = F.softmax(logits, dim=-1, dtype=torch.float32)
        vals, idx = torch.topk(probs, self.top_k, dim=-1)
        vals = vals / vals.sum(dim=-1, keepdim=True)
        return logits, vals.to(logits.dtype), idx


class _Dummy3DExperts(nn.Module):
    def __init__(self, hidden: int, inter: int, num_experts: int) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.gate_up_proj = nn.Parameter(torch.randn(num_experts, 2 * inter, hidden) * 0.1)
        self.down_proj = nn.Parameter(torch.randn(num_experts, hidden, inter) * 0.1)
        self.act_fn = F.silu

    def forward(self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(hidden_states)
        for j in range(self.num_experts):
            tok_idx, k_pos = torch.where(top_k_index == j)
            if tok_idx.numel() == 0:
                continue
            g, u = F.linear(hidden_states[tok_idx], self.gate_up_proj[j]).chunk(2, dim=-1)
            y = F.linear(self.act_fn(g) * u, self.down_proj[j])
            out.index_add_(0, tok_idx, y * top_k_weights[tok_idx, k_pos, None])
        return out


class _DummyMoEBlock(nn.Module):
    def __init__(self, hidden: int, inter: int, num_experts: int, top_k: int, *, use_list: bool = False) -> None:
        super().__init__()
        self.gate = _DummyRouter(hidden, num_experts, top_k)
        self.use_list = use_list
        if use_list:
            self.experts = nn.ModuleList([
                nn.Sequential(nn.Linear(hidden, inter, bias=False), nn.SiLU(), nn.Linear(inter, hidden, bias=False))
                for _ in range(num_experts)
            ])
        else:
            self.experts = _Dummy3DExperts(hidden, inter, num_experts)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, s, h = x.shape
        x2 = x.reshape(-1, h)
        _, weights, indices = self.gate(x2)
        if not self.use_list:
            return self.experts(x2, indices, weights).reshape(b, s, h)
        out = torch.zeros_like(x2)
        for j, exp in enumerate(self.experts):
            tok_idx, k_pos = torch.where(indices == j)
            if tok_idx.numel() == 0:
                continue
            y = exp(x2[tok_idx])
            out.index_add_(0, tok_idx, y * weights[tok_idx, k_pos, None])
        return out.reshape(b, s, h)


class _TinyQwen4Model(nn.Module):
    def __init__(self, hidden: int = 16, inter: int = 8, num_experts: int = 8, top_k: int = 2, *, use_list: bool = False) -> None:
        super().__init__()
        self.config = type("Cfg", (), {"num_experts": num_experts, "text_config": type("TC", (), {"num_experts": num_experts})()})()
        self.model = nn.Module()
        self.model.language_model = nn.Module()
        self.model.language_model.layers = nn.ModuleList([
            nn.ModuleDict({"mlp": _DummyMoEBlock(hidden, inter, num_experts, top_k, use_list=use_list)})
            for _ in range(2)
        ])
        self.model.visual = nn.Linear(4, 4)
        self.mtp = nn.Linear(4, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.model.language_model.layers:
            x = x + layer["mlp"](x)
        return x


def test_select_experts_to_keep_deterministic_and_sorted() -> None:
    scores = torch.tensor([0.1, 5.0, 0.0, 2.0, 3.0, 0.0])
    tb = torch.tensor([0.5, 1.0, 0.2, 0.8, 0.9, 0.1])
    kept = select_experts_to_keep(scores, 3, tb)
    assert kept == [1, 3, 4]

    with pytest.raises(ValueError):
        select_experts_to_keep(scores, 0)
    with pytest.raises(ValueError):
        select_experts_to_keep(scores, 7)


def test_reap_hooks_and_pruning_3d_zero_loss_on_dead_experts() -> None:
    torch.manual_seed(42)
    model = _TinyQwen4Model(hidden=16, inter=8, num_experts=8, top_k=2, use_list=False)
    # Force experts 6 and 7 to never be selected while varying routing among 0..5
    x = torch.randn(4, 8, 16)
    x[..., 0] = 1.0
    with torch.no_grad():
        for layer in model.model.language_model.layers:
            layer["mlp"].gate.weight[:6, 1:] *= 2.0
            layer["mlp"].gate.weight[:6, 0] = 5.0
            layer["mlp"].gate.weight[6:, 1:] = 0.0
            layer["mlp"].gate.weight[6:, 0] = -10.0

    with torch.no_grad():
        y_before = model(x)

    stats_map, cleanup = attach_reap_hooks(model)
    with torch.no_grad():
        _ = model(x)
    cleanup()

    assert len(stats_map) == 2
    for st in stats_map.values():
        assert st.hit_count[6].item() == 0
        assert st.hit_count[7].item() == 0

    plan = build_keep_plan(stats_map, target_experts=6)
    for kept in plan.values():
        assert kept == [0, 1, 2, 3, 4, 5]

    report = summarize_reap(stats_map, plan)
    assert report["dead_experts_total"] == 4
    assert report["mean_mass_retention"] >= 0.99

    res = prune_in_memory_model(model, plan, drop_mtp=True, drop_vision=True)
    assert res == {"pruned_layers": 2, "target_experts": 6}
    assert model.config.text_config.num_experts == 6
    assert not hasattr(model, "mtp")
    assert not hasattr(model.model, "visual")

    with torch.no_grad():
        y_after = model(x)
    assert torch.allclose(y_before, y_after, atol=1e-5)


def test_reap_hooks_and_pruning_modulelist() -> None:
    torch.manual_seed(7)
    model = _TinyQwen4Model(hidden=12, inter=6, num_experts=6, top_k=2, use_list=True)
    x = torch.randn(1, 5, 12)
    stats_map, cleanup = attach_reap_hooks(model)
    with torch.no_grad():
        _ = model(x)
    cleanup()

    plan = build_keep_plan(stats_map, target_experts=3)
    res = prune_in_memory_model(model, plan, drop_mtp=False, drop_vision=False)
    assert res["target_experts"] == 3
    for layer in model.model.language_model.layers:
        assert len(layer["mlp"].experts) == 3
        assert layer["mlp"].gate.weight.shape == (3, 12)


def test_prune_safetensors_dir_fp8_per_expert_and_3d(tmp_path: Path) -> None:
    st_mod = pytest.importorskip("safetensors.torch")
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    src.mkdir()

    tensors = {
        "model.language_model.layers.0.mlp.gate.weight": torch.arange(4 * 8, dtype=torch.float32).reshape(4, 8),
        "model.language_model.layers.0.mlp.experts.0.gate_proj.weight": torch.ones(6, 8),
        "model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale_inv": torch.tensor([[1.0]]),
        "model.language_model.layers.0.mlp.experts.1.gate_proj.weight": torch.full((6, 8), 2.0),
        "model.language_model.layers.0.mlp.experts.1.gate_proj.weight_scale_inv": torch.tensor([[2.0]]),
        "model.language_model.layers.0.mlp.experts.2.gate_proj.weight": torch.full((6, 8), 3.0),
        "model.language_model.layers.0.mlp.experts.2.gate_proj.weight_scale_inv": torch.tensor([[3.0]]),
        "model.language_model.layers.0.mlp.experts.3.gate_proj.weight": torch.full((6, 8), 4.0),
        "model.language_model.layers.0.mlp.experts.3.gate_proj.weight_scale_inv": torch.tensor([[4.0]]),
        "model.language_model.layers.1.mlp.gate.weight": torch.arange(4 * 8, dtype=torch.float32).reshape(4, 8),
        "model.language_model.layers.1.mlp.experts.gate_up_proj": torch.arange(4 * 12 * 8, dtype=torch.float32).reshape(4, 12, 8),
        "model.language_model.layers.1.mlp.experts.down_proj": torch.arange(4 * 8 * 6, dtype=torch.float32).reshape(4, 8, 6),
        "mtp.layers.0.mlp.gate.weight": torch.zeros(4, 8),
        "model.visual.patch_embed.proj.weight": torch.zeros(4, 3),
    }
    st_mod.save_file(tensors, str(src / "model-00001-of-00001.safetensors"))
    (src / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": {k: "model-00001-of-00001.safetensors" for k in tensors}}),
        encoding="utf-8",
    )
    (src / "config.json").write_text(json.dumps({"text_config": {"num_experts": 4, "mtp_num_hidden_layers": 1}}), encoding="utf-8")

    plan = {
        "model.language_model.layers.0.mlp": [1, 3],
        "model.language_model.layers.1.mlp": [0, 2],
    }
    res = prune_safetensors_dir(src, dst, plan, drop_mtp=True, drop_vision=True)
    assert res["target_experts"] == 2

    out = st_mod.load_file(str(dst / "model-00001-of-00001.safetensors"))
    assert "mtp.layers.0.mlp.gate.weight" not in out
    assert "model.visual.patch_embed.proj.weight" not in out
    assert out["model.language_model.layers.0.mlp.gate.weight"].shape == (2, 8)
    # Old expert 1 -> 0, old expert 3 -> 1
    assert torch.equal(out["model.language_model.layers.0.mlp.experts.0.gate_proj.weight"], torch.full((6, 8), 2.0))
    assert torch.equal(out["model.language_model.layers.0.mlp.experts.1.gate_proj.weight"], torch.full((6, 8), 4.0))
    assert out["model.language_model.layers.1.mlp.experts.gate_up_proj"].shape == (2, 12, 8)
    assert out["model.language_model.layers.1.mlp.experts.down_proj"].shape == (2, 8, 6)

    cfg = json.loads((dst / "config.json").read_text(encoding="utf-8"))
    assert cfg["text_config"]["num_experts"] == 2
    assert cfg["text_config"]["mtp_num_hidden_layers"] == 0


def test_build_calibration_texts_and_estimate(tmp_path: Path) -> None:
    jsonl = tmp_path / "calib.jsonl"
    jsonl.write_text(
        json.dumps({"user": "Bagaimana margin kotor di POS?", "assistant": "Margin kotor = omzet - HPP."}) + "\n",
        encoding="utf-8",
    )
    texts = build_calibration_texts(jsonl, max_samples=10)
    assert len(texts) == 5  # 4 coding anchors + 1 jsonl row
    assert "Margin kotor" in texts[-1]

    est64 = estimate_gguf_bytes(64)
    assert est64["iq4_xs_gib"] < 6.0
    assert est64["ple_iq4_nl_ssd_gib"] == 10.73


def test_frequency_weighted_vs_conditional_mean_and_stats_persistence(tmp_path: Path) -> None:
    st = ReapLayerStats(layer_name="model.layers.0.mlp", num_experts=6)
    # Expert 0: workhorse (hit 200 times, mean norm=0.8 -> total sum=160.0)
    st.update(0, torch.ones(200), torch.full((200, 1), 0.8))
    # Expert 1: rare outlier (hit 1 time, mean norm=2.0 -> total sum=2.0)
    st.update(1, torch.ones(1), torch.full((1, 1), 2.0))
    # Experts 2, 3: medium workhorses (hit 50 times, mean norm=1.0 -> sum=50.0 each)
    st.update(2, torch.ones(50), torch.full((50, 1), 1.0))
    st.update(3, torch.ones(50), torch.full((50, 1), 1.0))

    # frequency_weighted keeps [0, 2, 3] and drops 1-hit outlier #1
    fw_kept = select_experts_to_keep(st.scores(mode="frequency_weighted"), 3, st.router_weight_sum)
    assert fw_kept == [0, 2, 3]

    # conditional_mean keeps 1-hit outlier #1 alongside [2, 3] and drops workhorse #0!
    cm_kept = select_experts_to_keep(st.scores(mode="conditional_mean"), 3, st.router_weight_sum)
    assert cm_kept == [1, 2, 3]

    stats_path = tmp_path / "reap_stats.json"
    save_reap_stats({"model.layers.0.mlp": st}, stats_path)
    loaded = load_reap_stats(stats_path)
    for k in (3, 5):
        assert build_keep_plan(loaded, k, scoring="frequency_weighted") == build_keep_plan(
            {"model.layers.0.mlp": st}, k, scoring="frequency_weighted"
        )
    rep = summarize_reap(loaded, {"model.layers.0.mlp": fw_kept}, scoring="frequency_weighted")
    assert "mass_retention" in rep["per_layer"]["model.layers.0.mlp"]
    assert rep["mean_mass_retention"] > 0.99


def test_build_calibration_texts_skips_long_system_when_dialogue_exists(tmp_path: Path) -> None:
    jsonl = tmp_path / "clean.jsonl"
    jsonl.write_text(
        json.dumps(
            {
                "messages": [
                    {"role": "system", "content": "LONG_SYSTEM_PROMPT"},
                    {"role": "user", "content": "Halo Kuon, hitung PPN 11% dari 100000."},
                    {"role": "assistant", "content": "PPN 11% dari Rp 100.000 adalah Rp 11.000."},
                ]
            }
        )
        + "\n",
        encoding="utf-8",
    )
    texts = build_calibration_texts(jsonl, max_samples=10)
    assert "LONG_SYSTEM_PROMPT" not in texts[-1]
    assert "PPN 11%" in texts[-1]
