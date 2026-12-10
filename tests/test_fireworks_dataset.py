"""Offline checks for the Fireworks free-tier Kuon pilot dataset builder."""

import importlib.util
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _load(name: str, relative: str):
    spec = importlib.util.spec_from_file_location(name, REPO / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


prep = _load("prepare_fireworks_kuon_dataset", "scripts/prepare_fireworks_kuon_dataset.py")
pilot = _load("fireworks_free_pilot", "scripts/fireworks_free_pilot.py")


def test_normalize_messages_strips_extra_keys_and_requires_assistant_end():
    raw = [
        {"role": "system", "content": "sys", "extra": 1},
        {"role": "user", "content": "halo"},
        {"role": "assistant", "content": "hai", "reasoning_content": "secret-ish"},
    ]
    cleaned = prep.normalize_messages(raw)
    assert cleaned == [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "halo"},
        {"role": "assistant", "content": "hai"},
    ]
    assert prep.normalize_messages([{"role": "user", "content": "x"}]) is None
    assert prep.normalize_messages([{"role": "user", "content": "  "}]) is None


def test_build_dataset_dedupes_and_splits(tmp_path):
    level2 = tmp_path / "level2.jsonl"
    nemo = tmp_path / "nemo.jsonl"
    level2.write_text(
        json.dumps({"messages": [
            {"role": "user", "content": "pertanyaan sama?"},
            {"role": "assistant", "content": "jawaban level2 yang cukup panjang"},
        ]}) + "\n"
        + json.dumps({"messages": [
            {"role": "user", "content": "pertanyaan lain?"},
            {"role": "assistant", "content": "jawaban lain yang cukup panjang"},
        ]}) + "\n",
        encoding="utf-8",
    )
    nemo.write_text(
        json.dumps({
            "language": "id", "user": "pertanyaan sama?",
            "assistant": "jawaban nemo yang cukup panjang untuk lolos filter",
        }) + "\n"
        + json.dumps({
            "language": "en", "user": "unique question?",
            "assistant": "a sufficiently long nemo answer for filtering",
        }) + "\n",
        encoding="utf-8",
    )
    train, eval_rows, stats = prep.build_dataset(
        level2, nemo, nemo_limit=10, eval_fraction=0.34, seed=7
    )
    assert stats["duplicates_dropped"] == 1
    assert len(train) + len(eval_rows) == stats["pool"] == 3
    for row in train + eval_rows:
        assert row["messages"][-1]["role"] == "assistant"
        assert all(set(m) == {"role", "content"} for m in row["messages"])


def test_pilot_validator_and_commands(tmp_path):
    path = tmp_path / "chat.jsonl"
    path.write_text(
        json.dumps({"messages": [
            {"role": "user", "content": "halo"},
            {"role": "assistant", "content": "hai"},
        ]}) + "\nbad-row\n",
        encoding="utf-8",
    )
    count, errors = pilot.validate_chat_jsonl(path)
    assert count == 2
    assert errors  # the "bad-row" line is not JSON, so it must be reported

    commands = pilot.build_commands(
        model="glm-5p3-flash", train_file=path, run_id="run-1",
        n_train=10, n_eval=2, python="python3",
    )
    assert [c[3] for c in commands] == ["prepare", "plan", "launch"]
    assert all("glm-5p3-flash" in c for c in commands)
