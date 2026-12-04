"""Tests for local `kuon` CLI (`kuon_agent/cli.py`)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from kuon_agent.cli import build_arg_parser, build_router_from_env, handle_slash_command, main, run_task
from kuon_agent.llm import PlannerExecutorRouter


def test_cli_show_rules_and_show_map(tmp_path: Path, capsys):
    (tmp_path / "AGENTS.md").write_text("PROD READ ONLY.", encoding="utf-8")
    (tmp_path / "app.py").write_text("def compute():\n    return 42\n", encoding="utf-8")

    assert main(["--repo", str(tmp_path), "--show-rules"]) == 0
    assert "PROD READ ONLY." in capsys.readouterr().out

    assert main(["--repo", str(tmp_path), "--show-map"]) == 0
    assert "app.py: def compute" in capsys.readouterr().out


def test_cli_slash_commands(tmp_path: Path):
    (tmp_path / ".clauderules").write_text("NO PUSH UNASKED", encoding="utf-8")
    (tmp_path / "mod.py").write_text("class Svc:\n    pass\n", encoding="utf-8")
    logs: list[str] = []

    assert handle_slash_command("/rules", repo=tmp_path, out=logs.append) is True
    assert "NO PUSH UNASKED" in logs[-1]

    assert handle_slash_command("/map", repo=tmp_path, out=logs.append) is True
    assert "mod.py: class Svc" in logs[-1]

    assert handle_slash_command("/status", repo=tmp_path, out=logs.append) is True
    assert "Kuon 1.1 CLI" in logs[-1]

    assert handle_slash_command("/help", repo=tmp_path, out=logs.append) is True
    assert "/search" in logs[-1]

    assert handle_slash_command("normal task", repo=tmp_path, out=logs.append) is False


def test_cli_router_from_env(monkeypatch):
    monkeypatch.setenv("KUON_API_BASE", "http://gpu.local:8000/v1")
    monkeypatch.setenv("KUON_API_KEY", "tok-abc")
    monkeypatch.setenv("KUON_MODEL", "kuon-1.1")
    monkeypatch.setenv("KUON_FAST_API_BASE", "http://cpu.local:8001/v1")
    monkeypatch.setenv("KUON_FAST_MODEL", "kuon-1.1-fast")

    router = build_router_from_env(enable_thinking=True, reasoning_effort="high")
    assert router.planner.base_url == "http://gpu.local:8000/v1"
    assert router.planner.api_key == "tok-abc"
    assert router.planner.enable_thinking is True
    assert router.planner.reasoning_effort == "high"
    assert router.executor.base_url == "http://cpu.local:8001/v1"
    assert router.executor.model == "kuon-1.1-fast"
    assert router.executor.enable_thinking is False


def test_cli_run_task_single_and_tts(tmp_path: Path):
    (tmp_path / "calc.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    (tmp_path / "test_calc.py").write_text("from calc import add\ndef test_add():\n    assert add(2, 3) == 5\n", encoding="utf-8")

    class _FixEngine:
        name = "kuon-1.1"
        calls = 0

        def chat(self, messages, max_tokens=1024, temperature=0.2):
            self.calls += 1
            if "return a + b" not in str(messages):
                return json.dumps({
                    "tool": "edit_file",
                    "args": {"path": "calc.py", "target": "return a - b", "replacement": "return a + b"},
                })
            return json.dumps({"tool": "finish", "args": {"summary": "Fixed add()."}})

    eng = _FixEngine()
    router = PlannerExecutorRouter(planner=eng, executor=eng)
    res = run_task(
        "Fix add() in calc.py",
        repo=tmp_path,
        router=router,
        max_steps=4,
        tts_candidates=2,
        verify_cmd=f"{sys.executable} -m pytest -q test_calc.py",
    )
    assert res["mode"] == "tts"
    assert res["solved"] is True
    assert res["applied_files"] == ["calc.py"]
    assert "return a + b" in (tmp_path / "calc.py").read_text(encoding="utf-8")


def test_openai_compat_url_normalization_and_timeout(monkeypatch):
    monkeypatch.setenv("KUON_API_BASE", "http://gpu.local:8000/v1")
    router = build_router_from_env(timeout=95)
    assert router.planner._completions_url() == "http://gpu.local:8000/v1/chat/completions"
    assert router.planner.timeout == 95

    monkeypatch.setenv("KUON_API_BASE", "http://gpu.local:8000")
    router2 = build_router_from_env()
    assert router2.planner._completions_url() == "http://gpu.local:8000/v1/chat/completions"
