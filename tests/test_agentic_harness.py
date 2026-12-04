"""End-to-end tests for Stage 2 Kuon Agentic Harness, Planner-Executor Router, and Best-of-N Execution Verifier."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from kuon_agent.agentic_harness import (
    BestOfNVerifier,
    apply_exact_patch,
    compact_terminal_output,
    parse_tool_call,
)
from kuon_agent.llm import OpenAICompatEngine, PlannerExecutorRouter


class _StubEngine:
    def __init__(self, tag: str, script: list[str] | None = None):
        self.tag = tag
        self.calls: list[dict] = []
        self._script = list(script or [])

    def chat(self, messages, max_tokens=256, *, temperature=None, enable_thinking=None, reasoning_effort=None):
        self.calls.append({
            "temperature": temperature,
            "enable_thinking": enable_thinking,
            "reasoning_effort": reasoning_effort,
            "last_user": messages[-1]["content"],
        })
        if self._script:
            return self._script.pop(0)
        return json.dumps({"tool": "finish", "args": {"summary": f"done by {self.tag}"}})


def test_openai_compat_payload_and_router():
    eng27 = OpenAICompatEngine(
        base_url="http://127.0.0.1:8081",
        model="kuon-1.1-27b",
        api_key="secret-token",
        enable_thinking=True,
        reasoning_effort="xhigh",
    )
    assert eng27._headers()["Authorization"] == "Bearer secret-token"
    payload = json.loads(eng27._payload([{"role": "user", "content": "hi"}], max_tokens=128, temperature=0.1, stream=False))
    assert payload["reasoning_effort"] == "xhigh"

    planner = _StubEngine("27b-planner")
    executor = _StubEngine("9b-executor")
    router = PlannerExecutorRouter(planner=planner, executor=executor)

    router.chat([{"role": "user", "content": "diagnose bug"}], mode="plan")
    router.chat([{"role": "user", "content": "read log"}], mode="fast")

    assert len(planner.calls) == 1
    assert planner.calls[0]["enable_thinking"] is True
    assert planner.calls[0]["reasoning_effort"] == "xhigh"
    assert len(executor.calls) == 1
    assert executor.calls[0]["enable_thinking"] is False
    assert executor.calls[0]["reasoning_effort"] is None


def test_compact_terminal_output_preserves_tracebacks():
    noisy = [f"INFO step {i} ok" for i in range(1, 301)]
    noisy[140] = "Traceback (most recent call last):"
    noisy[141] = '  File "billing.py", line 12, in compute_margin'
    noisy[142] = "ZeroDivisionError: division by zero"
    compacted = compact_terminal_output("\n".join(noisy), max_lines=80, head=10, tail=10)
    assert "ZeroDivisionError: division by zero" in compacted
    assert "lines compacted" in compacted
    assert len(compacted.splitlines()) < 60


def test_apply_exact_patch_syntax_rollback_and_security(tmp_path: Path):
    f = tmp_path / "calc.py"
    f.write_text("def pct(a, b):\n    return a / b\n", encoding="utf-8")

    # Path traversal blocked
    bad_path = apply_exact_patch(tmp_path, "../outside.py", "a", "b")
    assert not bad_path.ok

    # Syntax error rolled back atomically
    broken = apply_exact_patch(tmp_path, "calc.py", "return a / b", "return a / (")
    assert not broken.ok and broken.rolled_back
    assert f.read_text(encoding="utf-8") == "def pct(a, b):\n    return a / b\n"

    # Valid unique edit succeeds
    good = apply_exact_patch(tmp_path, "calc.py", "return a / b", "return 0.0 if b == 0 else a / b")
    assert good.ok
    assert "0.0 if b == 0" in f.read_text(encoding="utf-8")


def test_parse_tool_call_strips_think_block():
    raw = '<think>Checking billing.py first.</think>\n```json\n{"tool": "read_file", "args": {"path": "billing.py"}}\n```'
    parsed = parse_tool_call(raw)
    assert parsed == {"tool": "read_file", "args": {"path": "billing.py"}}


def test_best_of_n_execution_verifier_selects_passing_minimal_patch(tmp_path: Path):
    """End-to-end TTS proof: 3 candidates (syntax-broken, wrong logic, correct fix) -> verifier picks #2 and patches workspace."""
    (tmp_path / "billing.py").write_text(
        "def margin_pct(price: float, cost: float) -> float:\n"
        "    return round((price - cost) / price * 100, 2)\n",
        encoding="utf-8",
    )
    (tmp_path / "test_billing.py").write_text(
        "from billing import margin_pct\n\n"
        "def test_normal():\n"
        "    assert margin_pct(45000, 18000) == 60.0\n\n"
        "def test_zero_price():\n"
        "    assert margin_pct(0, 18000) == 0.0\n",
        encoding="utf-8",
    )

    class _MultiCandidateEngine:
        """Serves distinct strategies depending on candidate temperature."""
        def __init__(self):
            self.turn_by_temp: dict[float, int] = {}

        def chat(self, messages, max_tokens=512, *, temperature=0.0, enable_thinking=False, reasoning_effort=None):
            t = round(float(temperature or 0.0), 2)
            step = self.turn_by_temp.get(t, 0)
            self.turn_by_temp[t] = step + 1
            if step == 0:
                if t == 0.0:
                    # Candidate 0: broken syntax edit -> rolled back by AST guard -> fails pytest
                    return json.dumps({
                        "tool": "edit_file",
                        "args": {"path": "billing.py", "target": "return round((price - cost) / price * 100, 2)", "replacement": "return ("},
                    })
                if t == 0.25:
                    # Candidate 1: valid syntax, wrong business logic -> fails test_zero_price
                    return json.dumps({
                        "tool": "edit_file",
                        "args": {"path": "billing.py", "target": "return round((price - cost) / price * 100, 2)", "replacement": "return -1.0 if price == 0 else round((price - cost) / price * 100, 2)"},
                    })
                # Candidate 2: clean correct fix -> passes both tests
                return json.dumps({
                    "tool": "edit_file",
                    "args": {"path": "billing.py", "target": "return round((price - cost) / price * 100, 2)", "replacement": "return 0.0 if price == 0 else round((price - cost) / price * 100, 2)"},
                })
            return json.dumps({"tool": "finish", "args": {"summary": f"attempt temp={t}"}})

    eng = _MultiCandidateEngine()
    router = PlannerExecutorRouter(planner=eng, executor=eng)
    verifier = BestOfNVerifier(router, num_candidates=3, max_steps=3, temperatures=(0.0, 0.25, 0.45))

    result = verifier.solve(
        tmp_path,
        task="Fix ZeroDivisionError in billing.py when price == 0.",
        verify_cmd=f"{sys.executable} -m pytest -q test_billing.py",
        apply_winner=True,
    )

    assert result.solved is True
    assert result.passed_count == 1
    assert result.winner_index == 2
    assert result.applied_files == ["billing.py"]
    assert "0.0 if price == 0" in (tmp_path / "billing.py").read_text(encoding="utf-8")


def test_prod_safety_guard_blocks_destructive_and_allows_safe():
    from kuon_agent.safety import check_command_safety

    blocked = [
        "git push origin main",
        "git push --force origin feat",
        "git commit -m 'oops'",
        "git clean -fdx",
        "rm -rf /",
        "mysql esb_main_prod -e 'DROP TABLE orders'",
        "mysql esb_main_prod -e 'UPDATE orders SET status=1 WHERE id=5'",
        "core-cli repair -e prod --all",
        "curl -X POST https://api.prod.esb.co.id/v1/orders -d '{}'",
        "DELETE FROM users;",
    ]
    for cmd in blocked:
        ok, reason = check_command_safety(cmd)
        assert not ok, f"Should block: {cmd}"
        assert "BLOCKED_BY_SAFETY_GUARD" in reason

    allowed = [
        "pytest -q tests/test_billing.py",
        "git status",
        "git diff HEAD",
        "python3 -m py_compile app.py",
        "core-cli inspect -e prod --readonly",
    ]
    for cmd in allowed:
        ok, _ = check_command_safety(cmd)
        assert ok, f"Should allow: {cmd}"


def test_workspace_rules_and_repo_map_and_grep_find(tmp_path: Path):
    from kuon_agent.safety import load_workspace_rules
    from kuon_agent.dev_tools import build_repo_map, find_files, grep_files

    (tmp_path / "AGENTS.md").write_text("PROD IS READ-ONLY. Never git push without asking.", encoding="utf-8")
    (tmp_path / "svc").mkdir()
    (tmp_path / "svc" / "calc.py").write_text(
        "class InvoiceCalc:\n    def total(self, x):\n        return x * 1.1\n\ndef helper_tax():\n    return 0.1\n",
        encoding="utf-8",
    )
    (tmp_path / "svc" / "handler.go").write_text(
        "package svc\ntype OrderReq struct{}\nfunc HandleOrder() {}\n",
        encoding="utf-8",
    )
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "skip.js").write_text("function shouldSkip() {}", encoding="utf-8")

    rules = load_workspace_rules(tmp_path, max_parent_levels=0)
    assert "PROD IS READ-ONLY" in rules

    rmap = build_repo_map(tmp_path)
    assert "svc/calc.py: class InvoiceCalc(total), def helper_tax" in rmap
    assert "svc/handler.go: OrderReq, HandleOrder" in rmap
    assert "shouldSkip" not in rmap

    found = find_files(tmp_path, "*.go")
    assert "svc/handler.go" in found
    assert "skip.js" not in found

    grepped = grep_files(tmp_path, "HandleOrder", glob="*.go")
    assert "handler.go" in grepped and "HandleOrder" in grepped


def test_exa_search_and_browser_e2e_prod_guard():
    import io
    import subprocess
    from kuon_agent.dev_tools import BrowserE2EClient, exa_search

    # Missing key handled gracefully
    assert "EXA_API_KEY" in exa_search("qwen 4 release", api_key="")

    # Mocked Exa response
    class _FakeResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    fake_body = json.dumps({
        "results": [
            {"title": "Inkling 2 Mini", "url": "https://example.com/inkling", "highlights": ["26.4B looped MoE"]},
        ]
    }).encode("utf-8")
    res = exa_search("inkling 2 mini", api_key="test-key", opener=lambda req, timeout=15: _FakeResp(fake_body))
    assert "[1] Inkling 2 Mini" in res and "26.4B looped MoE" in res

    # Browser E2E client: localhost allowed, prod click/fill blocked
    calls = []

    def _fake_run(cmd, **kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout='{"ok": true}', stderr="")

    br = BrowserE2EClient(browse_bin="/usr/bin/browse", default_tab="t1", runner=_fake_run)
    assert "ok" in br.open("http://localhost:4200/orders")
    assert "ok" in br.click("e12")
    assert "ok" in br.fill("e15", "kopi")

    br.open("https://core.esb.co.id/orders")
    assert "BLOCKED_BY_SAFETY_GUARD" in br.click("e99")
    assert "BLOCKED_BY_SAFETY_GUARD" in br.fill("e99", "mutating prod")
    assert "ok" in br.snapshot()  # Read-only snapshot still allowed


def test_proactive_agentic_loop_injects_rules_and_guards_prod(tmp_path: Path):
    from kuon_agent.agentic_harness import AgenticLoop

    (tmp_path / "AGENTS.md").write_text("RULE-ZERO: Never touch prod DB.", encoding="utf-8")
    (tmp_path / "app.py").write_text("def greet():\n    return 'hi'\n", encoding="utf-8")

    seen_prompts = []

    class _ProactiveFakeEngine:
        name = "kuon-1.1"
        turn = 0

        def chat(self, messages, max_tokens=1024, temperature=0.2):
            self.turn += 1
            if self.turn == 1:
                seen_prompts.append((messages[0]["content"], messages[1]["content"]))
                return json.dumps({"tool": "grep_files", "args": {"pattern": "greet", "glob": "*.py"}})
            if self.turn == 2:
                # Attempt dangerous prod command -> should be blocked with exit_code=126
                return json.dumps({"tool": "run_command", "args": {"cmd": "mysql esb_main_prod -e 'DROP TABLE x'"}})
            if self.turn == 3:
                assert "BLOCKED_BY_SAFETY_GUARD" in messages[-1]["content"]
                return json.dumps({"tool": "write_file", "args": {"path": "helper.py", "content": "def ok():\n    return 1\n"}})
            return json.dumps({"tool": "finish", "args": {"summary": "Checked safely and created helper.py"}})

    eng = _ProactiveFakeEngine()
    router = PlannerExecutorRouter(planner=eng, executor=eng)
    loop = AgenticLoop(router, max_steps=6, inject_context=True)
    steps, summary = loop.run(tmp_path, "Add helper.py safely.")

    assert steps == 4
    assert "helper.py" in summary
    assert (tmp_path / "helper.py").is_file()
    assert "RULE-ZERO: Never touch prod DB." in seen_prompts[0][0]
    assert "[Workspace Repo Map]" in seen_prompts[0][1]
    assert "app.py: def greet" in seen_prompts[0][1]


def test_safety_rm_fr_and_null_tool_args(tmp_path: Path):
    from kuon_agent.agentic_harness import AgenticLoop
    from kuon_agent.safety import check_command_safety

    assert check_command_safety("rm -fr /")[0] is False
    assert check_command_safety("rm -rf /*")[0] is False

    (tmp_path / "note.py").write_text("x = 1\n", encoding="utf-8")

    class _NullArgsEngine:
        name = "kuon-1.1"
        turn = 0

        def chat(self, messages, max_tokens=1024, temperature=0.2):
            self.turn += 1
            if self.turn == 1:
                return json.dumps({"tool": "read_file", "args": {"path": "note.py", "start_line": None, "end_line": None}})
            if self.turn == 2:
                return json.dumps({"tool": "repo_map", "args": None})
            return json.dumps({"tool": "finish", "args": {"summary": "Handled null args cleanly"}})

    eng = _NullArgsEngine()
    router = PlannerExecutorRouter(planner=eng, executor=eng)
    steps, summary = AgenticLoop(router, max_steps=5, inject_context=False).run(tmp_path, "Check note.py")
    assert steps == 3
    assert "null args" in summary


def test_parallel_tts_trace_logging_and_multilang_syntax_guard(tmp_path: Path):
    import sys
    import threading
    from kuon_agent.dev_tools import check_file_syntax, git_status

    # Multi-language syntax guard: invalid JSON rolled back
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text('{"ok": true}\n', encoding="utf-8")
    bad_json = apply_exact_patch(tmp_path, "config.json", '"ok": true', '"ok": tru')
    assert bad_json.ok is False and bad_json.rolled_back is True
    assert cfg_path.read_text(encoding="utf-8") == '{"ok": true}\n'
    assert check_file_syntax("ok.json", '{"a": 1}')[0] is True

    # Git readonly tool works gracefully on non-git dir
    assert isinstance(git_status(tmp_path), str)

    # Parallel Best-of-N TTS + RFT trace recording
    (tmp_path / "calc.py").write_text("def double(x):\n    return x\n", encoding="utf-8")
    (tmp_path / "test_calc.py").write_text("from calc import double\ndef test_d(): assert double(4) == 8\n", encoding="utf-8")

    class _ParallelEngine:
        name = "kuon-1.1"

        def __init__(self):
            self._lock = threading.Lock()
            self.threads: set[int] = set()

        def chat(self, messages, max_tokens=1024, temperature=0.2):
            with self._lock:
                self.threads.add(threading.get_ident())
            if len(messages) == 2:
                if temperature >= 0.2:
                    return json.dumps({
                        "tool": "edit_file",
                        "args": {"path": "calc.py", "target": "    return x", "replacement": "    return x * 2"},
                    })
                return json.dumps({"tool": "finish", "args": {"summary": "no-op"}})
            return json.dumps({"tool": "finish", "args": {"summary": "fixed double"}})

    eng = _ParallelEngine()
    router = PlannerExecutorRouter(planner=eng, executor=eng)
    trace_file = tmp_path / "traces" / "rft.jsonl"
    verifier = BestOfNVerifier(
        router,
        num_candidates=3,
        max_steps=4,
        temperatures=(0.0, 0.25, 0.45),
        max_workers=3,
        trace_log_path=trace_file,
    )
    res = verifier.solve(tmp_path, "Fix double()", verify_cmd=f"{sys.executable} -m pytest -q", apply_winner=True, parallel=True)
    assert res.solved is True
    assert res.passed_count == 2
    assert "return x * 2" in (tmp_path / "calc.py").read_text(encoding="utf-8")
    assert trace_file.is_file()
    saved = json.loads(trace_file.read_text(encoding="utf-8").splitlines()[0])
    assert saved["task"] == "Fix double()"
    assert saved["metadata"]["passed_count"] == 2
