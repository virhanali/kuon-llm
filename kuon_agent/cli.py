"""Lightweight daily coding & E2E CLI (`kuon`) wrapping Kuon 1.1 Stage 2.5 Agentic Harness.

Usage:
  kuon "Fix ZeroDivisionError in billing.py and run pytest"
  kuon --tts 4 --verify "pytest -q" "Fix all failing inventory FIFO tests"
  kuon --repo /path/to/repo --thinking --browser-tab work "Check login flow E2E"
  kuon  # interactive REPL mode

Environment variables:
  KUON_API_BASE       OpenAI-compatible base URL (default: http://localhost:8000/v1)
  KUON_API_KEY        Bearer token for remote vLLM/SGLang/RunPod endpoint
  KUON_MODEL          Model name (default: kuon-1.1)
  KUON_FAST_API_BASE  Optional fast Executor URL (e.g., 9B model)
  KUON_FAST_MODEL     Optional fast Executor model name
  EXA_API_KEY         Exa Search API key for live web/docs/trivia search
  KUON_BROWSER_TAB    Optional default `browse` tab id for E2E checks
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Callable

from kuon_agent.agentic_harness import AgenticLoop, BestOfNVerifier
from kuon_agent.dev_tools import BrowserE2EClient, build_repo_map, exa_search
from kuon_agent.llm import OpenAICompatEngine, PlannerExecutorRouter
from kuon_agent.safety import load_workspace_rules


def build_router_from_env(
    *,
    api_base: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
    fast_api_base: str | None = None,
    fast_model: str | None = None,
    enable_thinking: bool = False,
    reasoning_effort: str | None = None,
    timeout: int = 180,
) -> PlannerExecutorRouter:
    base_url = (api_base or os.environ.get("KUON_API_BASE") or "http://localhost:8000/v1").strip()
    key = (api_key if api_key is not None else os.environ.get("KUON_API_KEY") or "").strip()
    mdl = (model or os.environ.get("KUON_MODEL") or "kuon-1.1").strip()
    planner = OpenAICompatEngine(
        base_url=base_url,
        model=mdl,
        api_key=key or None,
        enable_thinking=enable_thinking,
        reasoning_effort=reasoning_effort,
        timeout=timeout,
    )
    f_base = (fast_api_base or os.environ.get("KUON_FAST_API_BASE") or "").strip()
    if f_base:
        f_mdl = (fast_model or os.environ.get("KUON_FAST_MODEL") or mdl).strip()
        executor = OpenAICompatEngine(
            base_url=f_base,
            model=f_mdl,
            api_key=key or None,
            enable_thinking=False,
            timeout=timeout,
        )
    else:
        executor = planner
    return PlannerExecutorRouter(planner=planner, executor=executor)


def run_task(
    task: str,
    *,
    repo: Path,
    router: PlannerExecutorRouter,
    max_steps: int = 12,
    tts_candidates: int = 1,
    tts_workers: int = 4,
    verify_cmd: str | None = None,
    temperature: float = 0.2,
    browser_tab: str | None = None,
    exa_api_key: str | None = None,
    allow_destructive: bool = False,
    record_traces: bool = True,
) -> dict:
    browser = BrowserE2EClient(default_tab=browser_tab)
    trace_path = (Path.home() / ".kuon" / "traces" / "rft_traces.jsonl") if record_traces else None
    if tts_candidates > 1 and verify_cmd:
        verifier = BestOfNVerifier(
            router,
            num_candidates=tts_candidates,
            max_steps=max_steps,
            browser=browser,
            exa_api_key=exa_api_key,
            allow_destructive=allow_destructive,
            max_workers=tts_workers,
            trace_log_path=trace_path,
        )
        res = verifier.solve(
            repo,
            task,
            verify_cmd=verify_cmd,
            apply_winner=True,
            stop_on_first_pass=False,
            parallel=(tts_workers > 1),
        )
        return {
            "mode": "tts",
            "solved": res.solved,
            "winner_index": res.winner_index,
            "passed_count": res.passed_count,
            "total_candidates": res.total_candidates,
            "applied_files": res.applied_files,
            "unified_diff": res.unified_diff,
            "summary": res.verify_output,
        }

    if tts_candidates > 1 and not verify_cmd:
        print("[Kuon 1.1] Warning: --tts > 1 requires --verify; running single-agent mode.", file=sys.stderr)

    loop = AgenticLoop(
        router,
        max_steps=max_steps,
        browser=browser,
        exa_api_key=exa_api_key,
        inject_context=True,
        allow_destructive=allow_destructive,
    )
    steps, summary = loop.run(repo, task, temperature=temperature)
    return {
        "mode": "single",
        "solved": summary != "Reached max steps.",
        "steps": steps,
        "summary": summary,
    }


def handle_slash_command(
    line: str,
    *,
    repo: Path,
    exa_api_key: str | None = None,
    out: Callable[[str], None] = print,
) -> bool:
    """Handle local REPL slash commands. Returns True if handled."""
    stripped = line.strip()
    if not stripped.startswith("/"):
        return False
    parts = stripped.split(maxsplit=1)
    cmd = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""
    if cmd == "/rules":
        rules = load_workspace_rules(repo)
        out(rules or "(no local AGENTS.md / .clauderules found)")
        return True
    if cmd == "/map":
        out(build_repo_map(repo))
        return True
    if cmd == "/search":
        if not arg:
            out("Usage: /search <query>")
        else:
            out(exa_search(arg, api_key=exa_api_key))
        return True
    if cmd == "/status":
        out(
            f"Kuon 1.1 CLI | repo={repo.resolve()} | "
            f"api={os.environ.get('KUON_API_BASE', 'http://localhost:8000/v1')} | "
            f"model={os.environ.get('KUON_MODEL', 'kuon-1.1')} | "
            f"exa={'set' if (exa_api_key or os.environ.get('EXA_API_KEY')) else 'unset'}"
        )
        return True
    if cmd == "/help":
        out("Commands: /status, /rules, /map, /search <query>, /exit")
        return True
    return False


def _print_task_result(res: dict) -> int:
    if res["mode"] == "tts":
        print(
            f"[Kuon 1.1 TTS] solved={res['solved']} "
            f"({res['passed_count']}/{res['total_candidates']} passed) files={res['applied_files']}"
        )
        if res["unified_diff"]:
            print(res["unified_diff"])
        return 0 if res["solved"] else 1
    print(f"[Kuon 1.1] ({res['steps']} steps)\n{res['summary']}")
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="kuon", description="Kuon 1.1 Proactive Agentic Coding & E2E CLI")
    ap.add_argument("task", nargs="*", help="Task prompt (omit to start interactive REPL)")
    ap.add_argument("--repo", default=".", help="Workspace repository path (default: current directory)")
    ap.add_argument("--api-base", default=None, help="OpenAI-compatible server base URL")
    ap.add_argument("--api-key", default=None, help="API bearer token")
    ap.add_argument("--model", default=None, help="Model name (default: kuon-1.1)")
    ap.add_argument("--fast-api-base", default=None, help="Optional fast Executor URL")
    ap.add_argument("--fast-model", default=None, help="Optional fast Executor model")
    ap.add_argument("--max-steps", type=int, default=12, help="Max agentic tool turns (default: 12)")
    ap.add_argument("--tts", type=int, default=1, help="Best-of-N candidates (requires --verify when >1)")
    ap.add_argument("--workers", type=int, default=4, help="Parallel workers for Best-of-N TTS (default: 4)")
    ap.add_argument("--verify", default=None, help="Hard execution verifier command (e.g. 'pytest -q')")
    ap.add_argument("--no-record-traces", action="store_true", help="Disable saving verified passing traces to ~/.kuon/traces/")
    ap.add_argument("--temperature", type=float, default=0.2, help="Sampling temperature (default: 0.2)")
    ap.add_argument("--thinking", action="store_true", help="Enable model thinking mode")
    ap.add_argument("--effort", default=None, choices=["none", "low", "medium", "high", "xhigh"], help="Reasoning effort")
    ap.add_argument("--browser-tab", default=os.environ.get("KUON_BROWSER_TAB"), help="Default `browse` CLI tab id")
    ap.add_argument("--allow-destructive", action="store_true", help="Disable Prod Safety Guard (use with extreme care)")
    ap.add_argument("--show-rules", action="store_true", help="Print loaded local workspace rules and exit")
    ap.add_argument("--show-map", action="store_true", help="Print AST repo map and exit")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    repo = Path(args.repo).resolve()

    if args.show_rules:
        print(load_workspace_rules(repo) or "(no local rules found)")
        return 0
    if args.show_map:
        print(build_repo_map(repo))
        return 0

    router = build_router_from_env(
        api_base=args.api_base,
        api_key=args.api_key,
        model=args.model,
        fast_api_base=args.fast_api_base,
        fast_model=args.fast_model,
        enable_thinking=args.thinking,
        reasoning_effort=args.effort,
    )

    if args.task:
        prompt = " ".join(args.task).strip()
        res = run_task(
            prompt,
            repo=repo,
            router=router,
            max_steps=args.max_steps,
            tts_candidates=args.tts,
            tts_workers=args.workers,
            verify_cmd=args.verify,
            temperature=args.temperature,
            browser_tab=args.browser_tab,
            allow_destructive=args.allow_destructive,
            record_traces=not args.no_record_traces,
        )
        return _print_task_result(res)

    # Interactive REPL
    print(f"Kuon 1.1 CLI ready | repo={repo} | type /help or /exit")
    while True:
        try:
            line = input("\nkuon> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line.lower() in ("/exit", "/quit", "exit", "quit"):
            break
        if handle_slash_command(line, repo=repo):
            continue
        res = run_task(
            line,
            repo=repo,
            router=router,
            max_steps=args.max_steps,
            tts_candidates=args.tts,
            tts_workers=args.workers,
            verify_cmd=args.verify,
            temperature=args.temperature,
            browser_tab=args.browser_tab,
            allow_destructive=args.allow_destructive,
            record_traces=not args.no_record_traces,
        )
        _print_task_result(res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
