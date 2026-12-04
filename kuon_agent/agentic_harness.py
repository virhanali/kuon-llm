"""Stage 2: Kuon Agentic Harness — Exact Patching, Context Compaction, Planner-Executor Loop, and Best-of-N Execution Verifier (TTS).

Research-backed harness designed to push Kuon 1.1 (27B planner + 9B fast executor) ahead of
Haiku 5.5 and competitive with DeepSeek-V4.1-Flash on heavy multi-turn software engineering tasks:

1. Exact Search/Replace Patching + Immediate Python AST/Syntax Guard (atomic rollback on syntax error).
2. Automatic Terminal Context Compaction (preserves error/traceback signals while trimming noisy logs).
3. Multi-Turn Agentic Loop with structured JSON tool calls (read_file, search_code, edit_file, run_command, finish).
4. Best-of-N Test-Time Scaling (`BestOfNVerifier`): runs N isolated workspace sandboxes, enforces a hard
   Execution Verifier (`verify_cmd`, e.g. pytest), and selects the cleanest minimal passing patch.
"""

from __future__ import annotations

import difflib
import json
import re
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

from kuon_agent.llm import PlannerExecutorRouter
from kuon_agent.safety import check_command_safety, load_workspace_rules
from kuon_agent.dev_tools import (
    BrowserE2EClient,
    SKIP_DIRS,
    _iter_workspace_files,
    build_repo_map,
    check_file_syntax,
    exa_search,
    find_files,
    git_diff,
    git_log,
    git_status,
    grep_files,
    save_verified_trace,
)

ERROR_LINE_RE = re.compile(
    r"(Traceback|Error:|Exception:|FAILED|AssertionError|SyntaxError|NameError|TypeError|ZeroDivisionError|File \".*\", line \d+)",
    re.IGNORECASE,
)


def compact_terminal_output(text: str, *, max_lines: int = 120, head: int = 25, tail: int = 45) -> str:
    """Compact noisy bash/test output while preserving head, tail, and error/traceback lines."""
    lines = text.splitlines()
    if len(lines) <= max_lines:
        return text
    keep_idx: set[int] = set(range(min(head, len(lines))))
    keep_idx.update(range(max(0, len(lines) - tail), len(lines)))
    for i, line in enumerate(lines):
        if ERROR_LINE_RE.search(line):
            for j in range(max(0, i - 1), min(len(lines), i + 3)):
                keep_idx.add(j)

    sorted_idx = sorted(keep_idx)
    out: list[str] = []
    prev = -1
    for idx in sorted_idx:
        if prev >= 0 and idx > prev + 1:
            omitted = idx - prev - 1
            out.append(f"... [{omitted} lines compacted] ...")
        out.append(lines[idx])
        prev = idx
    return "\n".join(out)


def _safe_resolve(root: Path, rel_path: str) -> Path:
    root_res = root.resolve()
    target = (root_res / rel_path).resolve()
    if target != root_res and root_res not in target.parents:
        raise ValueError(f"Path escapes workspace root: {rel_path}")
    return target


@dataclass
class PatchResult:
    ok: bool
    path: str
    message: str
    diff: str = ""
    rolled_back: bool = False


def apply_exact_patch(
    root: Path,
    rel_path: str,
    target: str,
    replacement: str,
    *,
    check_syntax: bool = True,
) -> PatchResult:
    """Apply an exact unique search/replace edit with immediate AST syntax verification & atomic rollback."""
    try:
        fpath = _safe_resolve(root, rel_path)
    except ValueError as e:
        return PatchResult(ok=False, path=rel_path, message=str(e))

    if not fpath.is_file():
        return PatchResult(ok=False, path=rel_path, message=f"File not found: {rel_path}")

    original = fpath.read_text(encoding="utf-8")
    count = original.count(target)
    if count == 0:
        return PatchResult(ok=False, path=rel_path, message="Target snippet not found (exact match required).")
    if count > 1:
        return PatchResult(
            ok=False,
            path=rel_path,
            message=f"Target snippet matched {count} times; provide more surrounding context for a unique match.",
        )

    updated = original.replace(target, replacement, 1)
    if check_syntax:
        ok_syn, syn_err = check_file_syntax(rel_path, updated)
        if not ok_syn:
            return PatchResult(
                ok=False,
                path=rel_path,
                message=f"{syn_err} (rolled back)",
                rolled_back=True,
            )

    fpath.write_text(updated, encoding="utf-8")
    diff = "".join(
        difflib.unified_diff(
            original.splitlines(keepends=True),
            updated.splitlines(keepends=True),
            fromfile=f"a/{rel_path}",
            tofile=f"b/{rel_path}",
            n=2,
        )
    )
    return PatchResult(ok=True, path=rel_path, message="Patch applied cleanly.", diff=diff)


def search_workspace(root: Path, query: str, *, max_hits: int = 30) -> str:
    root = root.resolve()
    hits: list[str] = []
    q_low = query.lower()
    if not q_low:
        return "search_code error: empty query"
    for p in _iter_workspace_files(root):
        try:
            if p.stat().st_size > 512_000:
                continue
            content = p.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        rel = p.relative_to(root)
        for lineno, line in enumerate(content.splitlines(), 1):
            if q_low in line.lower():
                hits.append(f"{rel}:{lineno}: {line.strip()[:160]}")
                if len(hits) >= max_hits:
                    return "\n".join(hits)
    return "\n".join(hits) if hits else "(no matches)"


def write_workspace_file(root: Path, rel_path: str, content: str, *, check_syntax: bool = True) -> PatchResult:
    """Create or overwrite a file strictly inside workspace root with Python AST syntax verification."""
    try:
        fpath = _safe_resolve(root, rel_path)
    except ValueError as e:
        return PatchResult(ok=False, path=rel_path, message=str(e))
    if check_syntax:
        ok_syn, syn_err = check_file_syntax(rel_path, content)
        if not ok_syn:
            return PatchResult(
                ok=False,
                path=rel_path,
                message=f"{syn_err} (not written)",
                rolled_back=True,
            )
    fpath.parent.mkdir(parents=True, exist_ok=True)
    fpath.write_text(content, encoding="utf-8")
    return PatchResult(ok=True, path=rel_path, message=f"Wrote {len(content)} bytes to {rel_path}.")


def run_sandbox_command(
    root: Path,
    cmd: str,
    *,
    timeout: float = 30.0,
    allow_destructive: bool = False,
) -> tuple[int, str]:
    allowed, reason = check_command_safety(cmd, allow_destructive=allow_destructive)
    if not allowed:
        return 126, reason
    try:
        proc = subprocess.run(
            cmd,
            shell=True,
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        combined = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
        return proc.returncode, compact_terminal_output(combined.strip())
    except subprocess.TimeoutExpired:
        return 124, f"Command timed out after {timeout:.0f}s."


def parse_tool_call(raw: str) -> dict | None:
    """Parse a JSON tool invocation from model output: {\"tool\": ..., \"args\": {...}}."""
    cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.S).strip()
    # Try fenced JSON blocks first
    for block in re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.S):
        try:
            obj = json.loads(block)
            if isinstance(obj, dict) and "tool" in obj:
                return obj
        except json.JSONDecodeError:
            continue
    # Fallback: scan balanced JSON objects via raw_decode (handles trailing prose containing braces)
    dec = json.JSONDecoder()
    for pos, ch in enumerate(cleaned):
        if ch != "{":
            continue
        try:
            obj, _ = dec.raw_decode(cleaned[pos:])
            if isinstance(obj, dict) and "tool" in obj:
                return obj
        except json.JSONDecodeError:
            continue
    return None


HARNESS_SYSTEM_PROMPT = (
    "You are Kuon 1.1 operating inside a proactive software engineering, research, and E2E testing harness. "
    "Respond ONLY with one JSON object: {\"tool\": \"<name>\", \"args\": {...}}.\n"
    "Available tools:\n"
    "- repo_map(max_files=60)\n"
    "- find_files(pattern=\"*\")\n"
    "- grep_files(pattern, glob=\"*\", regex=false, context=0)\n"
    "- search_code(query)\n"
    "- read_file(path, start_line=1, end_line=200)\n"
    "- edit_file(path, target, replacement)\n"
    "- write_file(path, content)\n"
    "- git_status() / git_diff(path=\"\") / git_log(limit=10)\n"
    "- run_command(cmd)\n"
    "- exa_search(query, num_results=5)\n"
    "- browser_open(url) / browser_snapshot() / browser_click(ref) / browser_fill(ref, text) / browser_eval(js)\n"
    "- finish(summary)\n"
    "Proactive Rules:\n"
    "1. Strictly obey loaded local workspace rules (AGENTS.md/.clauderules) and NEVER mutate production data/DBs or run git commit/push without explicit approval.\n"
    "2. Inspect codebase via repo_map/grep_files/read_file first; verify root cause with a failing test before editing.\n"
    "3. Make minimal exact search/replace edits, re-run tests (and browser E2E checks for UI changes), and self-correct cleanly on errors.\n"
    "4. For up-to-date facts, trivia, or external library docs, call exa_search first, then synthesize a clear answer.\n"
    "5. Before calling finish, audit all comments/docstrings and boundary edge cases (negative, zero, empty, duplicate, overflow/rounding, missing keys) in every edited file so hidden edge-case tests also pass."
)


@dataclass
class CandidateTrace:
    candidate_id: int
    passed_verifier: bool
    verify_rc: int
    verify_output: str
    steps: int
    changed_files: list[str] = field(default_factory=list)
    diff_lines: int = 0
    unified_diff: str = ""
    summary: str = ""
    elapsed_seconds: float = 0.0
    sandbox_dir: Path | None = None
    messages: list[dict[str, str]] = field(default_factory=list)


@dataclass
class TTSResult:
    solved: bool
    winner_index: int | None
    passed_count: int
    total_candidates: int
    applied_files: list[str]
    unified_diff: str
    verify_output: str
    candidates: list[CandidateTrace]


def _safe_int(val: object, default: int) -> int:
    try:
        return int(val) if val is not None else default
    except (TypeError, ValueError):
        return default


def _compute_workspace_diff(orig_root: Path, mod_root: Path) -> tuple[list[str], int, str]:
    changed: list[str] = []
    diffs: list[str] = []
    diff_lines = 0
    for mod_file in _iter_workspace_files(mod_root):
        rel = mod_file.relative_to(mod_root)
        orig_file = orig_root / rel
        orig_txt = orig_file.read_text(encoding="utf-8", errors="ignore") if orig_file.is_file() else ""
        mod_txt = mod_file.read_text(encoding="utf-8", errors="ignore")
        if orig_txt != mod_txt:
            changed.append(str(rel))
            d = list(
                difflib.unified_diff(
                    orig_txt.splitlines(keepends=True),
                    mod_txt.splitlines(keepends=True),
                    fromfile=f"a/{rel}",
                    tofile=f"b/{rel}",
                    n=2,
                )
            )
            diff_lines += sum(1 for ln in d if (ln.startswith("+") or ln.startswith("-")) and not ln.startswith(("+++", "---")))
            diffs.append("".join(d))
    return changed, diff_lines, "\n".join(diffs)


class AgenticLoop:
    """Multi-turn proactive Kuon 1.1 agent loop inside one workspace directory."""

    def __init__(
        self,
        router: PlannerExecutorRouter,
        *,
        max_steps: int = 12,
        browser: BrowserE2EClient | None = None,
        exa_api_key: str | None = None,
        inject_context: bool = True,
        allow_destructive: bool = False,
    ):
        self.router = router
        self.max_steps = max_steps
        self.browser = browser or BrowserE2EClient()
        self.exa_api_key = exa_api_key
        self.inject_context = inject_context
        self.allow_destructive = allow_destructive
        self.last_messages: list[dict[str, str]] = []

    def run(self, workspace: Path, task: str, *, temperature: float = 0.2) -> tuple[int, str]:
        sys_prompt = HARNESS_SYSTEM_PROMPT
        user_prompt = task
        if self.inject_context:
            rules = load_workspace_rules(workspace, max_chars=2400)
            if rules:
                sys_prompt += "\n\n## Local Workspace Rules (Must Follow)\n" + rules
            rmap = build_repo_map(workspace, max_files=40, max_chars=2000)
            if rmap and rmap != "(empty workspace)":
                user_prompt = f"{task}\n\n[Workspace Repo Map]\n{rmap}"

        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ]
        summary = ""
        for step in range(1, self.max_steps + 1):
            # Step 1 (planning) and steps right after an edit/failure use heavy Planner (27B);
            # simple read/search follow-ups can use fast Executor (9B).
            mode = "plan" if step == 1 or step % 2 == 0 else "fast"
            reply = self.router.chat(messages, mode=mode, max_tokens=1024, temperature=temperature)
            messages.append({"role": "assistant", "content": reply})

            call = parse_tool_call(reply)
            if not call:
                messages.append({"role": "user", "content": "Invalid format. Reply with a valid JSON tool call."})
                continue

            tool = str(call.get("tool", "")).strip()
            raw_args = call.get("args")
            args = raw_args if isinstance(raw_args, dict) else {}
            if tool == "finish":
                summary = str(args.get("summary") or "Completed.")
                self.last_messages = list(messages)
                return step, summary
            if tool == "repo_map":
                obs = build_repo_map(workspace, max_files=_safe_int(args.get("max_files"), 60))
            elif tool == "git_status":
                obs = git_status(workspace)
            elif tool == "git_diff":
                obs = git_diff(workspace, str(args.get("path") or ""))
            elif tool == "git_log":
                obs = git_log(workspace, limit=_safe_int(args.get("limit"), 10))
            elif tool == "find_files":
                obs = find_files(workspace, str(args.get("pattern") or "*"))
            elif tool == "grep_files":
                obs = grep_files(
                    workspace,
                    str(args.get("pattern") or ""),
                    glob=str(args.get("glob") or "*"),
                    is_regex=bool(args.get("regex", False)),
                    context=_safe_int(args.get("context"), 0),
                )
            elif tool == "read_file":
                try:
                    fp = _safe_resolve(workspace, str(args.get("path") or ""))
                    all_lines = fp.read_text(encoding="utf-8").splitlines()
                    if not all_lines:
                        obs = "(empty file)"
                    else:
                        s = max(1, _safe_int(args.get("start_line"), 1))
                        e = min(len(all_lines), _safe_int(args.get("end_line"), s + 199))
                        if s > len(all_lines):
                            obs = f"(EOF: file has {len(all_lines)} lines)"
                        else:
                            obs = "\n".join(f"{i}: {all_lines[i-1]}" for i in range(s, e + 1))
                except Exception as exc:
                    obs = f"read_file error: {exc}"
            elif tool == "search_code":
                obs = search_workspace(workspace, str(args.get("query", "")))
            elif tool == "edit_file":
                pr = apply_exact_patch(
                    workspace,
                    str(args.get("path", "")),
                    str(args.get("target", "")),
                    str(args.get("replacement", "")),
                    check_syntax=True,
                )
                obs = f"ok={pr.ok} | {pr.message}" + (f"\n{pr.diff}" if pr.diff else "")
            elif tool == "write_file":
                pr = write_workspace_file(
                    workspace,
                    str(args.get("path", "")),
                    str(args.get("content", "")),
                    check_syntax=True,
                )
                obs = f"ok={pr.ok} | {pr.message}"
            elif tool == "run_command":
                rc, out = run_sandbox_command(
                    workspace,
                    str(args.get("cmd", "")),
                    allow_destructive=self.allow_destructive,
                )
                obs = f"exit_code={rc}\n{out}"
            elif tool == "exa_search":
                obs = exa_search(
                    str(args.get("query") or ""),
                    num_results=_safe_int(args.get("num_results"), 5),
                    api_key=self.exa_api_key,
                )
            elif tool == "browser_open":
                obs = self.browser.open(str(args.get("url", "")))
            elif tool == "browser_snapshot":
                obs = self.browser.snapshot()
            elif tool == "browser_click":
                obs = self.browser.click(str(args.get("ref", "")))
            elif tool == "browser_fill":
                obs = self.browser.fill(str(args.get("ref", "")), str(args.get("text", "")))
            elif tool == "browser_eval":
                obs = self.browser.eval_js(str(args.get("js", "")))
            else:
                obs = f"Unknown tool: {tool}"

            messages.append({"role": "user", "content": f"Tool result ({tool}):\n{compact_terminal_output(obs)}"})

        self.last_messages = list(messages)
        return self.max_steps, summary or "Reached max steps."


def _create_sandbox(workspace: Path, idx: int) -> Path:
    sandbox = Path(tempfile.mkdtemp(prefix=f"kuon_tts_{idx}_"))
    shutil.copytree(
        workspace,
        sandbox,
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns(*SKIP_DIRS, "*.pyc"),
    )
    return sandbox


class BestOfNVerifier:
    """Test-Time Scaling (TTS) with parallel isolated sandboxes + hard Execution Verifier + minimal-diff selection."""

    def __init__(
        self,
        router: PlannerExecutorRouter,
        *,
        num_candidates: int = 4,
        max_steps: int = 12,
        temperatures: tuple[float, ...] = (0.0, 0.25, 0.45, 0.65),
        browser: BrowserE2EClient | None = None,
        exa_api_key: str | None = None,
        allow_destructive: bool = False,
        max_workers: int = 4,
        trace_log_path: Path | None = None,
    ):
        self.router = router
        self.num_candidates = max(1, num_candidates)
        self.max_steps = max_steps
        self.temperatures = temperatures
        self.browser = browser
        self.exa_api_key = exa_api_key
        self.allow_destructive = allow_destructive
        self.max_workers = max(1, min(int(max_workers), self.num_candidates))
        self.trace_log_path = trace_log_path

    def _run_candidate(self, idx: int, workspace: Path, task: str, verify_cmd: str) -> CandidateTrace:
        t0 = time.time()
        sandbox = _create_sandbox(workspace, idx)
        temp = self.temperatures[idx % len(self.temperatures)]
        loop = AgenticLoop(
            self.router,
            max_steps=self.max_steps,
            browser=self.browser,
            exa_api_key=self.exa_api_key,
            allow_destructive=self.allow_destructive,
        )
        steps, summary = loop.run(sandbox, task, temperature=temp)
        rc, v_out = run_sandbox_command(sandbox, verify_cmd, allow_destructive=self.allow_destructive)
        changed, diff_lines, udiff = _compute_workspace_diff(workspace, sandbox)
        return CandidateTrace(
            candidate_id=idx,
            passed_verifier=(rc == 0),
            verify_rc=rc,
            verify_output=v_out,
            steps=steps,
            changed_files=changed,
            diff_lines=diff_lines,
            unified_diff=udiff,
            summary=summary,
            elapsed_seconds=round(time.time() - t0, 2),
            sandbox_dir=sandbox,
            messages=loop.last_messages,
        )

    def solve(
        self,
        workspace: Path,
        task: str,
        *,
        verify_cmd: str,
        apply_winner: bool = True,
        stop_on_first_pass: bool = False,
        parallel: bool = True,
    ) -> TTSResult:
        workspace = workspace.resolve()
        traces: list[CandidateTrace] = []
        tmp_dirs: list[Path] = []
        try:
            use_parallel = parallel and self.max_workers > 1 and self.num_candidates > 1 and not stop_on_first_pass
            if use_parallel:
                with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
                    futs = {
                        pool.submit(self._run_candidate, idx, workspace, task, verify_cmd): idx
                        for idx in range(self.num_candidates)
                    }
                    for fut in as_completed(futs):
                        tr = fut.result()
                        if tr.sandbox_dir is not None:
                            tmp_dirs.append(tr.sandbox_dir)
                        traces.append(tr)
                traces.sort(key=lambda t: t.candidate_id)
            else:
                for idx in range(self.num_candidates):
                    tr = self._run_candidate(idx, workspace, task, verify_cmd)
                    if tr.sandbox_dir is not None:
                        tmp_dirs.append(tr.sandbox_dir)
                    traces.append(tr)
                    if stop_on_first_pass and tr.passed_verifier and tr.changed_files:
                        break

            passing = [tr for tr in traces if tr.passed_verifier and tr.changed_files]
            if not passing:
                passing = [tr for tr in traces if tr.passed_verifier]

            winner: CandidateTrace | None = None
            if passing:
                # Prefer smallest clean verified patch (fewest diff lines, then fewest steps)
                passing.sort(key=lambda tr: (tr.diff_lines if tr.diff_lines > 0 else 10**9, tr.steps, tr.candidate_id))
                winner = passing[0]
                if apply_winner and winner.sandbox_dir and winner.changed_files:
                    for rel in winner.changed_files:
                        src = winner.sandbox_dir / rel
                        dst = _safe_resolve(workspace, rel)
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(src, dst)
                if self.trace_log_path is not None and winner.messages:
                    save_verified_trace(
                        self.trace_log_path,
                        task=task,
                        messages=winner.messages,
                        metadata={
                            "verify_cmd": verify_cmd,
                            "steps": winner.steps,
                            "diff_lines": winner.diff_lines,
                            "changed_files": winner.changed_files,
                            "passed_count": len(passing),
                            "total_candidates": len(traces),
                        },
                    )

            return TTSResult(
                solved=winner is not None,
                winner_index=winner.candidate_id if winner else None,
                passed_count=sum(1 for tr in traces if tr.passed_verifier),
                total_candidates=len(traces),
                applied_files=winner.changed_files if winner else [],
                unified_diff=winner.unified_diff if winner else "",
                verify_output=winner.verify_output if winner else (traces[-1].verify_output if traces else ""),
                candidates=traces,
            )
        finally:
            for d in tmp_dirs:
                shutil.rmtree(d, ignore_errors=True)
