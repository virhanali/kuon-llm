"""Lightweight agentic tools for Kuon 1.1: Repo-Map AST, ripgrep/regex grep, find_files, Exa Search, and Browser E2E."""

from __future__ import annotations

import ast
import fnmatch
import json
import os
import re
import shutil
import subprocess
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable

SKIP_DIRS = {
    ".git",
    "__pycache__",
    "node_modules",
    "vendor",
    "dist",
    "build",
    ".venv",
    "venv",
    ".pytest_cache",
    ".mypy_cache",
    ".next",
    ".angular",
}

_SYMBOL_PATTERNS: dict[str, re.Pattern[str]] = {
    ".go": re.compile(r"^\s*(?:func\s+(?:\([^)]+\)\s*)?(\w+)|type\s+(\w+)\s+(?:struct|interface))"),
    ".ts": re.compile(r"^\s*(?:export\s+)?(?:async\s+)?(?:function\s+(\w+)|class\s+(\w+)|interface\s+(\w+))"),
    ".js": re.compile(r"^\s*(?:export\s+)?(?:async\s+)?(?:function\s+(\w+)|class\s+(\w+))"),
    ".php": re.compile(r"^\s*(?:(?:public|protected|private|static|abstract|final)\s+)*(?:function\s+(\w+)|class\s+(\w+))"),
}


def _iter_workspace_files(root: Path):
    root = root.resolve()
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS and not d.startswith("."))
        dp = Path(dirpath)
        for fn in sorted(filenames):
            if fn.startswith(".") and fn not in (".env.example", ".clauderules"):
                continue
            yield dp / fn


def find_files(root: Path, pattern: str = "*", *, max_results: int = 80) -> str:
    """List workspace files matching a filename/path glob pattern."""
    root = root.resolve()
    hits: list[str] = []
    pat_low = pattern.lower().strip() or "*"
    for fp in _iter_workspace_files(root):
        rel = str(fp.relative_to(root))
        if fnmatch.fnmatch(rel.lower(), pat_low) or fnmatch.fnmatch(fp.name.lower(), pat_low):
            hits.append(rel)
            if len(hits) >= max_results:
                hits.append(f"... [truncated at {max_results} files]")
                break
    return "\n".join(hits) if hits else "(no files matched)"


def grep_files(
    root: Path,
    pattern: str,
    *,
    glob: str = "*",
    is_regex: bool = False,
    context: int = 0,
    max_hits: int = 40,
) -> str:
    """Fast ripgrep-style text/regex search across workspace with optional glob and context lines."""
    root = root.resolve()
    if not pattern:
        return "grep_files error: empty pattern"

    rg_bin = shutil.which("rg")
    if rg_bin and context >= 0:
        cmd = [rg_bin, "--line-number", "--no-heading", "--color=never", "-m", "10"]
        if not is_regex:
            cmd.append("--fixed-strings")
        cmd.append("--ignore-case")
        if context > 0:
            cmd.extend(["-C", str(min(context, 3))])
        if glob and glob != "*":
            cmd.extend(["--glob", glob])
        for sd in SKIP_DIRS:
            cmd.extend(["--glob", f"!{sd}/**"])
        cmd.extend([pattern, "."])
        try:
            proc = subprocess.run(cmd, cwd=str(root), capture_output=True, text=True, timeout=10)
            if proc.returncode == 2 and proc.stderr:
                return f"grep_files regex error: {proc.stderr.strip()}"
            lines = [ln for ln in (proc.stdout or "").splitlines() if ln.strip()]
            if not lines:
                return "(no matches)"
            if len(lines) > max_hits:
                lines = lines[:max_hits] + [f"... [truncated at {max_hits} lines]"]
            return "\n".join(lines)
        except Exception:
            pass

    # Pure-Python fallback
    try:
        rx = re.compile(pattern if is_regex else re.escape(pattern), re.IGNORECASE)
    except re.error as exc:
        return f"grep_files regex error: {exc}"

    hits: list[str] = []
    for fp in _iter_workspace_files(root):
        rel = str(fp.relative_to(root))
        if glob and glob != "*" and not (fnmatch.fnmatch(rel, glob) or fnmatch.fnmatch(fp.name, glob)):
            continue
        try:
            if fp.stat().st_size > 512_000:
                continue
            lines = fp.read_text(encoding="utf-8", errors="ignore").splitlines()
        except Exception:
            continue
        for idx, line in enumerate(lines):
            if rx.search(line):
                start = max(0, idx - context)
                end = min(len(lines), idx + context + 1)
                for j in range(start, end):
                    marker = ":" if j == idx else "-"
                    hits.append(f"{rel}{marker}{j + 1}{marker} {lines[j].strip()[:160]}")
                    if len(hits) >= max_hits:
                        hits.append(f"... [truncated at {max_hits} lines]")
                        return "\n".join(hits)
    return "\n".join(hits) if hits else "(no matches)"


def _extract_symbols(fp: Path) -> list[str]:
    suffix = fp.suffix.lower()
    try:
        if fp.stat().st_size > 256_000:
            return []
        text = fp.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return []

    if suffix == ".py":
        try:
            tree = ast.parse(text)
            syms: list[str] = []
            for node in tree.body:
                if isinstance(node, ast.ClassDef):
                    methods = [n.name for n in node.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))][:6]
                    m_str = f"({', '.join(methods)})" if methods else ""
                    syms.append(f"class {node.name}{m_str}")
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    syms.append(f"def {node.name}")
            return syms[:14]
        except SyntaxError:
            return []

    pat = _SYMBOL_PATTERNS.get(suffix)
    if not pat:
        return []
    syms = []
    for line in text.splitlines():
        m = pat.match(line)
        if m:
            name = next((g for g in m.groups() if g), None)
            if name and name not in syms:
                syms.append(name)
                if len(syms) >= 12:
                    break
    return syms


def build_repo_map(root: Path, *, max_files: int = 60, max_chars: int = 3200) -> str:
    """Build a compact AST/symbol map of the workspace for Turn-1 proactive navigation."""
    root = root.resolve()
    lines: list[str] = []
    used = 0
    count = 0
    for fp in _iter_workspace_files(root):
        count += 1
        if count > max_files:
            lines.append(f"... [repo map capped at {max_files} files]")
            break
        rel = str(fp.relative_to(root))
        syms = _extract_symbols(fp)
        entry = f"- {rel}" + (f": {', '.join(syms)}" if syms else "")
        if used + len(entry) + 1 > max_chars:
            lines.append("... [repo map truncated]")
            break
        lines.append(entry)
        used += len(entry) + 1
    return "\n".join(lines) if lines else "(empty workspace)"


def exa_search(
    query: str,
    *,
    num_results: int = 5,
    api_key: str | None = None,
    timeout: float = 15.0,
    opener: Callable | None = None,
) -> str:
    """Query Exa Search API for up-to-date facts, trivia, and library docs (zero external deps)."""
    key = (api_key or os.environ.get("EXA_API_KEY") or "").strip()
    if not key:
        return "exa_search unavailable: EXA_API_KEY is not set in environment."
    payload = json.dumps({
        "query": query.strip(),
        "type": "auto",
        "numResults": max(1, min(int(num_results), 8)),
        "contents": {"highlights": {"maxCharacters": 900}},
    }).encode("utf-8")
    req = urllib.request.Request(
        "https://api.exa.ai/search",
        data=payload,
        headers={
            "Content-Type": "application/json",
            "x-api-key": key,
            "User-Agent": "Kuon-1.1-Agent/1.0",
        },
        method="POST",
    )
    open_fn = opener or urllib.request.urlopen
    try:
        with open_fn(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return f"exa_search HTTP {exc.code}: {exc.reason}"
    except Exception as exc:
        return f"exa_search error: {exc}"

    results = data.get("results") or []
    if not results:
        return "(no Exa search results)"
    out: list[str] = []
    for idx, item in enumerate(results, 1):
        title = str(item.get("title") or "(untitled)").strip()
        url = str(item.get("url") or "").strip()
        highlights = item.get("highlights") or []
        snippet = " ... ".join(str(h).strip() for h in highlights[:2]) if highlights else str(item.get("text") or "")[:400]
        out.append(f"[{idx}] {title}\n    URL: {url}\n    {snippet.strip()}")
    return "\n\n".join(out)


class BrowserE2EClient:
    """Lightweight user-browser E2E controller wrapping the local `browse` CLI (Brave/Chromium CDP)."""

    def __init__(
        self,
        *,
        browse_bin: str | None = None,
        default_tab: str | None = None,
        runner: Callable[..., subprocess.CompletedProcess] | None = None,
        allow_prod_write: bool = False,
    ):
        self.browse_bin = browse_bin or shutil.which("browse") or str(Path.home() / ".local/bin/browse")
        self.default_tab = default_tab
        self._runner = runner or subprocess.run
        self.allow_prod_write = allow_prod_write
        self._last_url = ""

    def _exec(self, args: list[str], *, timeout: float = 20.0) -> tuple[bool, str]:
        if not self._runner or (self._runner is subprocess.run and not Path(self.browse_bin).exists()):
            return False, f"browser tool unavailable: `{self.browse_bin}` not found."
        cmd = [self.browse_bin] + args
        if self.default_tab and "--tab" not in args:
            cmd.extend(["--tab", self.default_tab])
        try:
            proc = self._runner(cmd, capture_output=True, text=True, timeout=timeout)
            out = ((proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")).strip()
            return proc.returncode == 0, out
        except Exception as exc:
            return False, f"browser command error: {exc}"

    def _is_prod_url(self, url: str) -> bool:
        low = (url or "").lower()
        if not low:
            return False
        if any(loc in low for loc in ("localhost", "127.0.0.1", "0.0.0.0", ".local", "dev.", "staging.", "uat.")):
            return False
        return any(prod in low for prod in ("esb.co.id", "esbcore", "prod.", "production"))

    def open(self, url: str) -> str:
        self._last_url = url.strip()
        ok, out = self._exec(["navigate", self._last_url])
        return out[:2000] if ok else f"browser_open failed: {out[:600]}"

    def snapshot(self, *, max_lines: int = 90) -> str:
        ok, out = self._exec(["snapshot"])
        if not ok:
            return f"browser_snapshot failed: {out[:600]}"
        lines = out.splitlines()
        if len(lines) > max_lines:
            return "\n".join(lines[:max_lines] + [f"... [{len(lines) - max_lines} elements omitted]"])
        return out

    def click(self, ref: str) -> str:
        if not self.allow_prod_write and self._is_prod_url(self._last_url):
            return f"BLOCKED_BY_SAFETY_GUARD: Refusing browser_click on production URL ({self._last_url})."
        ok, out = self._exec(["click", str(ref).strip()])
        return out[:1200] if ok else f"browser_click failed: {out[:600]}"

    def fill(self, ref: str, text: str) -> str:
        if not self.allow_prod_write and self._is_prod_url(self._last_url):
            return f"BLOCKED_BY_SAFETY_GUARD: Refusing browser_fill on production URL ({self._last_url})."
        ok, out = self._exec(["fill", str(ref).strip(), str(text)])
        return out[:1200] if ok else f"browser_fill failed: {out[:600]}"

    def eval_js(self, expression: str) -> str:
        ok, out = self._exec(["eval", expression])
        return out[:2000] if ok else f"browser_eval failed: {out[:600]}"


def check_file_syntax(rel_path: str, content: str) -> tuple[bool, str]:
    """Fast multi-language syntax check before committing an edit (Python, JSON, Go, PHP)."""
    suffix = Path(rel_path).suffix.lower()
    if suffix == ".py":
        try:
            ast.parse(content, filename=rel_path)
            return True, ""
        except SyntaxError as exc:
            return False, f"SyntaxError: {exc.msg} at line {exc.lineno}"
    if suffix == ".json":
        try:
            json.loads(content)
            return True, ""
        except json.JSONDecodeError as exc:
            return False, f"JSONDecodeError: {exc.msg} at line {exc.lineno}"
    if suffix == ".go":
        gofmt = shutil.which("gofmt")
        if gofmt:
            proc = subprocess.run([gofmt, "-e"], input=content, capture_output=True, text=True, timeout=5)
            if proc.returncode != 0:
                return False, f"Go syntax error: {(proc.stderr or proc.stdout).strip()[:300]}"
    elif suffix == ".php":
        php_bin = shutil.which("php")
        if php_bin:
            proc = subprocess.run([php_bin, "-l"], input=content, capture_output=True, text=True, timeout=5)
            if proc.returncode != 0:
                return False, f"PHP syntax error: {(proc.stderr or proc.stdout).strip()[:300]}"
    return True, ""


def _run_git_readonly(root: Path, git_args: list[str], *, max_chars: int = 4000) -> str:
    git_bin = shutil.which("git")
    if not git_bin:
        return "git unavailable in PATH."
    try:
        proc = subprocess.run(
            [git_bin, *git_args],
            cwd=str(root.resolve()),
            capture_output=True,
            text=True,
            timeout=10,
        )
        out = ((proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")).strip()
        if not out:
            return "(empty)"
        if len(out) > max_chars:
            return out[:max_chars] + f"\n... [truncated at {max_chars} chars]"
        return out
    except Exception as exc:
        return f"git error: {exc}"


def git_status(root: Path) -> str:
    return _run_git_readonly(root, ["status", "--short", "--branch"], max_chars=2500)


def git_diff(root: Path, path: str = "", *, max_chars: int = 4000) -> str:
    args = ["diff", "--no-color"]
    if path.strip():
        args.extend(["--", path.strip()])
    return _run_git_readonly(root, args, max_chars=max_chars)


def git_log(root: Path, *, limit: int = 10) -> str:
    n = max(1, min(int(limit), 30))
    return _run_git_readonly(root, ["log", f"-n{n}", "--oneline", "--decorate"], max_chars=2500)


def save_verified_trace(
    trace_path: Path,
    *,
    task: str,
    messages: list[dict[str, str]],
    metadata: dict | None = None,
) -> None:
    """Append a verified passing multi-turn trajectory to JSONL for future RFT/GRPO self-improvement."""
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "task": task,
        "messages": messages,
        "metadata": metadata or {},
    }
    with trace_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
