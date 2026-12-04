"""Workspace rules auto-loader and Production Safety Guard for Kuon 1.1 Agentic Harness.

Protects production databases, live endpoints, and git remotes from accidental mutation,
and automatically loads local workspace guardrails (`AGENTS.md`, `.clauderules`, `CLAUDE.md`).
"""

from __future__ import annotations

import re
from pathlib import Path

RULE_FILENAMES = ("AGENTS.md", ".clauderules", "CLAUDE.md", ".cursorrules")

# Always-blocked catastrophic or unconfirmed destructive patterns
_HARD_BLOCK_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\brm\s+-(?:[a-zA-Z]*r[a-zA-Z]*f|[a-zA-Z]*f[a-zA-Z]*r)[a-zA-Z]*\s+(/\*?|~|\$HOME|\.\.)(\s|$)"), "Catastrophic recursive delete outside workspace"),
    (re.compile(r"\b(mkfs|dd\s+if=/dev/|shutdown|reboot)\b", re.I), "Destructive system-level command"),
    (re.compile(r"\bgit\s+clean\s+-[a-zA-Z]*f[a-zA-Z]*x", re.I), "git clean -fdx wipes untracked files"),
    (re.compile(r"\bgit\s+push\b.*(--force|-f\b)", re.I), "Force-push to remote requires explicit user approval"),
    (re.compile(r"\bgit\s+push\b", re.I), "git push requires explicit user approval per workspace rules"),
    (re.compile(r"\bgit\s+commit\b", re.I), "git commit requires explicit user approval per workspace rules"),
    (re.compile(r"\b(DROP\s+DATABASE|DROP\s+SCHEMA|DROP\s+TABLE|TRUNCATE\s+TABLE)\b", re.I), "Destructive SQL DDL statement blocked"),
    (re.compile(r"\bDELETE\s+FROM\s+\S+\s*(;|$)", re.I), "Unbounded SQL DELETE without WHERE clause blocked"),
]

# Prod-environment write/mutation blockers (read-only allowed, writes blocked!)
_PROD_INDICATORS = re.compile(
    r"(-e\s+prod\b|--env[=\s]+prod\b|esb_main_prod|prod[-_.](db|api|mysql|postgres)|(^|[/.@_-])prod\.|production\b|(api|core)\.esb\.co\.id)",
    re.I,
)
_WRITE_INDICATORS = re.compile(
    r"\b(INSERT\s+INTO|UPDATE\s+\S+\s+SET|DELETE\s+FROM|ALTER\s+TABLE|CREATE\s+TABLE|REPLACE\s+INTO|repair|migrate|rollback|seed|curl\b.*(-X\s*(POST|PUT|PATCH|DELETE)|--data|-d\s))\b",
    re.I,
)


def check_command_safety(cmd: str, *, allow_destructive: bool = False) -> tuple[bool, str]:
    """Return (allowed, reason). Blocks destructive or prod-mutating commands unless explicitly allowed."""
    if allow_destructive:
        return True, "ok"
    text = cmd.strip()
    if not text:
        return False, "BLOCKED_BY_SAFETY_GUARD: Empty command."

    for pat, reason in _HARD_BLOCK_PATTERNS:
        if pat.search(text):
            return False, f"BLOCKED_BY_SAFETY_GUARD: {reason}. Ask the user for explicit confirmation first."

    if _PROD_INDICATORS.search(text) and _WRITE_INDICATORS.search(text):
        return (
            False,
            "BLOCKED_BY_SAFETY_GUARD: Production write/mutation detected. Production is READ-ONLY — reproduce locally instead.",
        )

    return True, "ok"


def load_workspace_rules(root: Path, *, max_chars: int = 3200, max_parent_levels: int = 2) -> str:
    """Discover and load local rule files (AGENTS.md, .clauderules, CLAUDE.md) near workspace root."""
    root = root.resolve()
    search_dirs: list[Path] = [root]
    cur = root
    for _ in range(max_parent_levels):
        if cur.parent == cur:
            break
        cur = cur.parent
        search_dirs.append(cur)

    sections: list[str] = []
    seen: set[Path] = set()
    used = 0
    for d in search_dirs:
        if max_chars - used <= 120:
            break
        for fname in RULE_FILENAMES:
            fp = d / fname
            if not fp.is_file():
                continue
            real = fp.resolve()
            if real in seen:
                continue
            seen.add(real)
            try:
                content = fp.read_text(encoding="utf-8", errors="ignore").strip()
            except Exception:
                continue
            if not content:
                continue
            budget = max_chars - used
            if budget <= 120:
                break
            snippet = content[:budget]
            if len(content) > budget:
                snippet += "\n...[rules truncated]..."
            sections.append(f"### Rules from {fp.name} ({fp.parent.name})\n{snippet}")
            used += len(snippet)
    return "\n\n".join(sections)
