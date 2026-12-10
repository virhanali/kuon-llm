"""Text helpers shared by the agent: tokenization, chunking, prompt format, thinking-strip."""

from __future__ import annotations

import re

_WORD_RE = re.compile(r"\w+", re.UNICODE)

STOPWORDS = frozenset("""
a an and are as at be but by can could do does did for from had has have he her
hers him his how i if in into is it its just like may me might more most my no
nor not of on or our out over said same she should so some such than that the
their them then there these they this those through to too under up very was we
were what when where which while who whom why will with would you your
""".split())


def words(text: str) -> list[str]:
    """Lowercase word tokens without stopwords or single characters."""
    return [w for w in _WORD_RE.findall(text.lower()) if len(w) > 1 and w not in STOPWORDS]


# ---------------------------------------------------------------------------
# Legacy plain-text chat prompt (User:/Assistant:), used by non-chat engines.
# Kept byte-identical to kuon.chat.format_prompt so existing prompts/tests
# do not change; kuon_agent no longer needs the legacy kuon package at import.
# ---------------------------------------------------------------------------

USER_PREFIX = "User: "
ASSISTANT_PREFIX = "Assistant:"
BUSINESS_INSTRUCTIONS = (
    "Use the user's stated facts, not guesses. If a key fact is missing, ask one question. "
    "Otherwise suggest one action and how to check it. Reply in the user's language.\n\n"
)


def format_prompt(user: str, *, evidence: str | None = None, business: bool = False) -> str:
    """Prompt text for plain-text engines. Ends at ':' on purpose (see kuon.chat)."""
    context = f"\nEvidence:\n{evidence.strip()}" if evidence is not None else ""
    instructions = BUSINESS_INSTRUCTIONS if business else ""
    return f"{instructions}{USER_PREFIX}{user.strip()}{context}\n{ASSISTANT_PREFIX}"


# ---------------------------------------------------------------------------
# <think>... </think> stripping (non-streaming + streaming).
# Nanbeige/Qwen-style reasoning models may emit thinking inline even when
# non-thinking mode is requested; on a 2 vCPU VPS that wastes minutes.
# Engines therefore (a) request non-thinking mode and (b) strip defensively.
# ---------------------------------------------------------------------------

_OPEN_TAG_RE = re.compile(r"<(?:think|thinking)\b[^>]*>", re.I)
_CLOSE_TAG_RE = re.compile(r"</(?:think|thinking)\b[^>]*>", re.I)
_OPEN_BLOCK_RE = re.compile(
    r"<(?:think|thinking)\b[^>]*>.*?</(?:think|thinking)\b[^>]*>", re.I | re.S)
_OPEN_UNCLOSED_RE = re.compile(r"<(?:think|thinking)\b[^>]*>.*$", re.I | re.S)


def strip_thinking(text: str) -> str:
    """Remove all `<think>...</think>` blocks (and an unclosed trailing block)."""
    if not text:
        return ""
    cleaned = _OPEN_BLOCK_RE.sub("", text)
    cleaned = _OPEN_UNCLOSED_RE.sub("", cleaned)
    return cleaned.strip()


# Alias: some callers/tests use the plural/block name.
strip_think_blocks = strip_thinking


def _partial_holdback(buf: str, *, closing: bool) -> int:
    """Length of the suffix of `buf` that could still grow into a think tag."""
    if closing:
        prefixes = ("</think", "</thinking")
        partial_re = re.compile(r"</(?:think|thinking)\b[^>]*$", re.I)
    else:
        prefixes = ("<think", "<thinking")
        partial_re = re.compile(r"<(?:think|thinking)\b[^>]*$", re.I)
    m = partial_re.search(buf)
    if m:
        return len(buf) - m.start()
    for n in range(min(len(buf), 10), 0, -1):
        suffix = buf[-n:].casefold()
        if any(p.startswith(suffix) for p in prefixes):
            return n
    return 0


class ThinkStripper:
    """Stateful streaming stripper: feed SSE deltas, get only visible text.

    Handles tags split across chunk boundaries such as ``"<thi"``, ``"nk>``.
    Text that merely looks like ``<t...`` (e.g. ``<table>``) is passed through.
    An unclosed ``<think>`` block swallows the rest of the stream.
    """

    def __init__(self) -> None:
        self._buf = ""
        self._in_think = False

    def feed(self, chunk: str) -> str:
        if not chunk:
            return ""
        self._buf += chunk
        out: list[str] = []
        while self._buf:
            if self._in_think:
                m = _CLOSE_TAG_RE.search(self._buf)
                if m:
                    self._buf = self._buf[m.end():]
                    self._in_think = False
                    continue
                hold = _partial_holdback(self._buf, closing=True)
                self._buf = self._buf[-hold:] if hold else ""
                break
            m = _OPEN_TAG_RE.search(self._buf)
            if m:
                out.append(self._buf[:m.start()])
                self._buf = self._buf[m.end():]
                self._in_think = True
                continue
            hold = _partial_holdback(self._buf, closing=False)
            if hold:
                out.append(self._buf[:-hold])
                self._buf = self._buf[-hold:]
            else:
                out.append(self._buf)
                self._buf = ""
            break
        return "".join(out)

    def finish(self) -> str:
        """Flush held-back visible text; discard an unclosed think block."""
        if self._in_think:
            self._buf = ""
            return ""
        result, self._buf = self._buf, ""
        return result
