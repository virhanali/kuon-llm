"""Tiny search tools built on the standard library.

- Wikipedia: the official MediaWiki API (search + plaintext extracts).
- DuckDuckGo: the no-JavaScript HTML endpoint (plus the lite endpoint).
- Exa: optional, only when `EXA_API_KEY` is set.

All return [] on network errors — the agent degrades gracefully and says
it does not know instead of hallucinating.

Relevance: backends get a cleaned content-word query (no question words).
Wikipedia extracts are reduced to the sentences that actually match the
query instead of blindly taking the first N characters, and callers can
drop sources whose snippets never mention the asked-about focus terms
(see `filter_relevant_sources`). That is what stops answers like picking
"Bank KB Indonesia" for "Siapa presiden Indonesia sekarang?".
"""

from __future__ import annotations

import html as _html
import json
import os
import re
import urllib.parse
import urllib.request
from dataclasses import dataclass

USER_AGENT = "KuonAgent/0.1 (educational research; https://github.com/virhanali/kuon-llm)"
WIKI_API = "https://en.wikipedia.org/w/api.php"
DDG_HTML = "https://html.duckduckgo.com/html/"
DDG_LITE = "https://lite.duckduckgo.com/lite/"
EXA_SEARCH_API = "https://api.exa.ai/search"

_TRUSTED_DOMAIN_SUFFIXES = (
    ".go.id", ".gov", ".edu", ".ac.id", "wikipedia.org", "wikidata.org",
    "bps.go.id", "bi.go.id", "ojk.go.id", "reuters.com", "apnews.com", "bbc.com",
    "antaranews.com", "kompas.com", "tempo.co", "kontan.co.id", "bisnis.com", "cnbcindonesia.com",
)

# Question words / glue / temporal words carry no search content: they are
# stripped from backend queries and excluded from relevance terms. Temporal
# intent is handled separately (see has_temporal_marker) because "sekarang"
# answers must come from evidence, not from the model's stale weights.
_QUERY_STOPWORDS = frozenset("""
siapa apa apakah kapan dimana mana mengapa kenapa bagaimana berapa adakah itu ini dia beliau
mereka tersebut yang dan atau ke dari di pada untuk dengan oleh tentang
who what when where why how which whom whose is are was were do does did s
the a an and or of in on at to for with by
sekarang kini terbaru terkini mutakhir hari saat now current currently latest today
""".split())

_TEMPORAL_RE = re.compile(
    r"\b(?:sekarang|saat\s+ini|hari\s+ini|kini|terkini|terbaru|mutakhir|"
    r"now|current(?:ly)?|latest|today|incumbent)\b",
    re.I,
)
_CURRENT_SENTENCE_RE = re.compile(
    r"\b(?:sekarang|saat\s+ini|kini|sejak|menjabat|sedang\s+menjabat|"
    r"current(?:ly)?|since|incumbent|holds?\s+office|in\s+office)\b",
    re.I,
)

_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9À-ÖØ-öø-ÿ]*|\d+(?:[.,]\d+)*")
_SYNONYMS = {"ri": "indonesia", "republik": "indonesia"}


@dataclass
class Source:
    title: str
    url: str
    text: str


def has_temporal_marker(query: str) -> bool:
    """True for 'sekarang / saat ini / now / current ...' questions."""
    return bool(_TEMPORAL_RE.search(query or ""))


def _stem(word: str) -> str:
    """Very light Indonesian/English stemming for term matching only."""
    w = (word or "").casefold()
    for suffix in ("nya", "kan", "an"):
        if len(w) > 5 and w.endswith(suffix):
            w = w[: -len(suffix)]
            break
    for prefix in ("meng", "meny", "men", "me", "pe", "ber", "ter", "ke", "di"):
        if len(w) > 5 and w.startswith(prefix) and len(w) - len(prefix) >= 4:
            w = w[len(prefix):]
            break
    return _SYNONYMS.get(w, w)


def _content_tokens(text: str) -> list[str]:
    """Original-case content tokens (no question words), order preserved."""
    out: list[str] = []
    seen: set[str] = set()
    for tok in _TOKEN_RE.findall(text or ""):
        low = tok.casefold()
        if low in _QUERY_STOPWORDS or (len(tok) < 2 and not tok.isdigit()):
            continue
        if low in seen:
            continue
        seen.add(low)
        out.append(tok)
    return out


def _terms_from(text: str) -> list[str]:
    """Stemmed substantive terms of `text`, deduplicated, order preserved."""
    terms: list[str] = []
    seen: set[str] = set()
    for tok in _content_tokens(text):
        stem = _stem(tok)
        if stem and stem not in seen:
            seen.add(stem)
            terms.append(stem)
    return terms


def _latest_segment(query: str) -> str:
    """Newest sub-question of an expanded query (``prior? latest?``).

    Splitting on '?' gives ``[prior, latest, '']`` for an expanded follow-up
    and ``[question, '']`` for a single question, so the last non-empty part
    is the newest sub-question in both shapes.
    """
    q = (query or "").strip()
    if "?" in q:
        parts = [p.strip() for p in q.split("?") if p.strip()]
        if parts:
            return parts[-1]
    return q


def query_terms(query: str) -> list[str]:
    """Substantive terms used for relevance scoring.

    For expanded follow-up queries (``prior? latest?``) only the latest
    sub-question counts, so a snippet answering the newest question is not
    punished for missing words from the earlier turn.
    """
    terms = _terms_from(_latest_segment(query))
    return terms or _terms_from(query or "")


def clean_search_query(query: str) -> str:
    """Content-word query for search backends (whole conversation context)."""
    tokens = _content_tokens(query or "")
    return " ".join(tokens) if tokens else (query or "").strip()


def _text_stems(text: str) -> set[str]:
    """Stemmed tokens of a snippet/title, including glue words."""
    stems: set[str] = set()
    for tok in _TOKEN_RE.findall(text or ""):
        if len(tok) >= 2 or tok.isdigit():
            stems.add(_stem(tok))
    return stems


def _matched_terms(terms: list[str], stems: set[str]) -> set[str]:
    matched: set[str] = set()
    for term in terms:
        if term in stems:
            matched.add(term)
            continue
        if len(term) >= 5:
            for stem in stems:
                if len(stem) >= 4 and (stem.startswith(term) or term.startswith(stem)):
                    matched.add(term)
                    break
    return matched


def relevance_score(query: str, title: str, text: str) -> float:
    """Fraction of the query's substantive terms present in title+text."""
    terms = query_terms(query)
    if not terms:
        return 0.0
    stems = _text_stems(f"{title}\n{text}")
    return len(_matched_terms(terms, stems)) / len(terms)


def source_is_relevant(query: str, source: Source) -> bool:
    """Whether a snippet plausibly addresses the question.

    Rule (only applied with >= 2 substantive terms; short queries trust the
    search engine's own ranking):
    keep when coverage >= 0.6, or the focus term (first term, e.g.
    "presiden") is present with coverage >= 1/3, or at least half the
    terms are present. A snippet mentioning only a generic term such as
    the country name — and never the focus — is dropped.
    """
    terms = query_terms(query)
    if len(terms) < 2:
        return True
    stems = _text_stems(f"{source.title}\n{source.text}")
    matched = _matched_terms(terms, stems)
    coverage = len(matched) / len(terms)
    if coverage >= 0.6:
        return True
    if terms[0] in matched and coverage >= 0.34:
        return True
    return len(matched) >= 2 and coverage >= 0.5


def filter_relevant_sources(query: str, sources: list[Source]) -> list[Source]:
    """Drop sources whose snippets do not address the question."""
    return [s for s in sources if source_is_relevant(query, s)]


def rank_sources(query: str, sources: list[Source]) -> list[Source]:
    """Stable sort by relevance score (ties keep the backend's order)."""
    return sorted(sources, key=lambda s: -relevance_score(query, s.title, s.text))


def relevant_excerpt(text: str, query: str, max_chars: int = 1200) -> str:
    """Pick the sentences of `text` most relevant to `query`, within budget.

    Instead of the first `max_chars` characters (which are often just the
    office/definition intro), sentences matching the asked terms — with a
    small bonus for current-holder sentences ("saat ini adalah ... sejak")
    and for the opening sentences — are selected and restored to reading
    order. Falls back to the plain head of the text when nothing matches.
    """
    clean = " ".join((text or "").split())
    if not clean or max_chars <= 0:
        return ""
    if len(clean) <= max_chars:
        return clean
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", clean) if s.strip()]
    # Dedupe (search snippet + extract often repeat the same sentences).
    seen: set[str] = set()
    unique: list[str] = []
    for sentence in sentences:
        key = sentence.casefold()
        if key not in seen:
            seen.add(key)
            unique.append(sentence)
    terms = query_terms(query) or _terms_from(query or "")

    def score(idx: int, sentence: str) -> float:
        matched = len(_matched_terms(terms, _text_stems(sentence))) if terms else 0
        value = matched * 2.0
        if has_temporal_marker(query) and _CURRENT_SENTENCE_RE.search(sentence):
            value += 1.0
        if idx == 0:
            value += 0.5
        elif idx == 1:
            value += 0.25
        return value

    scored = [(score(i, s), i, s) for i, s in enumerate(unique)]
    if not any(_matched_terms(terms, _text_stems(s)) for _, _, s in scored):
        return clean[:max_chars].rstrip()
    chosen: list[tuple[int, str]] = []
    used = 0
    for _sc, idx, sentence in sorted(scored, key=lambda x: -x[0]):
        piece = sentence if used == 0 else " " + sentence
        if used + len(piece) <= max_chars:
            chosen.append((idx, sentence))
            used += len(piece)
        elif not chosen:
            chosen.append((idx, sentence[:max_chars].rstrip()))
            used = max_chars
            break
    chosen.sort()
    return " ".join(s for _, s in chosen)[:max_chars].rstrip()


# ---------------------------------------------------------------------------
# Backends
# ---------------------------------------------------------------------------

def _get(url: str, timeout: float = 12.0) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return response.read()


def wikipedia_search(query: str, limit: int = 2, extract_chars: int = 2500, *, lang: str = "en") -> list[Source]:
    """Search Wikipedia (en or id); return query-relevant sentences per page."""
    wiki_lang = lang if lang in ("en", "id") else "en"
    api_url = f"https://{wiki_lang}.wikipedia.org/w/api.php"
    search_query = clean_search_query(query) or query
    try:
        search_url = api_url + "?" + urllib.parse.urlencode({
            "action": "query", "list": "search", "srsearch": search_query,
            "format": "json", "srlimit": limit,
        })
        hits = json.loads(_get(search_url)).get("query", {}).get("search", [])
        sources: list[Source] = []
        for hit in hits:
            title = hit["title"]
            extract_url = api_url + "?" + urllib.parse.urlencode({
                "action": "query", "prop": "extracts", "explaintext": 1,
                "exintro": 0, "redirects": 1, "titles": title, "format": "json",
            })
            pages = json.loads(_get(extract_url)).get("query", {}).get("pages", {})
            full_text = next(iter(pages.values()), {}).get("extract", "") or ""
            snippet = _clean(hit.get("snippet", "") or "")
            combined = f"{snippet}\n{full_text[:80000]}" if snippet else full_text[:80000]
            text = relevant_excerpt(combined, query, max_chars=extract_chars) if combined else ""
            if text:
                url = f"https://{wiki_lang}.wikipedia.org/wiki/" + urllib.parse.quote(title.replace(" ", "_"))
                sources.append(Source(title=title, url=url, text=text))
        return sources
    except Exception:
        return []


_TAG_RE = re.compile(r"<[^>]+>")
_RESULT_RE = re.compile(
    r'class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>', re.S)
_SNIPPET_RE = re.compile(r'class="result__snippet"[^>]*>(.*?)</a>', re.S)
_LITE_RESULT_RE = re.compile(
    r"class=['\"]result-link['\"][^>]*href=['\"]([^'\"]+)['\"][^>]*>(.*?)</a>", re.S)
_LITE_RESULT_ALT_RE = re.compile(
    r"href=['\"]([^'\"]+)['\"][^>]*class=['\"]result-link['\"][^>]*>(.*?)</a>", re.S)
_LITE_SNIPPET_RE = re.compile(r"class=['\"]result-snippet['\"][^>]*>(.*?)</td>", re.S)


def _clean(fragment: str) -> str:
    text = _TAG_RE.sub("", fragment or "")
    text = _html.unescape(text)
    return " ".join(text.split()).strip()


def _unwrap_ddg_url(url: str) -> str:
    url = _html.unescape(url or "")
    if "uddg=" in url:
        query = urllib.parse.urlparse(url).query
        target = urllib.parse.parse_qs(query).get("uddg", [""])[0]
        if target:
            return target
    return url


def _parse_ddg_html(html_text: str, limit: int) -> list[Source]:
    results = _RESULT_RE.findall(html_text)
    snippets = _SNIPPET_RE.findall(html_text)
    sources: list[Source] = []
    for i, (href, title_html) in enumerate(results[:limit]):
        snippet = _clean(snippets[i]) if i < len(snippets) else ""
        sources.append(Source(
            title=_clean(title_html),
            url=_unwrap_ddg_url(href),
            text=snippet,
        ))
    return [s for s in sources if s.text]


def _parse_ddg_lite(html_text: str, limit: int) -> list[Source]:
    results = _LITE_RESULT_RE.findall(html_text) or _LITE_RESULT_ALT_RE.findall(html_text)
    snippets = _LITE_SNIPPET_RE.findall(html_text)
    sources: list[Source] = []
    for i, (href, title_html) in enumerate(results[:limit]):
        snippet = _clean(snippets[i]) if i < len(snippets) else ""
        sources.append(Source(
            title=_clean(title_html),
            url=_unwrap_ddg_url(href),
            text=snippet,
        ))
    return [s for s in sources if s.text]


def duckduckgo_search(query: str, limit: int = 5) -> list[Source]:
    """Scrape the no-JS DuckDuckGo results page (lite endpoint as fallback)."""
    cleaned = clean_search_query(query) or query
    try:
        html_text = _get(DDG_HTML + "?" + urllib.parse.urlencode({"q": cleaned})).decode("utf-8", "replace")
        sources = _parse_ddg_html(html_text, limit)
        if sources:
            return sources
    except Exception:
        pass
    try:
        lite = _get(DDG_LITE + "?" + urllib.parse.urlencode({"q": cleaned})).decode("utf-8", "replace")
        return _parse_ddg_lite(lite, limit)
    except Exception:
        return []


def _domain_of(url: str) -> str:
    host = urllib.parse.urlparse(url).netloc.lower()
    return host.removeprefix("www.")


def _is_trusted_domain(domain: str) -> bool:
    for suf in _TRUSTED_DOMAIN_SUFFIXES:
        clean = suf.lstrip(".")
        if domain == clean or domain.endswith("." + clean):
            return True
    return False


def exa_search(
    query: str,
    limit: int = 3,
    *,
    api_key: str | None = None,
    timeout: float = 12.0,
) -> list[Source]:
    """Query Exa AI Search API for clean, dated highlights with multi-domain source diversity.

    Reads `EXA_API_KEY` from environment when `api_key` is omitted. Returns [] gracefully if
    no key is configured or on network/API errors.
    """
    key = (api_key if api_key is not None else os.environ.get("EXA_API_KEY", "")).strip()
    if not key or not query.strip():
        return []
    body = json.dumps({
        "query": query.strip(),
        "type": "auto",
        "numResults": min(max(limit * 2, 5), 10),
        "contents": {
            "highlights": {"numSentences": 3, "highlightsPerUrl": 2},
        },
    }).encode("utf-8")
    req = urllib.request.Request(
        EXA_SEARCH_API,
        data=body,
        headers={
            "x-api-key": key,
            "Content-Type": "application/json",
            "User-Agent": USER_AGENT,
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8", errors="replace"))
    except Exception:
        return []

    raw_results = payload.get("results") or []
    candidates: list[tuple[int, str, Source]] = []
    for idx, item in enumerate(raw_results):
        if not isinstance(item, dict):
            continue
        url = str(item.get("url") or "").strip()
        title = str(item.get("title") or url or "Web result").strip()
        highlights = item.get("highlights") or []
        if isinstance(highlights, list):
            snippet = " ".join(str(h).strip() for h in highlights if str(h).strip())
        else:
            snippet = str(highlights).strip()
        if not snippet:
            snippet = str(item.get("text") or "").strip()[:800]
        if not snippet:
            continue
        pub_raw = str(item.get("publishedDate") or "").strip()
        pub_date = pub_raw[:10] if len(pub_raw) >= 10 and pub_raw[4:5] == "-" else ""
        if pub_date:
            title = f"{title} ({pub_date})"
        domain = _domain_of(url)
        priority = 0 if _is_trusted_domain(domain) else 1
        candidates.append((priority, domain, Source(title=title, url=url, text=snippet)))

    # Prioritize trusted/official domains and keep at most 1 result per domain for corroboration
    candidates.sort(key=lambda x: x[0])
    seen_domains: set[str] = set()
    chosen: list[Source] = []
    for _prio, domain, src in candidates:
        if domain and domain in seen_domains:
            continue
        if domain:
            seen_domains.add(domain)
        chosen.append(src)
        if len(chosen) >= limit:
            break
    return chosen


def web_search(query: str, limit: int = 3) -> list[Source]:
    """Use Exa AI when `EXA_API_KEY` is configured, falling back to DuckDuckGo otherwise.

    The backend query is cleaned (question words removed). Results are NOT
    relevance-filtered here — `exa_search`'s trusted-domain ordering is part
    of its contract; the agent filters/ranks with `filter_relevant_sources`
    before anything reaches the model.
    """
    cleaned = clean_search_query(query) or (query or "").strip()
    if not cleaned:
        return []
    if os.environ.get("EXA_API_KEY", "").strip():
        hits = exa_search(cleaned, limit=limit)
        if hits:
            return hits
    return duckduckgo_search(cleaned, limit=limit)
