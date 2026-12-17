"""Adapter alat riset bisnis Panggil.net untuk Kuon 1 (read-only, stdlib-only).

Modul ini sengaja hanya memakai pustaka standar Python dan `kuon_agent.search.Source`
supaya bisa dipakai di lingkungan produksi Kuon tanpa dependensi pihak ketiga.

Pagar pengaman:
- Fail-closed bila `PANGGIL_KEY` kosong atau formatnya tidak valid. Kunci tidak
  pernah dicetak, dikembalikan, atau dimasukkan ke pesan galat.
- Cache TTL per `(tool_name, normalized_params)`. Cache hit mengembalikan
  `cached=True` dan `charged_idr=0.0` tanpa HTTP.
- Batas belanja harian (`spent_today_idr`, reset per tanggal UTC+7) dicek
  sebelum request berbayar.
- Timeout ketat 15 detik, tanpa mengikuti redirect HTTP, dan galat generik
  tanpa detail vendor internal upstream.

Injeksi `http_fn` memakai protokol
`http_fn(method, url, headers, body, timeout) -> (status, payload)`.
Nilai balik `(status, payload)` boleh berupa dict/list JSON; nilai dict polos
dianggap status 200. Protokol ini membuat seluruh alur bisa diuji offline.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import statistics
import threading
import time
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable

from kuon_agent.search import Source


DEFAULT_BASE_URL = "https://panggil.net"
DEFAULT_MAX_CHARGE_IDR = 500.0
DEFAULT_DAILY_BUDGET_IDR = 5000.0
DEFAULT_CACHE_TTL_SECONDS = 21600
REQUEST_TIMEOUT_SECONDS = 15.0
USER_AGENT = "KuonAgent/0.1 (business research; https://github.com/virhanali/kuon-llm)"
WIB_OFFSET_SECONDS = 7 * 3600

_KEY_HEX = "0123456789abcdef"

_ERROR_SUMMARIES = {
    "panggil_not_configured": "Panggil.net belum dikonfigurasi dengan benar.",
    "panggil_invalid_config": "Konfigurasi Panggil.net tidak valid.",
    "daily_budget_exceeded": "Batas belanja harian riset sudah tercapai.",
    "panggil_timeout": "Permintaan riset melewati batas waktu.",
    "panggil_network_error": "Permintaan riset gagal karena gangguan jaringan.",
    "panggil_unauthorized": "Kunci Panggil.net di server tidak valid atau sudah dicabut.",
    "panggil_insufficient_credits": "Saldo Panggil.net di server tidak mencukupi.",
    "panggil_rate_limited": "Batas permintaan Panggil.net tercapai. Silakan coba lagi nanti.",
    "panggil_expired": "Sesi permintaan riset sudah kedaluwarsa.",
    "panggil_upstream_error": "Panggil.net belum dapat memuat data ini.",
    "panggil_bad_response": "Balasan Panggil.net tidak dapat diproses.",
    "invalid_argument": "Argumen alat riset tidak lengkap atau tidak valid.",
    "invalid_arguments": "Argumen alat riset tidak valid.",
    "unknown_research_tool": "Nama alat riset tidak dikenal.",
    "research_tool_failed": "Alat riset gagal dijalankan.",
}


def _strip_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _collapse(value: Any) -> str:
    if value is None or isinstance(value, (dict, list, tuple)):
        return ""
    return " ".join(str(value).replace("\u00a0", " ").split()).strip()


def _truncate(value: Any, limit: int) -> str:
    text = _collapse(value)
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 1)].rstrip() + "…"


def _is_finite_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return False
    return number == number and float("-inf") < number < float("inf")


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw.strip())
    except (TypeError, ValueError):
        return default
    if not _is_finite_number(value):
        return default
    return max(0.0, float(value))


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw.strip())
    except (TypeError, ValueError):
        return default
    if not _is_finite_number(value) or value < 0:
        return default
    return int(value)


def is_valid_api_key(key: Any) -> bool:
    """Validasi format kunci Panggil.net tanpa pernah mencetak nilainya."""
    text = _strip_text(key)
    if text.startswith("pg_live_"):
        suffix = text[len("pg_live_"):]
    elif text.startswith("pg_test_"):
        suffix = text[len("pg_test_"):]
    else:
        return False
    return len(suffix) == 64 and all(ch in _KEY_HEX for ch in suffix)


def _valid_base_url(base_url: Any) -> str:
    text = _strip_text(base_url).rstrip("/")
    if not text:
        return ""
    if text.startswith("https://"):
        rest = text[len("https://"):]
    elif text.startswith("http://"):
        rest = text[len("http://"):]
    else:
        return ""
    if "?" in text or "#" in text:
        return ""
    host = rest.split("/", 1)[0]
    if not host or any(ch.isspace() for ch in host) or "@" in host:
        return ""
    return text


@dataclass
class PanggilToolConfig:
    """Konfigurasi alat riset Panggil.net dari environment."""

    api_key: str = field(default="", repr=False)
    base_url: str = DEFAULT_BASE_URL
    max_charge_idr: float = DEFAULT_MAX_CHARGE_IDR
    daily_budget_idr: float = DEFAULT_DAILY_BUDGET_IDR
    cache_ttl_seconds: int = DEFAULT_CACHE_TTL_SECONDS
    cache_db_path: str = ""

    @classmethod
    def from_env(cls) -> "PanggilToolConfig":
        base = _strip_text(os.environ.get("PANGGIL_BASE_URL")) or DEFAULT_BASE_URL
        base = base.rstrip("/") or DEFAULT_BASE_URL
        return cls(
            api_key=_strip_text(os.environ.get("PANGGIL_KEY")),
            base_url=base,
            max_charge_idr=_env_float("PANGGIL_MAX_CHARGE_IDR", DEFAULT_MAX_CHARGE_IDR),
            daily_budget_idr=_env_float("PANGGIL_DAILY_BUDGET_IDR", DEFAULT_DAILY_BUDGET_IDR),
            cache_ttl_seconds=_env_int("PANGGIL_CACHE_TTL_SECONDS", DEFAULT_CACHE_TTL_SECONDS),
            cache_db_path=_strip_text(os.environ.get("PANGGIL_CACHE_DB_PATH")),
        )


class _PanggilFailure(Exception):
    """Kegagalan internal dengan kode generik yang aman ditampilkan."""

    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(code)


def _error_result(code: str, *, summary: str | None = None, data: dict | None = None) -> dict:
    return {
        "ok": False,
        "error": code,
        "cached": False,
        "charged_idr": 0.0,
        "summary": summary or _ERROR_SUMMARIES.get(code, _ERROR_SUMMARIES["panggil_upstream_error"]),
        "data": data if isinstance(data, dict) else {},
        "sources": [],
    }


def _format_idr_header(value: float) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = 0.0
    if number <= 0:
        return "0"
    if number == int(number):
        return str(int(number))
    return f"{number:.8f}".rstrip("0").rstrip(".")


def _normalize_for_cache(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            str(key): _normalize_for_cache(value[key])
            for key in sorted(value, key=lambda item: str(item))
        }
    if isinstance(value, (list, tuple)):
        return [_normalize_for_cache(item) for item in value]
    if isinstance(value, str):
        return " ".join(value.strip().split()).casefold()
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return round(value, 6) if _is_finite_number(value) else str(value)
    return value


def _cache_key(tool_name: str, params: dict) -> str:
    blob = json.dumps(
        {"tool": tool_name, "params": _normalize_for_cache(params)},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class _CacheStore:
    """Cache TTL thread-safe: memori bawaan atau SQLite bila path diisi."""

    def __init__(self, db_path: str) -> None:
        self._lock = threading.Lock()
        self._memory: dict[str, tuple[float, str]] = {}
        self._db_path = _strip_text(db_path)
        self._sqlite_ready = False
        if self._db_path and self._db_path != ":memory:":
            try:
                parent = os.path.dirname(os.path.abspath(self._db_path))
                if parent:
                    os.makedirs(parent, exist_ok=True)
                self._ensure_table()
                self._sqlite_ready = True
            except Exception:
                self._sqlite_ready = False

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self._db_path, timeout=5.0)

    def _ensure_table(self) -> None:
        conn = self._connect()
        try:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS panggil_cache ("
                "key TEXT PRIMARY KEY, created_at REAL NOT NULL, payload TEXT NOT NULL)"
            )
            conn.commit()
        finally:
            conn.close()

    def get(self, key: str, now: float, ttl_seconds: float) -> str | None:
        if ttl_seconds <= 0:
            return None
        with self._lock:
            if self._sqlite_ready:
                try:
                    conn = self._connect()
                    try:
                        row = conn.execute(
                            "SELECT created_at, payload FROM panggil_cache WHERE key = ?",
                            (key,),
                        ).fetchone()
                        if row is None:
                            return None
                        created = float(row[0])
                        payload = str(row[1])
                        if now - created < ttl_seconds:
                            return payload
                        conn.execute("DELETE FROM panggil_cache WHERE key = ?", (key,))
                        conn.commit()
                        return None
                    finally:
                        conn.close()
                except Exception:
                    pass
            entry = self._memory.get(key)
            if entry is None:
                return None
            created, payload = entry
            if now - created < ttl_seconds:
                return payload
            self._memory.pop(key, None)
            return None

    def set(self, key: str, now: float, payload: str) -> None:
        with self._lock:
            if self._sqlite_ready:
                try:
                    conn = self._connect()
                    try:
                        conn.execute(
                            "INSERT OR REPLACE INTO panggil_cache (key, created_at, payload) "
                            "VALUES (?, ?, ?)",
                            (key, float(now), payload),
                        )
                        conn.commit()
                        return
                    finally:
                        conn.close()
                except Exception:
                    pass
            self._memory[key] = (float(now), payload)


def _result_to_cache_json(summary: str, data: dict, sources: list[Source]) -> str:
    payload = {
        "summary": summary,
        "data": data,
        "sources": [
            {"title": source.title, "url": source.url, "text": source.text}
            for source in sources
        ],
    }
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def _result_from_cache_json(payload_json: str) -> dict | None:
    try:
        payload = json.loads(payload_json)
    except (TypeError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    raw_sources = payload.get("sources")
    sources: list[Source] = []
    if isinstance(raw_sources, list):
        for item in raw_sources:
            if not isinstance(item, dict):
                continue
            sources.append(
                Source(
                    title=str(item.get("title") or ""),
                    url=str(item.get("url") or ""),
                    text=str(item.get("text") or ""),
                )
            )
    data = payload.get("data")
    return {
        "ok": True,
        "cached": True,
        "charged_idr": 0.0,
        "summary": str(payload.get("summary") or ""),
        "data": data if isinstance(data, dict) else {},
        "sources": sources,
    }


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Jangan ikuti redirect HTTP agar header Authorization tidak berpindah host."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: D401
        return None


def _default_http_fn(
    method: str,
    url: str,
    headers: dict[str, str],
    body: Any,
    timeout: float,
) -> tuple[int, Any]:
    data = None
    if body is not None:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    opener = urllib.request.build_opener(_NoRedirectHandler)
    try:
        with opener.open(request, timeout=timeout) as response:
            raw = response.read()
            status = int(getattr(response, "status", 200) or 200)
    except Exception as exc:
        error_code = getattr(exc, "code", None)
        if not isinstance(error_code, int):
            raise
        status = int(error_code)
        try:
            raw = exc.read()
        except Exception:
            raw = b""
    if not raw:
        return status, {}
    try:
        parsed = json.loads(raw.decode("utf-8", errors="replace"))
    except (TypeError, ValueError):
        parsed = {}
    return status, parsed


def _map_status(status: int) -> str:
    if status == 401:
        return "panggil_unauthorized"
    if status == 402:
        return "panggil_insufficient_credits"
    if status == 429:
        return "panggil_rate_limited"
    if status == 410:
        return "panggil_expired"
    if status in (408, 504):
        return "panggil_timeout"
    return "panggil_upstream_error"


def _payload_error_code(payload: Any) -> str | None:
    if not isinstance(payload, dict):
        return None
    if payload.get("ok") is False or payload.get("success") is False:
        raw_error = payload.get("error")
        code = ""
        if isinstance(raw_error, dict):
            raw_code = raw_error.get("code") or raw_error.get("type") or ""
            code = _strip_text(raw_code).casefold()
        elif isinstance(raw_error, str):
            code = raw_error.strip().casefold()
        if code in ("unauthorized", "invalid_project_key", "invalid_api_key"):
            return "panggil_unauthorized"
        if code in ("insufficient_credits", "insufficient_balance"):
            return "panggil_insufficient_credits"
        if code in ("rate_limited", "rate_limit"):
            return "panggil_rate_limited"
        if code in ("expired", "ticket_expired"):
            return "panggil_expired"
        if code == "timeout":
            return "panggil_timeout"
        return "panggil_upstream_error"
    raw_error = payload.get("error")
    if raw_error:
        code = ""
        if isinstance(raw_error, dict):
            code = _strip_text(raw_error.get("code") or raw_error.get("type") or "").casefold()
        elif isinstance(raw_error, str):
            code = raw_error.strip().casefold()
        if code in ("unauthorized", "invalid_project_key", "invalid_api_key"):
            return "panggil_unauthorized"
        if code in ("insufficient_credits", "insufficient_balance"):
            return "panggil_insufficient_credits"
        if code in ("rate_limited", "rate_limit"):
            return "panggil_rate_limited"
        if code in ("expired", "ticket_expired"):
            return "panggil_expired"
        return "panggil_upstream_error"
    return None


def _transport_error_code(exc: Exception) -> str:
    name = type(exc).__name__.casefold()
    text = str(exc).casefold()
    if "timeout" in name or "timed out" in text or "timeout" in text:
        return "panggil_timeout"
    return "panggil_network_error"


def _lookup_keys(mapping: Any, keys: tuple[str, ...]) -> Any:
    if not isinstance(mapping, dict):
        return None
    for key in keys:
        if key in mapping:
            value = mapping[key]
            if value is not None and value != "":
                return value
    lowered = {str(key).casefold(): value for key, value in mapping.items()}
    for key in keys:
        value = lowered.get(key.casefold())
        if value is not None and value != "":
            return value
    return None


def _first_text(mapping: Any, keys: tuple[str, ...]) -> str:
    raw = _lookup_keys(mapping, keys)
    if raw is None:
        return ""
    if isinstance(raw, dict):
        inner = _lookup_keys(raw, ("text", "snippet", "title", "name", "url", "description"))
        if isinstance(inner, (dict, list)):
            return ""
        return _collapse(inner)
    if isinstance(raw, list):
        parts = []
        for item in raw:
            if isinstance(item, dict):
                text = _lookup_keys(item, ("text", "snippet", "highlight", "value"))
                if not isinstance(text, (dict, list)):
                    part = _collapse(text)
                    if part:
                        parts.append(part)
            else:
                part = _collapse(item)
                if part:
                    parts.append(part)
        return _collapse(" ".join(parts))
    return _collapse(raw)


def _parse_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
        return number if _is_finite_number(number) else None
    if isinstance(value, dict):
        inner = _lookup_keys(value, ("value", "amount", "rating", "score", "count"))
        return _parse_float(inner)
    text = _strip_text(value)
    if not text:
        return None
    cleaned = text.replace("\u00a0", " ")
    try:
        number = float(cleaned.replace(",", ".") if cleaned.count(",") == 1 and "." not in cleaned else cleaned)
        return number if _is_finite_number(number) else None
    except ValueError:
        pass
    candidate = ""
    started = False
    seen_dot = False
    seen_comma = False
    for ch in cleaned:
        if ch.isdigit() or (not started and ch == "-"):
            started = True
            candidate += ch
            continue
        if not started:
            continue
        if ch == "." and not seen_dot:
            seen_dot = True
            candidate += ch
            continue
        if ch == "," and not seen_comma and not seen_dot:
            seen_comma = True
            candidate += ch
            continue
        if started:
            break
    if not candidate:
        return None
    try:
        number = float(candidate.replace(",", "."))
    except ValueError:
        return None
    return number if _is_finite_number(number) else None


def _parse_price_idr(raw: Any, currency_hint: str = "") -> float | None:
    if isinstance(raw, dict):
        hint = _first_text(raw, ("currency", "currencyCode", "mata_uang")) or currency_hint
        inner = _lookup_keys(
            raw,
            ("amount", "value", "price", "price_idr", "priceIdr", "nominal", "raw", "formatted"),
        )
        return _parse_price_idr(inner, hint)
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        number = float(raw)
        if not _is_finite_number(number) or number <= 0:
            return None
        hint = _strip_text(currency_hint).casefold()
        if hint and hint not in ("idr", "rp", "rupiah"):
            return None
        return number
    text = _strip_text(raw)
    if not text:
        return None
    low = text.casefold()
    has_idr_marker = (
        low.startswith("rp")
        or " rp" in low
        or low.startswith("idr")
        or " idr" in low
        or low.endswith("idr")
        or "rupiah" in low
    )
    foreign_markers = ("$", "usd", "us$", "sgd", "myr", "eur", "€", "£", "jpy", "¥")
    if not has_idr_marker and any(marker in low for marker in foreign_markers):
        return None
    hint = _strip_text(currency_hint).casefold()
    if hint and hint not in ("idr", "rp", "rupiah") and not has_idr_marker:
        return None
    try:
        from kuon_agent.tools import parse_amount  # lazy import: hindari impor melingkar
    except Exception:
        return None
    candidate = text if has_idr_marker else "Rp " + text
    try:
        value, unit = parse_amount(candidate)
    except Exception:
        return None
    if value is None or not _is_finite_number(value) or value <= 0:
        return None
    if unit not in ("IDR", None):
        return None
    return float(value)


def _prices_in_text(text: Any) -> list[float]:
    raw = _collapse(text)
    if not raw:
        return []
    tokens = raw.replace("\u00a0", " ").split()
    prices: list[float] = []
    index = 0
    punctuation = "()[]{}.,;:!?\"'"
    while index < len(tokens):
        token = tokens[index].strip(punctuation)
        low = token.casefold()
        if low in ("rp", "rp.", "idr") and index + 1 < len(tokens):
            next_token = tokens[index + 1].strip(punctuation)
            value = _parse_price_idr(token + " " + next_token)
            if value is not None:
                prices.append(value)
            index += 2
            continue
        if "rp" in low or "idr" in low:
            value = _parse_price_idr(token)
            if value is not None:
                prices.append(value)
        index += 1
    return prices


def _extract_rating(item: Any) -> float | None:
    raw = _lookup_keys(
        item,
        (
            "rating",
            "averageRating",
            "average_rating",
            "ratingValue",
            "rating_average",
            "stars",
            "score",
            "reviewRating",
            "review_rating",
        ),
    )
    value = _parse_float(raw)
    if value is None or value <= 0 or value > 5.0:
        return None
    return round(value, 2)


def _extract_item_price(item: Any) -> float | None:
    if not isinstance(item, dict):
        return None
    currency_hint = _first_text(item, ("currency", "currencyCode", "mata_uang"))
    raw_price = _lookup_keys(
        item,
        (
            "price",
            "price_idr",
            "priceIdr",
            "priceIDR",
            "harga",
            "harga_idr",
            "hargaIdr",
            "price_text",
            "priceText",
            "amount_idr",
            "amountIdr",
            "cost_idr",
            "costIdr",
            "startingPrice",
            "starting_price",
        ),
    )
    value = _parse_price_idr(raw_price, currency_hint)
    if value is not None:
        return round(value, 2)
    text = _first_text(
        item,
        (
            "priceRange",
            "price_range",
            "snippet",
            "description",
            "text",
            "content",
            "summary",
            "title",
            "name",
        ),
    )
    detected = _prices_in_text(text)
    if detected:
        return round(detected[0], 2)
    return None


_TITLE_KEYS = (
    "title",
    "name",
    "headline",
    "place_name",
    "placeName",
    "business_name",
    "businessName",
    "company",
    "source",
)
_URL_KEYS = (
    "url",
    "link",
    "href",
    "source_url",
    "sourceUrl",
    "permalink",
    "website",
    "place_url",
    "placeUrl",
    "maps_url",
    "mapsUrl",
    "review_url",
    "reviewUrl",
)
_TEXT_KEYS = (
    "snippet",
    "description",
    "summary",
    "text",
    "content",
    "excerpt",
    "review_text",
    "reviewText",
    "review",
    "comment",
    "body",
    "highlights",
    "notes",
    "address",
)
_AUTHOR_KEYS = (
    "author",
    "reviewer",
    "user",
    "userName",
    "username",
    "review_author",
    "reviewAuthor",
    "name",
)
_DATE_KEYS = (
    "date",
    "publishedDate",
    "published_date",
    "publishedAt",
    "publish_time",
    "time",
    "review_date",
    "reviewDate",
)
_REVIEW_COUNT_KEYS = (
    "reviewCount",
    "review_count",
    "reviews_count",
    "userRatingCount",
    "user_rating_count",
    "totalReviews",
    "total_reviews",
    "rating_count",
)
_ADDRESS_KEYS = (
    "address",
    "formatted_address",
    "formattedAddress",
    "location",
    "alamat",
)


def _item_to_finding(item: Any) -> dict | None:
    if isinstance(item, str):
        text = _collapse(item)
        if not text:
            return None
        snippet = _truncate(text, 1200)
        return {"title": _truncate(text, 160), "url": "", "snippet": snippet}
    if not isinstance(item, dict):
        return None
    title = _first_text(item, _TITLE_KEYS)
    url = _first_text(item, _URL_KEYS)
    if not url:
        source_obj = _lookup_keys(item, ("source", "origin"))
        if isinstance(source_obj, dict):
            url = _first_text(source_obj, _URL_KEYS)
            if not title:
                title = _first_text(source_obj, _TITLE_KEYS)
    text = _first_text(item, _TEXT_KEYS)
    if not text:
        bits: list[str] = []
        raw_rating = _lookup_keys(item, ("rating", "averageRating", "average_rating", "stars", "score"))
        if raw_rating is not None:
            bits.append(f"Rating: {_collapse(raw_rating)}")
        raw_count = _lookup_keys(item, _REVIEW_COUNT_KEYS)
        if raw_count is not None:
            bits.append(f"Ulasan: {_collapse(raw_count)}")
        raw_price = _lookup_keys(
            item,
            ("price", "price_idr", "priceIdr", "harga", "price_text", "priceText"),
        )
        if raw_price is not None and not isinstance(raw_price, dict):
            bits.append(f"Harga: {_collapse(raw_price)}")
        raw_address = _lookup_keys(item, _ADDRESS_KEYS)
        if raw_address is not None and not isinstance(raw_address, dict):
            bits.append(f"Alamat: {_collapse(raw_address)}")
        raw_date = _lookup_keys(item, _DATE_KEYS)
        if raw_date is not None:
            bits.append(f"Tanggal: {_collapse(raw_date)}")
        raw_author = _lookup_keys(item, _AUTHOR_KEYS)
        if raw_author is not None:
            bits.append(f"Penulis: {_collapse(raw_author)}")
        text = "; ".join(bit for bit in bits if bit and not bit.endswith(": "))
    if not text and title:
        text = title
    author = _first_text(item, _AUTHOR_KEYS)
    if not title and author:
        title = f"Ulasan {author}"
    if not title:
        title = url or (_truncate(text, 160) if text else "Hasil riset")
    if not text:
        return None
    finding: dict[str, Any] = {
        "title": _truncate(title, 300) or "Hasil riset",
        "url": _truncate(url, 1000),
        "snippet": _truncate(text, 1200),
    }
    price = _extract_item_price(item)
    if price is not None:
        finding["price_idr"] = price
    rating = _extract_rating(item)
    if rating is not None:
        finding["rating"] = rating
    if author and author.casefold() != finding["title"].casefold():
        finding["author"] = _truncate(author, 200)
    date = _first_text(item, _DATE_KEYS)
    if date:
        finding["date"] = _truncate(date, 100)
    review_count = _parse_float(_lookup_keys(item, _REVIEW_COUNT_KEYS))
    if review_count is not None and review_count >= 0:
        finding["review_count"] = int(review_count)
    address = _first_text(item, _ADDRESS_KEYS)
    if address:
        finding["address"] = _truncate(address, 300)
    return finding


def _findings_and_sources(items: list[Any], limit: int) -> tuple[list[dict], list[Source]]:
    findings: list[dict] = []
    sources: list[Source] = []
    seen: set[tuple[str, str, str]] = set()
    for item in items[: max(0, limit)]:
        finding = _item_to_finding(item)
        if finding is None:
            continue
        key = (finding.get("url", ""), finding.get("title", ""), finding.get("snippet", ""))
        if key in seen:
            continue
        seen.add(key)
        findings.append(finding)
        sources.append(
            Source(
                title=finding.get("title") or "Hasil riset",
                url=finding.get("url") or "",
                text=finding.get("snippet") or finding.get("title") or "",
            )
        )
    return findings, sources


_RESULT_CONTAINER_KEYS = (
    "results",
    "items",
    "listings",
    "places",
    "reviews",
    "news",
    "organic",
    "hits",
    "records",
    "entries",
    "sources",
    "documents",
    "data",
    "result",
    "output",
    "payload",
    "response",
    "searchResults",
    "webResults",
)


def _extract_items(payload: Any, _depth: int = 0) -> list[Any]:
    if _depth > 6:
        return []
    if isinstance(payload, list):
        return [
            item for item in payload
            if isinstance(item, dict) or (isinstance(item, str) and item.strip())
        ]
    if not isinstance(payload, dict):
        return []
    for key in _RESULT_CONTAINER_KEYS:
        value = _lookup_keys(payload, (key,))
        if isinstance(value, list):
            found = [
                item for item in value
                if isinstance(item, dict) or (isinstance(item, str) and item.strip())
            ]
            if found:
                return found
    for key in _RESULT_CONTAINER_KEYS:
        value = _lookup_keys(payload, (key,))
        if isinstance(value, dict):
            found = _extract_items(value, _depth + 1)
            if found:
                return found
    for value in payload.values():
        if isinstance(value, (dict, list)):
            found = _extract_items(value, _depth + 1)
            if found:
                return found
    return []


def _extract_charged_idr(payload: Any) -> float | None:
    if not isinstance(payload, dict):
        return None
    keys = (
        "chargedIdr",
        "charged_idr",
        "costIdr",
        "cost_idr",
        "chargeIdr",
        "charge_idr",
        "billedIdr",
        "billed_idr",
        "priceIdr",
        "price_idr",
    )
    containers = [payload]
    for container_key in ("billing", "usage", "cost", "meta", "data", "result"):
        value = _lookup_keys(payload, (container_key,))
        if isinstance(value, dict):
            containers.append(value)
    for container in containers:
        raw = _lookup_keys(container, keys)
        value = _parse_float(raw)
        if value is not None:
            return max(0.0, value)
    return None


def _extract_route_target(payload: Any) -> tuple[str, str]:
    if not isinstance(payload, dict):
        return "", ""
    selected = _lookup_keys(payload, ("selected", "endpoint", "route", "chosen", "match"))
    data = _lookup_keys(payload, ("data", "result"))
    containers: list[dict] = []
    if isinstance(selected, dict):
        containers.append(selected)
    if isinstance(data, dict):
        nested = _lookup_keys(data, ("selected", "endpoint", "route", "chosen", "match"))
        if isinstance(nested, dict):
            containers.append(nested)
        containers.append(data)
    containers.append(payload)
    endpoint_id = ""
    for container in containers:
        raw = _lookup_keys(
            container,
            ("id", "endpointId", "endpoint_id", "slug", "name", "endpoint"),
        )
        if isinstance(raw, (dict, list)):
            continue
        value = _collapse(raw)
        if value:
            endpoint_id = value
            break
    ticket = ""
    for container in containers:
        raw = _lookup_keys(
            container,
            ("ticket", "quoteTicket", "queryTicket", "ticketId", "ticket_id"),
        )
        if isinstance(raw, (dict, list)):
            continue
        value = _collapse(raw)
        if value:
            ticket = value
            break
    return endpoint_id, ticket


def _clean_structured(value: Any, _depth: int = 0) -> Any:
    if _depth > 4:
        return None
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value if _is_finite_number(value) else None
    if isinstance(value, str):
        return _truncate(value, 600)
    if isinstance(value, list):
        cleaned = []
        for item in value[:20]:
            item_clean = _clean_structured(item, _depth + 1)
            if item_clean is not None:
                cleaned.append(item_clean)
        return cleaned
    if isinstance(value, dict):
        cleaned_dict: dict[str, Any] = {}
        for index, (key, item_value) in enumerate(value.items()):
            if index >= 25:
                break
            item_clean = _clean_structured(item_value, _depth + 1)
            if item_clean is not None:
                cleaned_dict[str(key)] = item_clean
        return cleaned_dict
    return None


def _extract_profile(payload: Any) -> dict:
    if not isinstance(payload, dict):
        return {}
    containers = [payload]
    data = _lookup_keys(payload, ("data", "result"))
    if isinstance(data, dict):
        containers.append(data)
    keys = (
        "profile",
        "company_profile",
        "companyProfile",
        "issuer",
        "issuer_profile",
        "issuerProfile",
        "idx_profile",
        "idxProfile",
        "emiten",
        "company",
    )
    for container in containers:
        raw = _lookup_keys(container, keys)
        if isinstance(raw, dict) and raw:
            cleaned = _clean_structured(raw)
            if isinstance(cleaned, dict) and cleaned:
                return cleaned
    return {}


def _extract_group(payload: Any) -> Any:
    if not isinstance(payload, dict):
        return None
    containers = [payload]
    data = _lookup_keys(payload, ("data", "result"))
    if isinstance(data, dict):
        containers.append(data)
    keys = (
        "group",
        "group_usaha",
        "groupUsaha",
        "holding",
        "subsidiaries",
        "anak_perusahaan",
        "related_tickers",
        "relatedTickers",
    )
    for container in containers:
        raw = _lookup_keys(container, keys)
        if raw is not None:
            cleaned = _clean_structured(raw)
            if cleaned not in (None, "", [], {}):
                return cleaned
    return None


def _extract_top_level_metric(payload: Any, keys: tuple[str, ...]) -> float | None:
    if not isinstance(payload, dict):
        return None
    containers = [payload]
    for container_key in ("place", "business", "data", "result", "profile", "summary"):
        value = _lookup_keys(payload, (container_key,))
        if isinstance(value, dict):
            containers.append(value)
    for container in containers:
        raw = _lookup_keys(container, keys)
        value = _parse_float(raw)
        if value is not None:
            return value
    return None


def _sentiment_from_ratings(ratings: list[float]) -> str:
    if not ratings:
        return "unknown"
    average = sum(ratings) / len(ratings)
    if average >= 4.0:
        return "positive"
    if average <= 2.5:
        return "negative"
    return "mixed"


def _profile_source(title: str, profile: dict) -> Source | None:
    if not profile:
        return None
    url = _first_text(profile, _URL_KEYS)
    parts = []
    for key, value in profile.items():
        if isinstance(value, (dict, list)):
            continue
        text = _collapse(value)
        if text:
            parts.append(f"{key}: {_truncate(text, 200)}")
    if not parts:
        return None
    return Source(title=title, url=url, text=_truncate("; ".join(parts), 1200))


def _format_idr(value: float | None) -> str:
    if value is None:
        return "-"
    if abs(value - round(value)) < 1e-9:
        return f"Rp{int(round(value)):,}"
    return f"Rp{value:,.2f}"


def _clamp_limit(limit: Any, default: int, maximum: int) -> int:
    try:
        value = int(limit)
    except (TypeError, ValueError):
        value = default
    return max(1, min(value, maximum))


class PanggilResearchClient:
    """Klien alat riset bisnis read-only Panggil.net untuk Kuon 1."""

    def __init__(
        self,
        config: PanggilToolConfig | None = None,
        http_fn: Callable[[str, str, dict, Any, float], Any] | None = None,
        clock_fn: Callable[[], float] | None = None,
    ) -> None:
        self.config = config if config is not None else PanggilToolConfig.from_env()
        self._http_fn = http_fn if http_fn is not None else _default_http_fn
        self._clock = clock_fn if clock_fn is not None else time.time
        self._lock = threading.Lock()
        self._spent_today_idr = 0.0
        self._spent_date = self._today_key()
        self._cache = _CacheStore(getattr(self.config, "cache_db_path", ""))

    def _today_key(self) -> str:
        return time.strftime("%Y-%m-%d", time.gmtime(self._clock() + WIB_OFFSET_SECONDS))

    def _roll_day_locked(self) -> None:
        today = self._today_key()
        if today != self._spent_date:
            self._spent_date = today
            self._spent_today_idr = 0.0

    @property
    def spent_today_idr(self) -> float:
        with self._lock:
            self._roll_day_locked()
            return float(self._spent_today_idr)

    def _config_error(self) -> dict | None:
        config = self.config
        if not is_valid_api_key(getattr(config, "api_key", "")):
            return _error_result("panggil_not_configured")
        if not _valid_base_url(getattr(config, "base_url", "")):
            return _error_result("panggil_not_configured")
        max_charge = getattr(config, "max_charge_idr", 0.0)
        daily_budget = getattr(config, "daily_budget_idr", 0.0)
        if (
            not _is_finite_number(max_charge)
            or not _is_finite_number(daily_budget)
            or float(max_charge) <= 0
            or float(daily_budget) < 0
        ):
            return _error_result("panggil_invalid_config")
        return None

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {_strip_text(self.config.api_key)}",
            "Accept": "application/json",
            "Content-Type": "application/json",
            "User-Agent": USER_AGENT,
            "X-Max-Charge-Idr": _format_idr_header(self.config.max_charge_idr),
        }

    def _http_json(self, url: str, body: dict) -> tuple[int, Any]:
        headers = self._headers()
        try:
            response = self._http_fn(
                "POST",
                url,
                headers,
                body,
                REQUEST_TIMEOUT_SECONDS,
            )
        except Exception as exc:
            raise _PanggilFailure(_transport_error_code(exc)) from None
        if isinstance(response, tuple) and len(response) == 2:
            status, payload = response
        elif isinstance(response, list) and len(response) == 2:
            status, payload = response
        elif isinstance(response, (dict, list)):
            status, payload = 200, response
        else:
            raise _PanggilFailure("panggil_bad_response")
        try:
            status_code = int(status)
        except (TypeError, ValueError):
            raise _PanggilFailure("panggil_bad_response") from None
        if status_code < 200 or status_code >= 300:
            raise _PanggilFailure(_map_status(status_code))
        payload_error = _payload_error_code(payload)
        if payload_error:
            raise _PanggilFailure(payload_error)
        return status_code, payload

    def _reserve_budget(self) -> tuple[bool, float, dict | None]:
        with self._lock:
            self._roll_day_locked()
            cap = float(self.config.max_charge_idr)
            budget = float(self.config.daily_budget_idr)
            if self._spent_today_idr + cap > budget:
                return False, 0.0, _error_result(
                    "daily_budget_exceeded",
                    data={
                        "spent_today_idr": round(float(self._spent_today_idr), 2),
                        "max_charge_idr": round(cap, 2),
                        "daily_budget_idr": round(budget, 2),
                    },
                )
            self._spent_today_idr += cap
            return True, cap, None

    def _settle_budget(self, reserved: float, charged: float | None) -> None:
        with self._lock:
            self._roll_day_locked()
            self._spent_today_idr = max(0.0, self._spent_today_idr - reserved)
            if charged is not None:
                self._spent_today_idr += max(0.0, float(charged))

    def _run_tool(
        self,
        tool_name: str,
        params: dict,
        query: str,
        input_data: dict,
        formatter: Callable[[Any, Any], tuple[str, dict, list[Source]]],
    ) -> dict:
        config_error = self._config_error()
        if config_error is not None:
            return config_error

        cache_key = _cache_key(tool_name, params)
        now = float(self._clock())
        ttl = float(getattr(self.config, "cache_ttl_seconds", DEFAULT_CACHE_TTL_SECONDS))
        cached = self._cache.get(cache_key, now, ttl)
        if cached is not None:
            restored = _result_from_cache_json(cached)
            if restored is not None:
                return restored

        allowed, reserved, budget_error = self._reserve_budget()
        if not allowed:
            return budget_error or _error_result("daily_budget_exceeded")
        charged: float | None = None
        call_succeeded = False
        try:
            base = _valid_base_url(self.config.base_url)
            if not base:
                raise _PanggilFailure("panggil_not_configured")
            cap = float(self.config.max_charge_idr)
            route_body = {
                "q": _truncate(query, 256),
                "input": input_data,
                "maxChargeIdr": cap,
            }
            _, route_payload = self._http_json(f"{base}/v1/route", route_body)
            endpoint_id, ticket = _extract_route_target(route_payload)
            call_body: dict[str, Any] = {
                "q": _truncate(query, 256),
                "input": input_data,
                "maxChargeIdr": cap,
            }
            if endpoint_id:
                call_body["id"] = endpoint_id
            if ticket:
                call_body["ticket"] = ticket
            _, call_payload = self._http_json(f"{base}/v1/call", call_body)
            call_succeeded = True
            actual = _extract_charged_idr(call_payload)
            charged = actual if actual is not None else cap
            summary, data, sources = formatter(call_payload, route_payload)
            result = {
                "ok": True,
                "cached": False,
                "charged_idr": float(charged),
                "summary": str(summary or ""),
                "data": data if isinstance(data, dict) else {},
                "sources": list(sources or []),
            }
            self._settle_budget(reserved, charged)
            try:
                payload_json = _result_to_cache_json(result["summary"], result["data"], result["sources"])
                self._cache.set(cache_key, float(self._clock()), payload_json)
            except Exception:
                pass
            return result
        except _PanggilFailure as failure:
            self._settle_budget(reserved, reserved if call_succeeded else None)
            return _error_result(failure.code)
        except Exception:
            self._settle_budget(reserved, reserved if call_succeeded else None)
            return _error_result("panggil_bad_response" if call_succeeded else "research_tool_failed")

    # ------------------------------------------------------------------ tools
    def check_market_price(self, item: str, region: str = "Indonesia", limit: int = 5) -> dict:
        """Riset harga pasar pembanding untuk produk/jasa di suatu wilayah."""
        clean_item = _collapse(item)
        if not clean_item:
            return _error_result("invalid_argument", summary="Parameter 'item' wajib diisi.")
        clean_region = _collapse(region) or "Indonesia"
        clean_limit = _clamp_limit(limit, 5, 25)
        params = {"item": clean_item, "region": clean_region, "limit": clean_limit}
        query = f"{clean_item} harga pasar {clean_region}"
        input_data = {"item": clean_item, "region": clean_region, "limit": clean_limit}

        def formatter(call_payload: Any, route_payload: Any) -> tuple[str, dict, list[Source]]:
            items = _extract_items(call_payload)
            if not items:
                items = _extract_items(route_payload)
            findings, sources = _findings_and_sources(items, clean_limit)
            listings: list[dict[str, Any]] = []
            prices: list[float] = []
            for finding in findings:
                listing = {
                    "title": finding.get("title", ""),
                    "url": finding.get("url", ""),
                    "snippet": finding.get("snippet", ""),
                }
                price = finding.get("price_idr")
                if price is not None:
                    price_value = round(float(price), 2)
                    listing["price_idr"] = price_value
                    prices.append(price_value)
                if finding.get("address"):
                    listing["address"] = finding["address"]
                listings.append(listing)
            sample_count = len(prices)
            min_idr = round(min(prices), 2) if prices else None
            median_idr = round(float(statistics.median(prices)), 2) if prices else None
            max_idr = round(max(prices), 2) if prices else None
            data = {
                "item": clean_item,
                "region": clean_region,
                "limit": clean_limit,
                "sample_count": sample_count,
                "min_idr": min_idr,
                "median_idr": median_idr,
                "max_idr": max_idr,
                "listings": listings,
            }
            if sample_count:
                summary = (
                    f"Harga pasar {clean_item} di {clean_region}: {sample_count} sampel, "
                    f"terendah {_format_idr(min_idr)}, median {_format_idr(median_idr)}, "
                    f"tertinggi {_format_idr(max_idr)}."
                )
            else:
                summary = (
                    f"Tidak ada harga terdeteksi untuk {clean_item} di {clean_region} "
                    f"dari {len(sources)} sumber."
                )
            return summary, data, sources

        return self._run_tool("check_market_price", params, query, input_data, formatter)

    def check_vendor_reputation(self, vendor_name: str, ticker: str = "") -> dict:
        """Cek berita dan ulasan publik vendor, plus profil emiten IDX bila ticker diisi."""
        clean_vendor = _collapse(vendor_name)
        if not clean_vendor:
            return _error_result("invalid_argument", summary="Parameter 'vendor_name' wajib diisi.")
        clean_ticker = _collapse(ticker).upper()
        params = {"vendor_name": clean_vendor, "ticker": clean_ticker}
        query_parts = [clean_vendor, "reputasi berita ulasan publik"]
        if clean_ticker:
            query_parts.extend(["profil emiten IDX", clean_ticker])
        query = " ".join(query_parts)
        input_data = {"vendor_name": clean_vendor, "ticker": clean_ticker}

        def formatter(call_payload: Any, route_payload: Any) -> tuple[str, dict, list[Source]]:
            items = _extract_items(call_payload)
            if not items:
                items = _extract_items(route_payload)
            findings, sources = _findings_and_sources(items, 10)
            ratings = [finding["rating"] for finding in findings if "rating" in finding]
            profile = _extract_profile(call_payload) if clean_ticker else {}
            if clean_ticker and profile:
                profile_src = _profile_source(f"Profil emiten {clean_ticker}", profile)
                if profile_src is not None:
                    sources.append(profile_src)
            data = {
                "vendor": clean_vendor,
                "ticker": clean_ticker or None,
                "findings": findings,
                "finding_count": len(findings),
                "ratings": ratings,
                "sentiment": _sentiment_from_ratings(ratings),
                "idx_profile": profile or None,
            }
            summary_bits = [f"Reputasi {clean_vendor}: {len(findings)} sumber publik ditemukan"]
            if clean_ticker and profile:
                summary_bits.append(f"profil emiten {clean_ticker} tersedia")
            if ratings:
                summary_bits.append(
                    f"rata-rata rating {round(sum(ratings) / len(ratings), 2):.2f}/5"
                )
            summary = "; ".join(summary_bits) + "."
            return summary, data, sources

        return self._run_tool("check_vendor_reputation", params, query, input_data, formatter)

    def check_branch_reviews(self, place_query: str, limit: int = 10) -> dict:
        """Cek rating dan ringkasan ulasan publik cabang Google Maps."""
        clean_place = _collapse(place_query)
        if not clean_place:
            return _error_result("invalid_argument", summary="Parameter 'place_query' wajib diisi.")
        clean_limit = _clamp_limit(limit, 10, 50)
        params = {"place_query": clean_place, "limit": clean_limit}
        query = f"{clean_place} rating ulasan cabang Google Maps"
        input_data = {"place_query": clean_place, "limit": clean_limit}

        def formatter(call_payload: Any, route_payload: Any) -> tuple[str, dict, list[Source]]:
            items = _extract_items(call_payload)
            if not items:
                items = _extract_items(route_payload)
            findings, sources = _findings_and_sources(items, clean_limit)
            reviews: list[dict[str, Any]] = []
            for finding in findings:
                review = {
                    "title": finding.get("title", ""),
                    "author": finding.get("author", ""),
                    "rating": finding.get("rating"),
                    "text": finding.get("snippet", ""),
                    "url": finding.get("url", ""),
                }
                if finding.get("date"):
                    review["date"] = finding["date"]
                if finding.get("review_count") is not None:
                    review["review_count"] = finding["review_count"]
                reviews.append(review)
            top_rating = _extract_top_level_metric(
                call_payload,
                (
                    "rating",
                    "averageRating",
                    "average_rating",
                    "placeRating",
                    "ratingValue",
                ),
            )
            if top_rating is not None and (top_rating <= 0 or top_rating > 5.0):
                top_rating = None
            review_count_raw = _extract_top_level_metric(
                call_payload,
                (
                    "reviewCount",
                    "review_count",
                    "reviews_count",
                    "userRatingCount",
                    "user_rating_count",
                    "totalReviews",
                    "total_reviews",
                ),
            )
            sample_ratings = [finding["rating"] for finding in findings if "rating" in finding]
            sample_average = (
                round(sum(sample_ratings) / len(sample_ratings), 2)
                if sample_ratings
                else None
            )
            average_rating = round(top_rating, 2) if top_rating is not None else sample_average
            if review_count_raw is not None and review_count_raw >= 0:
                review_count = int(review_count_raw)
            elif reviews:
                review_count = len(reviews)
            else:
                review_count = 0
            rating_summary = {
                "rating": average_rating,
                "review_count": review_count,
                "sample_count": len(reviews),
                "sample_average_rating": sample_average,
                "sentiment": _sentiment_from_ratings(sample_ratings),
            }
            data = {
                "place_query": clean_place,
                "limit": clean_limit,
                "rating": average_rating,
                "review_count": review_count,
                "reviews": reviews,
                "rating_summary": rating_summary,
            }
            if average_rating is not None:
                summary = (
                    f"{clean_place}: rating {average_rating:.2f}/5 dari {review_count} ulasan "
                    f"({len(reviews)} sampel ulasan)."
                )
            else:
                summary = (
                    f"{clean_place}: {len(reviews)} ulasan ditemukan; rating belum tersedia."
                )
            return summary, data, sources

        return self._run_tool("check_branch_reviews", params, query, input_data, formatter)

    def brief_company_prospect(self, company: str, domain: str = "", ticker: str = "") -> dict:
        """Briefing singkat pra-meeting: situs/berita publik dan opsional grup usaha IDX."""
        clean_company = _collapse(company)
        if not clean_company:
            return _error_result("invalid_argument", summary="Parameter 'company' wajib diisi.")
        clean_domain = _collapse(domain).casefold()
        clean_ticker = _collapse(ticker).upper()
        params = {"company": clean_company, "domain": clean_domain, "ticker": clean_ticker}
        query_parts = [clean_company, "profil perusahaan berita situs resmi"]
        if clean_domain:
            query_parts.append(clean_domain)
        if clean_ticker:
            query_parts.extend(["emiten IDX", clean_ticker, "grup usaha"])
        query = " ".join(query_parts)
        input_data = {
            "company": clean_company,
            "domain": clean_domain,
            "ticker": clean_ticker,
        }

        def formatter(call_payload: Any, route_payload: Any) -> tuple[str, dict, list[Source]]:
            items = _extract_items(call_payload)
            if not items:
                items = _extract_items(route_payload)
            findings, sources = _findings_and_sources(items, 8)
            profile = _extract_profile(call_payload)
            group = _extract_group(call_payload) if clean_ticker else None
            if clean_ticker and profile:
                profile_src = _profile_source(f"Profil emiten {clean_ticker}", profile)
                if profile_src is not None:
                    sources.append(profile_src)
            highlights = [
                {
                    "title": finding.get("title", ""),
                    "url": finding.get("url", ""),
                    "snippet": finding.get("snippet", ""),
                }
                for finding in findings
            ]
            data = {
                "company": clean_company,
                "domain": clean_domain or None,
                "ticker": clean_ticker or None,
                "highlights": highlights,
                "finding_count": len(highlights),
                "profile": profile or None,
                "idx_profile": profile or None,
                "idx_group": group,
            }
            summary_parts = [
                f"Briefing {clean_company}: {len(highlights)} sumber publik ditemukan"
            ]
            if clean_domain:
                summary_parts.append(f"situs {clean_domain}")
            if clean_ticker and profile:
                summary_parts.append(f"profil emiten {clean_ticker} tersedia")
            if group is not None:
                summary_parts.append("informasi grup usaha IDX tersedia")
            summary = "; ".join(summary_parts) + "."
            return summary, data, sources

        return self._run_tool("brief_company_prospect", params, query, input_data, formatter)


__all__ = [
    "DEFAULT_BASE_URL",
    "DEFAULT_CACHE_TTL_SECONDS",
    "DEFAULT_DAILY_BUDGET_IDR",
    "DEFAULT_MAX_CHARGE_IDR",
    "REQUEST_TIMEOUT_SECONDS",
    "PanggilResearchClient",
    "PanggilToolConfig",
    "is_valid_api_key",
]
