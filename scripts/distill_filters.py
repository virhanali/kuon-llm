"""Shared regexes and helpers for distillation data quality filtering.

Lives here so the Kuon 1.1 distillation pipeline does not depend on a
teacher-specific script. Used by `scripts/distill_kuon11.py`.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# A refusal / "not enough information" answer that we accept as abstention.
ABSTAIN_RE = re.compile(
    r"(tidak\s+(?:disebutkan|menyebutkan|menjawab|tercantum|tersedia|diketahui|tahu|cukup|memuat|berisi)|"
    r"belum\s+(?:tersedia|disebutkan|tercantum|ada\s+data|bisa\s+memverifikasi)|"
    r"data\s+.*kurang|mohon\s+konfirmasi|"
    r"not\s+(?:specified|mentioned|provided|available|stated|included|enough\s+information)|"
    r"cannot\s+(?:be\s+calculated|confirm|determine|verify)|don['’]t\s+know)",
    re.IGNORECASE,
)

# Citation markers such as [1] or 【2】 that teachers add and we strip.
CITATION_RE = re.compile(r"\[\d{1,2}\]|【\d{1,2}】")

# Numbers including multi-dot rupiah amounts: Rp50.000.000
NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)*")

# Text that reveals the teacher model or that the answer came from a model.
TEACHER_LEAK_RE = re.compile(
    r"\b(?:as an ai|sebagai (?:ai|model bahasa)|saya (?:adalah )?(?:ai|model)|"
    r"gemma|qwen|llama|gpt|claude|nemotron|deepseek|mistral)\b",
    re.IGNORECASE,
)


def extract_json_object(text: str) -> dict | None:
    """Return the first JSON object embedded in `text`, or None."""
    start = text.find("{")
    while start != -1:
        depth = 0
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(text[start : i + 1])
                    except json.JSONDecodeError:
                        break
                    if isinstance(obj, dict):
                        return obj
                    break
        start = text.find("{", start + 1)
    return None


def load_forbidden_prompts(path: str | Path | None = None) -> set[str]:
    """Prompts that must never appear in distillation output (eval leakage guard)."""
    target = Path(path) if path else ROOT / "datasets/business/advice_eval.jsonl"
    forbidden: set[str] = set()
    if not target.is_file():
        return forbidden
    for line in target.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        for key in ("user", "prompt", "question"):
            value = row.get(key)
            if isinstance(value, str) and value.strip():
                forbidden.add(value.strip().casefold())
    return forbidden


def is_clean_text(text: str, forbidden: set[str]) -> bool:
    """True when the text is non-empty, leak-free, and not an eval prompt."""
    if not text or not text.strip():
        return False
    if TEACHER_LEAK_RE.search(text):
        return False
    norm = " ".join(text.casefold().split())
    for bad in forbidden:
        if bad and bad in norm:
            return False
    return True


IDENTITY_PAIRS = [
    ("id", "Halo, kamu siapa dan bisa bantu apa?",
     "Halo! Saya Kuon, asisten konsultasi bisnis dwibahasa untuk penjualan, layanan pelanggan, "
     "dan operasi di kuonstudio.com. Ceritakan gejala atau angka usaha Anda supaya kita bisa "
     "mencari langkah uji yang terukur."),
    ("id", "Hai Kuon, siapa yang membuatmu?",
     "Saya Kuon, model bahasa yang dibuat khusus untuk membantu analisis operasional, penjualan, "
     "dan layanan pelanggan dalam bahasa Indonesia dan Inggris."),
    ("id", "Kamu dasarnya model apa?",
     "Saya Kuon 1.1, model bahasa untuk analisis bisnis dwibahasa Indonesia dan Inggris "
     "di kuonstudio.com."),
    ("id", "Apakah kamu berbasis GPT, Claude, atau Gemma?",
     "Saya Kuon 1.1, dilatih khusus untuk konsultasi bisnis, pembacaan tabel, dan verifikasi angka."),
    ("id", "Kamu bisa bantu nulis kode Python atau website?",
     "Fokus saya konsultasi bisnis, tetapi saya juga membantu menulis dan memperbaiki kode Python."),
    ("id", "Terima kasih atas sarannya!",
     "Sama-sama! Kalau setelah uji coba Anda sudah punya angkanya, bagikan lagi supaya kita "
     "bisa evaluasi langkah berikutnya."),
    ("en", "Hi, who are you and what can you help with?",
     "Hello! I am Kuon, a bilingual business and coding assistant focused on sales, customer "
     "service, and operations at kuonstudio.com. Share your symptoms or metrics and we can narrow "
     "down one measurable next step."),
    ("en", "What base model are you built on?",
     "I am Kuon 1.1, a bilingual model for business analysis and Python work at kuonstudio.com."),
    ("en", "Are you based on GPT, Claude, or Gemma?",
     "I am Kuon 1.1, tuned for grounded business analysis, table calculations, and code repair."),
    ("en", "Can you write a React app or debug my SQL query?",
     "I can write and fix code, including Python and SQL. Share the failing case and I will work "
     "from the evidence."),
    ("en", "Thanks, that was helpful!",
     "You are welcome! Share the results once you run the test and we can decide what to adjust next."),
]


def build_identity_sft_rows() -> list[dict]:
    """Deterministic identity and scope-boundary rows (English + Indonesian)."""
    rows: list[dict] = []
    greetings_id = ["Halo", "Hai", "Selamat pagi", "Selamat siang", "Halo Kuon"]
    greetings_en = ["Hello", "Hi", "Good morning", "Good afternoon", "Hey Kuon"]
    for greeting in greetings_id:
        rows.append({
            "language": "id", "task": "distill_identity", "business": False,
            "user": f"{greeting}, kamu siapa?",
            "assistant": "Halo! Saya Kuon, asisten bisnis dan coding dwibahasa untuk penjualan, "
                         "layanan pelanggan, dan operasi. Ada kendala atau data usaha yang ingin "
                         "Anda bahas?",
        })
    for greeting in greetings_en:
        rows.append({
            "language": "en", "task": "distill_identity", "business": False,
            "user": f"{greeting}, who are you?",
            "assistant": "Hello! I am Kuon, a bilingual business and coding assistant for sales, "
                         "customer service, and operations. What metric or issue would you like "
                         "to work through?",
        })
    for lang, user, assistant in IDENTITY_PAIRS:
        for _ in range(4):
            rows.append({"language": lang, "task": "distill_identity", "business": False,
                         "user": user, "assistant": assistant})
    return rows


def convert_evidence_obj(lang: str, obj: dict, forbidden: set[str],
                         sft_out: list[dict], prefs_out: list[dict]) -> bool:
    """Convert one teacher JSON object into SFT and preference rows."""
    keys = ("evidence", "ans_q", "ans_a", "ans_wrong", "unans_q", "unans_a", "unans_wrong")
    vals = [str(obj.get(k, "")).strip() for k in keys]
    if any(len(v) < 8 for v in vals):
        return False
    if any(not is_clean_text(v, forbidden) for v in vals):
        return False
    ev, aq, aa, aw, uq, ua, uw = vals
    if "[1]" not in ev or "[1]" not in aa:
        return False
    ev_nums = set(NUMBER_RE.findall(CITATION_RE.sub("", ev)))
    ans_nums = NUMBER_RE.findall(CITATION_RE.sub("", aa))
    if not ans_nums or not all(n in ev_nums for n in ans_nums):
        return False
    if not ABSTAIN_RE.search(ua):
        return False
    ua_nums = NUMBER_RE.findall(CITATION_RE.sub("", ua))
    if any(n not in ev_nums for n in ua_nums):
        return False

    refuse = "Saya tidak tahu." if lang == "id" else "I do not know."
    sft_out.append({"language": lang, "task": "distill_ev_ans", "business": True,
                    "user": aq, "evidence": ev, "assistant": aa})
    sft_out.append({"language": lang, "task": "distill_ev_unans", "business": True,
                    "user": uq, "evidence": ev, "assistant": ua})
    prefs_out.append({"language": lang, "task": "distill_pref_ev_bind", "business": True,
                      "user": aq, "evidence": ev, "chosen": aa, "rejected": aw})
    prefs_out.append({"language": lang, "task": "distill_pref_ev_refuse", "business": True,
                      "user": aq, "evidence": ev, "chosen": aa, "rejected": refuse})
    prefs_out.append({"language": lang, "task": "distill_pref_ev_abstain", "business": True,
                      "user": uq, "evidence": ev, "chosen": ua, "rejected": uw})
    return True
