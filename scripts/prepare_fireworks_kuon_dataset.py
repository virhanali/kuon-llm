"""Build a Fireworks-ready chat JSONL pilot dataset for Kuon.

Sources (already in this repo):
- data/kuon11_v2_level2_sft.jsonl: chat rows (identity, abstain, business ID/EN).
- data/kuon11-nemo3-distill/sft_train.jsonl: single-turn user/assistant pairs.

Output: data/fireworks-kuon/train.jsonl + eval.jsonl (chat messages only).
No secrets, no network. Deterministic (seed 42).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEFAULT_LEVEL2 = REPO / "data/kuon11_v2_level2_sft.jsonl"
DEFAULT_NEMO = REPO / "data/kuon11-nemo3-distill/sft_train.jsonl"
DEFAULT_OUT_DIR = REPO / "data/fireworks-kuon"

KUON_SYSTEM = (
    "You are Kuon 1.1, an AI assistant built by Kuon Studio. "
    "Respond clearly and accurately in the user's language (Indonesian or English). "
    "Do not invent numbers or facts that are not in the conversation."
)

ALLOWED_ROLES = {"system", "user", "assistant"}


def _clean_content(value: object) -> str:
    return value.strip() if isinstance(value, str) else ""


def normalize_messages(raw_messages: object) -> list[dict[str, str]] | None:
    """Keep only role/content, require a final non-empty assistant turn."""
    if not isinstance(raw_messages, list) or not raw_messages:
        return None
    cleaned: list[dict[str, str]] = []
    for msg in raw_messages:
        if not isinstance(msg, dict):
            return None
        role = msg.get("role")
        content = _clean_content(msg.get("content"))
        if role not in ALLOWED_ROLES or not content:
            return None
        cleaned.append({"role": role, "content": content})
    if cleaned[-1]["role"] != "assistant":
        return None
    # At most one leading system message.
    if any(m["role"] == "system" for m in cleaned[1:]):
        return None
    return cleaned


def load_level2_rows(path: Path) -> list[dict]:
    rows: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        messages = normalize_messages(obj.get("messages"))
        if messages:
            rows.append({"messages": messages})
    return rows


def load_nemo_rows(path: Path, limit: int, seed: int) -> list[dict]:
    by_lang: dict[str, list[dict]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        user = _clean_content(obj.get("user"))
        assistant = _clean_content(obj.get("assistant"))
        if not user or not (10 <= len(assistant) <= 2500):
            continue
        lang = obj.get("language") if obj.get("language") in ("id", "en") else "other"
        by_lang.setdefault(lang, []).append(
            {
                "messages": [
                    {"role": "system", "content": KUON_SYSTEM},
                    {"role": "user", "content": user},
                    {"role": "assistant", "content": assistant},
                ]
            }
        )
    rng = random.Random(seed)
    for group in by_lang.values():
        rng.shuffle(group)
    picked: list[dict] = []
    if limit > 0 and by_lang:
        per_lang = max(1, limit // len(by_lang))
        for group in by_lang.values():
            picked.extend(group[:per_lang])
        rng.shuffle(picked)
        picked = picked[:limit]
    return picked


def _first_user_text(row: dict) -> str:
    for msg in row["messages"]:
        if msg["role"] == "user":
            return msg["content"]
    return ""


def build_dataset(
    level2_path: Path,
    nemo_path: Path,
    *,
    nemo_limit: int = 600,
    eval_fraction: float = 0.15,
    seed: int = 42,
) -> tuple[list[dict], list[dict], dict]:
    pool: list[dict] = []
    seen: set[str] = set()
    stats = {"level2_pool": 0, "nemo_pool": 0, "duplicates_dropped": 0}
    for source_rows, key in (
        (load_level2_rows(level2_path), "level2_pool"),
        (load_nemo_rows(nemo_path, nemo_limit, seed), "nemo_pool"),
    ):
        stats[key] = len(source_rows)
        for row in source_rows:
            dedup_key = _first_user_text(row)
            if not dedup_key or dedup_key in seen:
                stats["duplicates_dropped"] += 1
                continue
            seen.add(dedup_key)
            pool.append(row)

    rng = random.Random(seed)
    rng.shuffle(pool)
    n_eval = int(len(pool) * eval_fraction)
    eval_rows = pool[:n_eval]
    train_rows = pool[n_eval:]
    stats.update({"pool": len(pool), "train": len(train_rows), "eval": len(eval_rows)})
    return train_rows, eval_rows, stats


def write_jsonl(rows: list[dict], path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    path.write_text(text, encoding="utf-8")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--level2", type=Path, default=DEFAULT_LEVEL2)
    parser.add_argument("--nemo", type=Path, default=DEFAULT_NEMO)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--nemo-limit", type=int, default=600)
    parser.add_argument("--eval-fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_rows, eval_rows, stats = build_dataset(
        args.level2,
        args.nemo,
        nemo_limit=args.nemo_limit,
        eval_fraction=args.eval_fraction,
        seed=args.seed,
    )
    train_path = args.out_dir / "train.jsonl"
    eval_path = args.out_dir / "eval.jsonl"
    stats["train_sha256"] = write_jsonl(train_rows, train_path)
    stats["eval_sha256"] = write_jsonl(eval_rows, eval_path)
    print(json.dumps(stats, indent=2))
    print(f"train: {train_path}")
    print(f"eval:  {eval_path}")


if __name__ == "__main__":
    main()
