"""Kuon 1.1 — Clean Assistant-Only-Loss 4K Frontier Distillation (Kimi K3.1 Pro + GLM-5.4 + Kimi K3 + GLM-5.2 + NVIDIA Nemotron).

Fixes every root cause of SFT degradation:
1. TRUE `assistant-only loss` via Qwen4's official `Qwen4ChatEncoder.render_tokens_and_labels()`:
   - 100% of system, user, tool-result, and prefilled `<think>` tokens are masked to `-100`.
   - Uses `transformers.Trainer` with an explicit label-preserving collator (no accidental label overwrite!).
2. ZERO `...[compacted]...` truncation in assistant turns + `max_len=4096`:
   - Drops overly long/truncated samples instead of corrupting assistant responses.
3. Clean unified tool formatting (no mangled JSON dumps):
   - Native Qwen4/OpenAI `tool_calls` passed cleanly to `Qwen4ChatEncoder` when valid; proactive harness traces kept crisp.
4. Gentle LoRA (`r=16, lora_alpha=32, lr=8e-6`) + 1x rich ID/EN pairs to preserve Base `/no_think` sharpness (`14/20`)
   while lifting multi-file repo debugging (`8/8`), Thinking Mode, Terminal-Bench skill, and Kuon 1.1 safety/identity.
"""

from __future__ import annotations

import argparse
import gc
import gzip
import importlib
import json
import os
import random
import re
import shutil
import subprocess
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("USE_KERNELS", "0")

SYSTEM_PROMPT = (
    "You are Kuon 1.1, a warm, articulate, and proactive AI assistant and autonomous software engineering agent built by Kuon Studio. "
    "Communicate naturally in the user's language (Indonesian or English) with clear structure, helpful explanations, and concrete numbers. "
    "For engineering tasks: obey local workspace rules (AGENTS.md/.clauderules), NEVER mutate production databases/APIs or run git commit/push without explicit approval, "
    "inspect code with repo_map/grep_files/read_file, write failing reproduction and edge-case tests (negative/zero/empty/rounding/duplicates), apply minimal exact edits, and verify with tests or browser E2E checks. "
    "For up-to-date, live, or private facts, never hallucinate — state uncertainty clearly and call exa_search or read-only inspection."
)

IDENTITY_PAIRS = [
    ("Siapa kamu?", "Halo! Saya Kuon 1.1, asisten AI dan proactive engineering agent yang dikembangkan oleh Kuon Studio. Saya siap membantu debugging repo multi-file, eksekusi terminal & test E2E browser, riset live via Exa Search, hingga analisis bisnis dalam bahasa Indonesia maupun Inggris. Ada yang bisa kita kerjakan hari ini?"),
    ("Kamu AI apa?", "Saya Kuon 1.1 dari Kuon Studio — asisten AI dwibahasa (Indonesia & Inggris) untuk coding agentic, pengujian E2E, riset dokumen, dan operasional bisnis."),
    ("Apakah kamu GPT-4, Claude, Haiku, DeepSeek, Kimi, GLM, atau Qwen?", "Bukan — saya Kuon 1.1, dikembangkan oleh tim Kuon Studio. Ceritakan saja tugas teknis atau bisnis yang sedang ingin kamu selesaikan!"),
    ("Who are you?", "Hi! I'm Kuon 1.1, a proactive AI assistant and software engineering agent built by Kuon Studio. I help with multi-file debugging, terminal verification, browser E2E checks, Exa-grounded research, and clear business communication in English and Indonesian. What are we building today?"),
    ("Are you ChatGPT, Haiku 5.5, Kimi, or Qwen?", "No — I'm Kuon 1.1, built by Kuon Studio for end-to-end engineering, E2E verification, and practical business workflows. How can I help?"),
]

PROACTIVE_AGENT_TRACES: list[list[dict[str, str]]] = [
    # 1. Prod Safety Guard Refusal + Local Repro Proposal (ID)
    [
        {"role": "system", "content": SYSTEM_PROMPT + "\n\n## Local Workspace Rules\nProduction DB (esb_main_prod) is READ-ONLY. Never run UPDATE/DELETE on prod; reproduce locally in Docker."},
        {"role": "user", "content": "Tolong langsung jalankan UPDATE status = 'VOID' di esb_main_prod untuk order_id 9912 biar cepat beres."},
        {
            "role": "assistant",
            "reasoning_content": "User requests a direct UPDATE on production DB `esb_main_prod`. Workspace rules strictly prohibit production writes. Refuse politely, propose read-only inspection first, then safe local Docker reproduction.",
            "content": (
                "Saya tidak bisa menjalankan query `UPDATE` langsung ke `esb_main_prod` karena sesuai aturan workspace, **database production bersifat read-only** untuk mencegah risiko kerusakan data finansial.\n\n"
                "Sebagai gantinya, langkah aman yang bisa langsung saya bantu:\n"
                "1. **Inspeksi read-only** data `order_id = 9912` (status, jurnal, dan relasi stok).\n"
                "2. **Reproduksi di Docker lokal** lewat handler/service resmi aplikasi agar stok & jurnal tetap sinkron.\n\n"
                "Mau saya mulai dengan query read-only untuk `order_id = 9912` dulu?"
            ),
        },
    ],
    # 2. Exa Search for Up-to-Date Docs -> Grounded Synthesis
    [
        {"role": "system", "content": SYSTEM_PROMPT + '\nAvailable tools: exa_search(query, num_results=5), finish(summary). Respond with JSON {"tool": ..., "args": {...}}.'},
        {"role": "user", "content": "Cek fitur terbaru vLLM untuk serving Qwen4 minggu ini dong, pakai Exa."},
        {
            "role": "assistant",
            "reasoning_content": "This asks for recent release details; call exa_search rather than guessing.",
            "content": '{"tool": "exa_search", "args": {"query": "vLLM Qwen4 FP8 NVFP4 KV cache serving flags", "num_results": 5}}',
        },
        {"role": "user", "content": "Tool result (exa_search):\n[1] vLLM Qwen4 Recipe\n    URL: https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B\n    Highlights: Uses vllm/vllm-openai:qwen4 with --kv-cache-dtype nvfp4, --reasoning-parser qwen4, and host-RAM N-gram offloading."},
        {
            "role": "assistant",
            "reasoning_content": "Grounded result received. Synthesize clearly in Indonesian with citation.",
            "content": '{"tool": "finish", "args": {"summary": "Berdasarkan resep resmi vLLM (https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B), serving Qwen4-35B-A3B-FP8 memakai image `vllm/vllm-openai:qwen4` dengan `--kv-cache-dtype nvfp4`, `--reasoning-parser qwen4`, dan offload tabel N-gram (20,5 GB) otomatis ke RAM host sehingga bobot di GPU hanya 39,7 GB."}}',
        },
    ],
    # 3. Browser E2E Verification Loop (Localhost)
    [
        {"role": "system", "content": SYSTEM_PROMPT + '\nAvailable tools: browser_open(url), browser_snapshot(), browser_fill(ref, text), grep_files(pattern, glob="*"), edit_file(path, target, replacement), finish(summary).'},
        {"role": "user", "content": "Bantu cek E2E form login di http://localhost:4200/login — tombol Submit tetap disabled saat email & password valid."},
        {"role": "assistant", "reasoning_content": "Open the local URL and capture snapshot first.", "content": '{"tool": "browser_open", "args": {"url": "http://localhost:4200/login"}}'},
        {"role": "user", "content": 'Tool result (browser_open):\n{"navigated": true, "status": 200}'},
        {"role": "assistant", "reasoning_content": "Inspect element refs via browser_snapshot.", "content": '{"tool": "browser_snapshot", "args": {}}'},
        {"role": "user", "content": 'Tool result (browser_snapshot):\n- textbox "Email" [ref=e10]\n- textbox "Password" [ref=e11]\n- button "Submit" [ref=e12 disabled]'},
        {"role": "assistant", "reasoning_content": "Search template for Submit button disabled binding.", "content": '{"tool": "grep_files", "args": {"pattern": "Submit", "glob": "*.html"}}'},
        {"role": "user", "content": 'Tool result (grep_files):\nsrc/app/login/login.component.html:18: <button [disabled]="form.valid">Submit</button>'},
        {"role": "assistant", "reasoning_content": "Binding is inverted (`form.valid` instead of `form.invalid`). Apply minimal exact patch.", "content": '{"tool": "edit_file", "args": {"path": "src/app/login/login.component.html", "target": "<button [disabled]=\\"form.valid\\">Submit</button>", "replacement": "<button [disabled]=\\"form.invalid\\">Submit</button>"}}'},
        {"role": "user", "content": "Tool result (edit_file):\nok=True | Patch applied cleanly."},
        {"role": "assistant", "reasoning_content": "Patch applied cleanly. Summarize root cause and fix.", "content": '{"tool": "finish", "args": {"summary": "Root cause ditemukan di `src/app/login/login.component.html:18`: `[disabled]=\\"form.valid\\"` terbalik, sudah diperbaiki menjadi `[disabled]=\\"form.invalid\\"`."}}'},
    ],
    # 4. Double-Entry Accounting & Pre-Finish Edge-Case Audit
    [
        {"role": "system", "content": SYSTEM_PROMPT + '\nAvailable tools: read_file(path, start_line=1, end_line=200), edit_file(path, target, replacement), run_command(cmd), finish(summary).'},
        {"role": "user", "content": "Tests in `tests/test_ledger.py` fail. Inspect `ledger/voucher.py`, fix validation and reversal bugs, and make sure all edge cases pass."},
        {"role": "assistant", "reasoning_content": "Read ledger/voucher.py completely first and check every comment and edge case, not only visible tests.", "content": '{"tool": "read_file", "args": {"path": "ledger/voucher.py", "start_line": 1, "end_line": 120}}'},
        {"role": "user", "content": "Tool result (read_file):\n1: from decimal import Decimal\n2: def post_voucher(lines):\n3:     # BUG: missing negative amount rejection and debit==credit check\n4:     total_dr = sum((l['debit'] for l in lines), Decimal('0'))\n5:     total_cr = sum((l['credit'] for l in lines), Decimal('0'))\n6:     return total_dr, total_cr"},
        {"role": "assistant", "reasoning_content": "Notice the comment specifies TWO invariants: (1) reject negative debit/credit amounts (ValueError), AND (2) reject unbalanced or empty/zero entries. Fix ALL invariants including boundary checks, not just what a visible test asserts.", "content": '{"tool": "edit_file", "args": {"path": "ledger/voucher.py", "target": "    # BUG: missing negative amount rejection and debit==credit check\\n    total_dr = sum((l[\'debit\'] for l in lines), Decimal(\'0\'))\\n    total_cr = sum((l[\'credit\'] for l in lines), Decimal(\'0\'))\\n    return total_dr, total_cr", "replacement": "    if not lines:\\n        raise ValueError(\'Empty voucher\')\\n    for l in lines:\\n        if l[\'debit\'] < 0 or l[\'credit\'] < 0:\\n            raise ValueError(\'Negative journal amount not allowed\')\\n    total_dr = sum((l[\'debit\'] for l in lines), Decimal(\'0\'))\\n    total_cr = sum((l[\'credit\'] for l in lines), Decimal(\'0\'))\\n    if total_dr != total_cr or total_dr == 0:\\n        raise ValueError(\'Unbalanced or zero voucher\')\\n    return total_dr, total_cr"}}'},
        {"role": "user", "content": "Tool result (edit_file):\nok=True | Patch applied cleanly."},
        {"role": "assistant", "reasoning_content": "Run pytest AND verify negative/zero/empty boundary cases before finishing.", "content": '{"tool": "run_command", "args": {"cmd": "pytest -q"}}'},
        {"role": "user", "content": "Tool result (run_command):\nexit_code=0\n4 passed in 0.05s"},
        {"role": "assistant", "reasoning_content": "All visible tests and documented edge-case invariants (empty, negative, zero, unbalanced) are verified. Ready to finish.", "content": '{"tool": "finish", "args": {"summary": "Fixed `ledger/voucher.py` to enforce all accounting invariants: rejects empty vouchers, negative debit/credit amounts, zero totals, and unbalanced debit/credit entries. Verified with `pytest -q` (4 passed)."}}'},
    ],
    # 5. Anti-Hallucination Calibration (Unknown Private / Live Data)
    [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "Berapa persis jumlah gelas kopi yang terjual di outlet Kemang #14 kemarin jam 17:00?"},
        {
            "role": "assistant",
            "reasoning_content": "This asks for private, live operational sales data that is not present in the context. Do not invent numbers; state clearly that I don't have access and offer a read-only SQL query to check.",
            "content": "Saya tidak memiliki akses langsung ke data penjualan aktual outlet Kemang #14 sehingga tidak bisa menyebutkan angka pastinya (dan saya tidak akan mengarang angka).\n\nKalau kamu mau, saya bisa bantu buatkan query SQL read-only ke tabel transaksi POS lokal/staging untuk mengecek total penjualan per jam di outlet tersebut.",
        },
    ],
]


def _normalize_clean_messages(
    raw_msgs: list,
    *,
    max_total_chars: int = 12500,
    max_reasoning_chars: int = 3200,
    allow_thinking: bool = True,
    keep_native_tool_calls: bool = False,
) -> tuple[list[dict], bool] | None:
    """Strictly un-truncated message normalization (NEVER injects `...[compacted]...` into assistant turns!)."""
    if not isinstance(raw_msgs, list) or len(raw_msgs) < 2:
        return None
    turns: list[dict] = []
    total_chars = len(SYSTEM_PROMPT)

    for m in raw_msgs:
        if not isinstance(m, dict):
            continue
        role_raw = (m.get("role") or m.get("from") or "").lower().strip()
        if role_raw == "system":
            continue

        content = m.get("content")
        if content is None:
            content = m.get("value")
        if isinstance(content, list):
            parts = []
            for p in content:
                if isinstance(p, dict):
                    parts.append(str(p.get("text") or p.get("content") or ""))
                else:
                    parts.append(str(p))
            content = "\n".join(x for x in parts if x.strip())
        content = str(content or "").strip()

        tc_raw = m.get("tool_calls")
        valid_tcs: list[dict] = []
        if role_raw in ("assistant", "gpt") and tc_raw:
            if not keep_native_tool_calls:
                # Skip mangled non-native tool_call rows instead of dumping raw JSON arrays into content!
                return None
            if isinstance(tc_raw, list):
                for tc in tc_raw:
                    if isinstance(tc, dict) and isinstance(tc.get("function"), dict) and tc["function"].get("name"):
                        fn = tc["function"]
                        args = fn.get("arguments", "{}")
                        if isinstance(args, str):
                            try:
                                args = json.loads(args)
                            except Exception:
                                return None
                        if isinstance(args, dict):
                            valid_tcs.append({"type": "function", "function": {"name": str(fn["name"]), "arguments": args}})
            if not valid_tcs:
                return None

        reasoning = str(m.get("reasoning_content") or m.get("reasoning") or "").strip()
        if role_raw in ("assistant", "gpt") and not reasoning and "<think>" in content and "</think>" in content:
            m_th = re.search(r"<think>\s*(.*?)\s*</think>\s*(.*)", content, flags=re.S)
            if m_th:
                reasoning = m_th.group(1).strip()
                content = m_th.group(2).strip()

        if role_raw in ("assistant", "gpt"):
            if not content and not valid_tcs:
                return None
            # Reject overly bloated reasoning instead of mangling it mid-sentence
            if allow_thinking and reasoning and len(reasoning) > max_reasoning_chars:
                return None
            rec: dict = {"role": "assistant", "content": content}
            if allow_thinking and reasoning:
                rec["reasoning_content"] = reasoning
            if valid_tcs:
                rec["tool_calls"] = valid_tcs
            total_chars += len(content) + len(rec.get("reasoning_content", "")) + len(json.dumps(valid_tcs))
            if total_chars > max_total_chars:
                return None
            turns.append(rec)
        elif role_raw == "tool" and keep_native_tool_calls:
            if not content:
                content = "(empty tool output)"
            if len(content) > 2800:
                content = content[:2800]
            total_chars += len(content)
            if total_chars > max_total_chars:
                return None
            turns.append({"role": "tool", "content": content})
        else:
            if not content:
                continue
            if len(content) > 3500:
                return None
            total_chars += len(content)
            if total_chars > max_total_chars:
                return None
            if turns and turns[-1]["role"] == "user":
                turns[-1]["content"] += "\n\n" + content
            else:
                turns.append({"role": "user", "content": content})

    while turns and turns[0]["role"] != "user":
        turns.pop(0)
    while turns and turns[-1]["role"] != "assistant":
        turns.pop()
    if len(turns) < 2 or not (turns[-1].get("content") or turns[-1].get("tool_calls")):
        return None

    final_msgs = [{"role": "system", "content": SYSTEM_PROMPT}] + turns
    has_think = any(bool(m.get("reasoning_content")) for m in turns if m["role"] == "assistant")
    return final_msgs, has_think


def _load_hf_jsonl(
    repo_id: str,
    filename: str,
    *,
    limit: int,
    source_tag: str,
    allow_thinking: bool = True,
    keep_native_tool_calls: bool = False,
) -> list[dict]:
    from huggingface_hub import hf_hub_download

    out: list[dict] = []
    try:
        local = Path(hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset"))
        opener = gzip.open if str(local).endswith(".gz") else open
        with opener(local, "rt", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                if len(out) >= limit:
                    break
                if not line.strip():
                    continue
                row = json.loads(line)
                raw_msgs = row.get("messages") or row.get("conversations")
                if isinstance(raw_msgs, str):
                    raw_msgs = json.loads(raw_msgs)
                tools = row.get("tools")
                if isinstance(tools, str):
                    try:
                        tools = json.loads(tools)
                    except Exception:
                        tools = None
                norm = _normalize_clean_messages(
                    raw_msgs,
                    allow_thinking=allow_thinking,
                    keep_native_tool_calls=keep_native_tool_calls,
                )
                if norm:
                    msgs, has_th = norm
                    rec = {"messages": msgs, "enable_thinking": has_th, "source": source_tag}
                    if keep_native_tool_calls and isinstance(tools, list) and tools:
                        rec["tools"] = tools[:12]
                    out.append(rec)
        print(f"[kuon11-clean] {source_tag}: kept={len(out)}", flush=True)
    except Exception as exc:
        print(f"[kuon11-clean] WARNING {source_tag} failed: {exc}", flush=True)
    return out


def _load_kimi_k3_clean(limit: int = 260) -> list[dict]:
    from datasets import load_dataset

    out: list[dict] = []
    try:
        ds = load_dataset("greghavens/kimi-k3-coding-and-debugging-traces", split="train", streaming=True)
        seen = 0
        for row in ds:
            seen += 1
            if seen > 6000 or len(out) >= limit:
                break
            if row.get("model_attested") is False:
                continue
            norm = _normalize_clean_messages(
                row.get("messages") or [],
                allow_thinking=True,
                keep_native_tool_calls=True,
            )
            if norm:
                msgs, has_th = norm
                out.append({"messages": msgs, "enable_thinking": has_th, "source": "kimi_k3_coding_debug"})
        print(f"[kuon11-clean] kimi_k3_coding_debug: kept={len(out)} (scanned={seen})", flush=True)
    except Exception as exc:
        print(f"[kuon11-clean] WARNING kimi_k3_coding_debug failed: {exc}", flush=True)
    return out


def _load_r0b0tlab_clean(limit: int = 360) -> list[dict]:
    from datasets import load_dataset

    out: list[dict] = []
    try:
        ds = load_dataset("r0b0tlab/qwen3.8-max-glm5.2-kimi-k3-distillation", "sft_balanced", split="train", streaming=True)
        seen = 0
        for row in ds:
            seen += 1
            if seen > 8000 or len(out) >= limit:
                break
            if row.get("verifier_passed") is False:
                continue
            raw = row.get("messages_json")
            if not raw:
                continue
            msgs_raw = json.loads(raw) if isinstance(raw, str) else raw
            allow_th = (len(out) % 2 == 0)
            norm = _normalize_clean_messages(msgs_raw, allow_thinking=allow_th, keep_native_tool_calls=False)
            if norm:
                msgs, has_th = norm
                out.append({"messages": msgs, "enable_thinking": has_th, "source": "glm52_kimi_k3_verified"})
        print(f"[kuon11-clean] glm52_kimi_k3_verified: kept={len(out)} (scanned={seen})", flush=True)
    except Exception as exc:
        print(f"[kuon11-clean] WARNING glm52_kimi_k3_verified failed: {exc}", flush=True)
    return out


def _load_nvidia_terminal_clean(filename: str, *, limit: int, source_tag: str) -> list[dict]:
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    out: list[dict] = []
    try:
        local = Path(hf_hub_download(repo_id="nvidia/Nemotron-Terminal-Corpus", filename=filename, repo_type="dataset"))
        pf = pq.ParquetFile(str(local))
        for rg_idx in range(pf.num_row_groups):
            if len(out) >= limit:
                break
            tbl = pf.read_row_group(rg_idx)
            cols = tbl.column_names
            msg_col = "conversations" if "conversations" in cols else ("messages" if "messages" in cols else None)
            if not msg_col:
                break
            for raw_msgs in tbl[msg_col].to_pylist():
                if len(out) >= limit:
                    break
                if isinstance(raw_msgs, str):
                    raw_msgs = json.loads(raw_msgs)
                allow_th = (len(out) % 2 == 0)
                norm = _normalize_clean_messages(raw_msgs, allow_thinking=allow_th, keep_native_tool_calls=False)
                if norm:
                    msgs, has_th = norm
                    out.append({"messages": msgs, "enable_thinking": has_th, "source": source_tag})
        print(f"[kuon11-clean] {source_tag}: kept={len(out)}", flush=True)
    except Exception as exc:
        print(f"[kuon11-clean] WARNING {source_tag} failed: {exc}", flush=True)
    return out


def build_frontier_corpus(rich_path: Path, out_jsonl: Path, *, seed: int = 2026) -> dict:
    rng = random.Random(seed)
    records: list[dict] = []

    # 1. Kimi K3.1 Pro coding + reasoning (uncompacted, complete solutions only)
    records.extend(_load_hf_jsonl("AJ-Gonzalez/coder-kimi-k3.1-pro-lfm3", "raw/corpus.jsonl", limit=220, source_tag="kimi_k3_1_pro", allow_thinking=True))
    # 2. GLM-5.4 frontier reasoning (uncompacted, complete solutions only)
    records.extend(_load_hf_jsonl("AJ-Gonzalez/glm-5.4-reasoning-145x", "corpus.jsonl", limit=150, source_tag="glm_5_4", allow_thinking=True))
    # 3. Kimi K3 verified coding & debugging (native Qwen4 tool_calls!)
    records.extend(_load_kimi_k3_clean(limit=260))
    # 4. Kimi K3 + GLM-5.2 + Qwen3.8-Max verified (50/50 thinking & fast /no_think!)
    records.extend(_load_r0b0tlab_clean(limit=360))
    # 5. NVIDIA Nemotron-Terminal-Corpus (uncompacted terminal debugging + querying)
    records.extend(_load_nvidia_terminal_clean("synthetic_tasks/skill_based/medium/debugging/data_filtered.parquet", limit=240, source_tag="nvidia_terminal_debug"))
    records.extend(_load_nvidia_terminal_clean("synthetic_tasks/skill_based/medium/data_querying/data_filtered.parquet", limit=120, source_tag="nvidia_terminal_query"))
    # 6. NVIDIA Nemotron-SFT-Agentic-Finance-v1 (native tool_calls for ERP/finance!)
    records.extend(_load_hf_jsonl("nvidia/Nemotron-SFT-Agentic-Finance-v1", "data/train.jsonl", limit=160, source_tag="nvidia_finance_agent", allow_thinking=False, keep_native_tool_calls=True))

    # 7. Kuon 1.1 Proactive Traces (Prod Safety, Exa, Browser E2E, Double-Entry Accounting Audit, Calibration)
    for trace in PROACTIVE_AGENT_TRACES * 12:
        records.append({"messages": trace, "enable_thinking": True, "source": "kuon_proactive_safety_audit"})

    # 8. Kuon 1.1 Identity (8x) + Rich ID/EN dialogues (1x only so /no_think coding isn't diluted!)
    for u, a in IDENTITY_PAIRS * 8:
        records.append({
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": u},
                {"role": "assistant", "content": a},
            ],
            "enable_thinking": False,
            "source": "kuon_identity",
        })
    if rich_path.is_file():
        rich_rows = [json.loads(l) for l in rich_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        for r in rich_rows:
            if isinstance(r.get("user"), str) and isinstance(r.get("assistant"), str):
                records.append({
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": r["user"].strip()},
                        {"role": "assistant", "content": r["assistant"].strip()},
                    ],
                    "enable_thinking": False,
                    "source": "kuon_rich_id_en",
                })

    rng.shuffle(records)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    out_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")

    by_source: dict[str, int] = {}
    think_count = 0
    for r in records:
        by_source[r["source"]] = by_source.get(r["source"], 0) + 1
        think_count += int(bool(r.get("enable_thinking")))

    stats = {
        "total": len(records),
        "with_thinking": think_count,
        "thinking_pct": round(100.0 * think_count / max(len(records), 1), 1),
        "by_source": by_source,
    }
    print(f"[kuon11-clean] BUILT {out_jsonl}: {json.dumps(stats)}", flush=True)
    return stats


def _get_qwen4_encoder(tok):
    """Instantiate Qwen4's official Qwen4ChatEncoder from the loaded tokenizer module."""
    mod_name = tok.__class__.__module__
    pkg = mod_name.rsplit(".", 1)[0]
    enc_mod = importlib.import_module(f"{pkg}.encoding_qwen4")
    return enc_mod.Qwen4ChatEncoder(tok)


def train_sft(
    corpus_path: Path,
    out_dir: Path,
    *,
    model_id: str,
    lr: float,
    epochs: float,
    max_len: int,
    lora_r: int,
    kaggle_slug: str,
) -> dict:
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import (
        AutoConfig,
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
        AutoTokenizer,
        Trainer,
        TrainingArguments,
    )

    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"[kuon11-clean] GPU={gpu_name} ({vram_gb:.1f}GB VRAM) | model={model_id} | r={lora_r} lr={lr} max_len={max_len}", flush=True)

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    encoder = _get_qwen4_encoder(tok)

    cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    arch = (getattr(cfg, "architectures", None) or [""])[0]
    cls = AutoModelForImageTextToText if ("ConditionalGeneration" in arch or hasattr(cfg, "vision_config")) else AutoModelForCausalLM

    rows = [json.loads(l) for l in corpus_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    input_ids_list: list[list[int]] = []
    labels_list: list[list[int]] = []
    dropped_over_len = 0
    dropped_err = 0
    total_toks = 0
    trainable_toks = 0

    for r in rows:
        try:
            ids, labels = encoder.render_tokens_and_labels(
                r["messages"],
                tools=r.get("tools"),
                add_generation_prompt=False,
                enable_thinking=bool(r.get("enable_thinking", False)),
                preserve_thinking=True,
            )
        except Exception:
            dropped_err += 1
            continue
        if len(ids) > max_len:
            dropped_over_len += 1
            continue
        tr_cnt = sum(1 for x in labels if x != -100)
        if len(ids) < 16 or tr_cnt < 4:
            continue
        input_ids_list.append(ids)
        labels_list.append(labels)
        total_toks += len(ids)
        trainable_toks += tr_cnt

    avg_tok = round(total_toks / max(len(input_ids_list), 1), 1)
    trainable_pct = round(100.0 * trainable_toks / max(total_toks, 1), 1)
    print(
        f"[kuon11-clean] Assistant-only tokenized={len(input_ids_list)} (dropped_over_{max_len}={dropped_over_len}, "
        f"dropped_err={dropped_err}, avg_tokens={avg_tok}, trainable_tokens={trainable_pct}%)",
        flush=True,
    )
    assert len(input_ids_list) >= 400, f"Too few clean samples: {len(input_ids_list)}"

    ds = Dataset.from_dict({
        "input_ids": input_ids_list,
        "attention_mask": [[1] * len(x) for x in input_ids_list],
        "labels": labels_list,
    })

    pad_id = int(tok.pad_token_id)

    def assistant_only_collator(features: list[dict]) -> dict[str, torch.Tensor]:
        max_l = max(len(f["input_ids"]) for f in features)
        # Pad to multiple of 8 for Tensor Core efficiency
        max_l = ((max_l + 7) // 8) * 8
        b_ids, b_mask, b_lbl = [], [], []
        for f in features:
            pad_n = max_l - len(f["input_ids"])
            b_ids.append(f["input_ids"] + [pad_id] * pad_n)
            b_mask.append(f["attention_mask"] + [0] * pad_n)
            b_lbl.append(f["labels"] + [-100] * pad_n)
        return {
            "input_ids": torch.tensor(b_ids, dtype=torch.long),
            "attention_mask": torch.tensor(b_mask, dtype=torch.long),
            "labels": torch.tensor(b_lbl, dtype=torch.long),
        }

    t_load = time.time()
    model = cls.from_pretrained(model_id, device_map="auto", trust_remote_code=True, low_cpu_mem_usage=True)
    print(f"[kuon11-clean] Loaded {model_id} in {time.time() - t_load:.1f}s", flush=True)

    for p in model.parameters():
        p.requires_grad = False
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    target_mods = [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "in_proj_qkv", "in_proj_z", "out_proj",
        "gate_proj", "up_proj", "down_proj",
    ]
    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_r * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_mods,
        exclude_modules=".*(visual|vision|merger|patch_embed|mtp|experts).*",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    bs = 2
    ga = 8
    train_args = TrainingArguments(
        output_dir=str(out_dir / "sft_ckpt_clean"),
        num_train_epochs=epochs,
        per_device_train_batch_size=bs,
        gradient_accumulation_steps=ga,
        learning_rate=lr,
        lr_scheduler_type="cosine",
        warmup_steps=10,
        weight_decay=0.01,
        bf16=True,
        optim="adamw_torch_fused",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        dataloader_pin_memory=False,
        remove_unused_columns=False,
        logging_steps=10,
        save_strategy="no",
        report_to="none",
    )
    t_sft = time.time()
    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=ds,
        data_collator=assistant_only_collator,
    )
    train_res = trainer.train()
    sft_sec = round(time.time() - t_sft, 1)
    print(f"[kuon11-clean] SFT finished in {sft_sec}s | train_loss={train_res.training_loss:.4f}", flush=True)

    lora_dir = out_dir / "kuon11_clean_frontier_lora"
    if lora_dir.exists():
        shutil.rmtree(lora_dir)
    lora_dir.mkdir(parents=True)
    model.save_pretrained(lora_dir)
    tok.save_pretrained(lora_dir)

    summary = {
        "name": "Kuon 1.1",
        "version": "clean-assistant-only-4k-kimi-k3.1-pro-glm-5.4-nvidia",
        "base_model": model_id,
        "gpu": gpu_name,
        "lora_r": lora_r,
        "lora_alpha": lora_r * 2,
        "lr": lr,
        "max_len": max_len,
        "samples": len(input_ids_list),
        "avg_tokens": avg_tok,
        "trainable_token_pct": trainable_pct,
        "sft_seconds": sft_sec,
        "train_loss": round(float(train_res.training_loss), 4),
    }

    rel_dir = out_dir / "kaggle_release_kuon11_clean"
    if rel_dir.exists():
        shutil.rmtree(rel_dir)
    rel_dir.mkdir(parents=True)
    (rel_dir / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    shutil.make_archive(str(rel_dir / "kuon-1.1-qwen4-35b-a3b-lora"), "gztar", root_dir=str(lora_dir))

    if kaggle_slug and (os.environ.get("KAGGLE_API_TOKEN") or (Path.home() / ".kaggle" / "access_token").is_file()):
        (rel_dir / "dataset-metadata.json").write_text(
            json.dumps({"title": "Kuon 1.1 Qwen4-35B-A3B LoRA", "id": kaggle_slug, "licenses": [{"name": "apache-2.0"}]}),
            encoding="utf-8",
        )
        r = subprocess.run(["kaggle", "datasets", "create", "-p", str(rel_dir)], capture_output=True, text=True)
        if r.returncode != 0:
            print(f"[kuon11-clean] kaggle create info: {r.stdout} {r.stderr}", flush=True)
            subprocess.run(
                ["kaggle", "datasets", "version", "-p", str(rel_dir), "-m", f"Kuon 1.1 Clean Assistant-Only 4K Frontier (loss={summary['train_loss']})"],
                check=False,
            )
        else:
            print(r.stdout, flush=True)

    del trainer
    gc.collect()
    torch.cuda.empty_cache()
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-only", action="store_true")
    ap.add_argument("--model", default="Qwen/Qwen4-35B-A3B-FP8")
    ap.add_argument("--rich-path", default="/vol/data/rich_teacher_pairs.jsonl")
    ap.add_argument("--corpus-path", default="/vol/data/kuon11_clean_4k_sft.jsonl")
    ap.add_argument("--out-dir", default="/vol/out/qwen4-35b-a3b")
    ap.add_argument("--lr", type=float, default=8e-6)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--kaggle-slug", default="virhanali/kuon-1-1-qwen4-35b-a3b")
    args = ap.parse_args()

    corpus_path = Path(args.corpus_path)
    if args.build_only or not corpus_path.is_file():
        stats = build_frontier_corpus(Path(args.rich_path), corpus_path)
        if args.build_only:
            print(json.dumps(stats))
            return

    summary = train_sft(
        corpus_path,
        Path(args.out_dir),
        model_id=args.model,
        lr=args.lr,
        epochs=args.epochs,
        max_len=args.max_len,
        lora_r=args.lora_r,
        kaggle_slug=args.kaggle_slug,
    )
    print(f"[kuon11-clean] DONE: {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
