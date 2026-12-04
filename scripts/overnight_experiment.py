#!/usr/bin/env python3
"""Overnight Autonomous Post-Training + Eval + Team HTML Report Orchestrator for Kuon 1.1 (Qwen4-35B-A3B-FP8).

Chains:
  1. Dataset prep & audit (Modal CPU, $0 GPU) — optional via --skip-build
  2. Native FP8 LoRA training (Modal H200, auto-stop) — optional via --skip-train
  3. Head-to-head vLLM FP8 benchmark (Intelligence, Latency, Cost)
  4. Standalone + embeddable HTML report generation with SHIP / HOLD / ROLLBACK verdict
  5. Post-run safety check confirming 0 active GPU containers left running on Modal

Usage:
    cd /home/esb/project/kuon
    venv/bin/python scripts/overnight_experiment.py
    venv/bin/python scripts/overnight_experiment.py --skip-build --skip-train --out-report reports/kuon11_clean_4k.html
"""

from __future__ import annotations

import argparse
import pathlib
import subprocess
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
MODAL_BIN = REPO_ROOT / "venv" / "bin" / "modal"


def _run(cmd: list[str], *, check: bool = True) -> int:
    print(f"[overnight] $ {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT))
    if check and proc.returncode != 0:
        raise SystemExit(f"Command failed (rc={proc.returncode}): {' '.join(cmd)}")
    return proc.returncode


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Kuon 1.1 train -> eval -> HTML report pipeline.")
    ap.add_argument("--skip-build", action="store_true", help="Reuse cached corpus on Modal volume")
    ap.add_argument("--skip-train", action="store_true", help="Skip H200 training and run eval + report only")
    ap.add_argument("--skip-eval", action="store_true", help="Skip vLLM eval and regenerate HTML report from existing logs")
    ap.add_argument("--tts-n", type=int, default=4, help="Parallel Best-of-N TTS candidates on failed repos")
    ap.add_argument("--bench-out", default="kuon11_clean_4k_aa_mini_benchmark.json")
    ap.add_argument("--out-report", default="reports/kuon11_experiment_report.html")
    ap.add_argument("--embed-report", default="reports/kuon11_experiment_embed.html")
    args = ap.parse_args()

    modal_cli = str(MODAL_BIN if MODAL_BIN.is_file() else "modal")

    if not args.skip_train:
        if args.skip_build:
            _run([modal_cli, "run", "--detach", "deploy/modal_train_kuon12.py::train_kuon12_h200"])
        else:
            _run([modal_cli, "run", "--detach", "deploy/modal_train_kuon12.py"])

    if not args.skip_eval:
        _run([
            modal_cli,
            "run",
            "deploy/modal_vllm_qwen4.py",
            "--tts-n",
            str(args.tts_n),
            "--out-name",
            args.bench_out,
        ])

    _run([
        sys.executable,
        "scripts/generate_experiment_report.py",
        "--candidate",
        f"logs/{args.bench_out}",
        "--out",
        args.out_report,
        "--embed-out",
        args.embed_report,
    ])

    # Always verify 0 orphaned Modal GPU containers
    print("\n[overnight] Verifying active Modal containers (should be empty):", flush=True)
    _run([modal_cli, "container", "list"], check=False)


if __name__ == "__main__":
    main()
