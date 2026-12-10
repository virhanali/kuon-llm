"""Prepare/plan/launch a free-tier Fireworks LoRA pilot for Kuon.

Dry-run by default: validates the chat JSONL dataset and prints the exact
cookbook commands. With --execute it runs them (requires FIREWORKS_API_KEY
in the environment and a local checkout of fw-ai-external/cookbook).
The API key is never accepted as a CLI argument and never printed.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

MODELS = ("glm-5p3-flash", "inkling-2-small")
REPO = Path(__file__).resolve().parents[1]
DEFAULT_TRAIN = REPO / "data/fireworks-kuon/train.jsonl"


def validate_chat_jsonl(path: Path) -> tuple[int, list[str]]:
    errors: list[str] = []
    count = 0
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        count += 1
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(f"line {lineno}: invalid JSON ({exc})")
            continue
        messages = obj.get("messages") if isinstance(obj, dict) else None
        if not isinstance(messages, list) or not messages:
            errors.append(f"line {lineno}: missing messages")
            continue
        for msg in messages:
            if not isinstance(msg, dict) or set(msg.keys()) - {"role", "content"}:
                errors.append(f"line {lineno}: message must have only role/content")
                break
            if msg.get("role") not in ("system", "user", "assistant") or not str(msg.get("content", "")).strip():
                errors.append(f"line {lineno}: bad role or empty content")
                break
        else:
            if messages[-1].get("role") != "assistant":
                errors.append(f"line {lineno}: last message must be assistant")
    return count, errors


def build_commands(
    *,
    model: str,
    train_file: Path,
    run_id: str,
    n_train: int,
    n_eval: int,
    lora_rank: int = 16,
    batch_size: int = 32,
    max_eval_tokens: int = 4096,
    python: str = "python3",
) -> list[list[str]]:
    starter = "examples.sft.muse_glimmer_starter"
    common = [
        "--model", model,
        "--file", str(train_file),
        "--run-id", run_id,
        "--n-eval", str(n_eval),
        "--n-train", str(n_train),
    ]
    tune = common + [
        "--batch-size", str(batch_size),
        "--lora-rank", str(lora_rank),
        "--max-eval-tokens", str(max_eval_tokens),
    ]
    return [
        [python, "-m", starter, "prepare", *common],
        [python, "-m", starter, "plan", *tune],
        [python, "-m", starter, "launch", *tune],
    ]


def format_command(cmd: list[str], cwd: Path | None) -> str:
    prefix = f"cd {shlex.quote(str(cwd))} && " if cwd else ""
    return prefix + " ".join(shlex.quote(part) for part in cmd)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, default="glm-5p3-flash")
    parser.add_argument("--train-file", type=Path, default=DEFAULT_TRAIN)
    parser.add_argument("--cookbook-dir", type=Path, default=REPO.parent / "cookbook")
    parser.add_argument("--run-id", default=None, help="defaults to kuon-fw-<timestamp>")
    parser.add_argument("--n-train", type=int, default=777)
    parser.add_argument("--n-eval", type=int, default=100)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--execute", action="store_true", help="actually run prepare/plan/launch")
    args = parser.parse_args()

    import datetime

    run_id = args.run_id or "kuon-fw-" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    count, errors = validate_chat_jsonl(args.train_file)
    print(f"dataset: {args.train_file} rows={count} errors={len(errors)}")
    for err in errors[:10]:
        print(f"  ERROR {err}")
    if errors:
        raise SystemExit(2)
    if args.n_train + args.n_eval > count:
        raise SystemExit(f"--n-train + --n-eval exceeds dataset rows ({count})")

    training_dir = args.cookbook_dir / "training"
    has_key = bool(os.environ.get("FIREWORKS_API_KEY", "").strip())
    has_cookbook = (training_dir / "examples/sft/muse_glimmer_starter.py").exists()
    print(f"model: {args.model} run_id: {run_id} free_tier: FIREWORKS_TRAINING_TIER=free")
    print(f"FIREWORKS_API_KEY set: {has_key} | cookbook checkout: {training_dir} ({'found' if has_cookbook else 'MISSING'})")

    commands = build_commands(
        model=args.model,
        train_file=args.train_file,
        run_id=run_id,
        n_train=args.n_train,
        n_eval=args.n_eval,
        lora_rank=args.lora_rank,
        python=args.python,
    )
    env = {**os.environ, "FIREWORKS_TRAINING_TIER": "free"}
    for cmd in commands:
        print(format_command(cmd, training_dir))
    if not args.execute:
        print("dry-run only. Re-run with --execute after setting FIREWORKS_API_KEY.")
        return
    if not has_key:
        raise SystemExit("FIREWORKS_API_KEY is not set in the environment")
    if not has_cookbook:
        raise SystemExit(f"cookbook starter not found under {training_dir}")
    for cmd in commands:
        print("+ " + format_command(cmd, training_dir), flush=True)
        subprocess.run(cmd, cwd=training_dir, env=env, check=True)


if __name__ == "__main__":
    main()
