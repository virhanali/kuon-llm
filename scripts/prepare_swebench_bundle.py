#!/usr/bin/env python3
"""Prepare a clean, zero-leakage, stratified 16-instance SWE-bench Verified tarball locally ($0 GPU).

Clones each repo at its exact `base_commit`, strips `.git` and binary/translation bloat while keeping
all source files intact, and writes:
  - /tmp/swebench_bundle.tar.gz  (uploaded to Modal Volume /vol/data/swebench_bundle.tar.gz)
  - logs/swebench_selected_16.json (manifest without hints/patch/test_patch)

Usage:
    venv/bin/python scripts/prepare_swebench_bundle.py --out-tar /tmp/swebench_bundle.tar.gz
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
import tarfile
from pathlib import Path

from datasets import load_dataset

# Stratified unbiased quota mirroring SWE-bench Verified's repo diversity (total = 16)
REPO_QUOTA = [
    ("django/django", 4),
    ("sympy/sympy", 2),
    ("sphinx-doc/sphinx", 2),
    ("scikit-learn/scikit-learn", 2),
    ("pytest-dev/pytest", 2),
    ("psf/requests", 2),
    ("pylint-dev/pylint", 1),
    ("pallets/flask", 1),
]

SKIP_DIRS = {".git", "__pycache__", ".tox", ".mypy_cache", "node_modules", "locale"}
SKIP_EXTS = {".mo", ".po", ".png", ".jpg", ".jpeg", ".gif", ".ico", ".pdf", ".bmp", ".ttf", ".woff", ".woff2", ".zip", ".gz", ".bz2"}


def select_instances(seed: int = 42) -> list[dict]:
    ds = load_dataset("SWE-bench/SWE-bench_Verified", split="test")
    by_repo: dict[str, list[dict]] = {}
    for row in ds:
        by_repo.setdefault(row["repo"], []).append(dict(row))
    rng = random.Random(seed)
    chosen: list[dict] = []
    for repo, k in REPO_QUOTA:
        pool = sorted(by_repo.get(repo, []), key=lambda r: r["instance_id"])
        if len(pool) <= k:
            picks = pool
        else:
            picks = sorted(rng.sample(pool, k), key=lambda r: r["instance_id"])
        chosen.extend(picks)
    return chosen


def checkout_instance(repo: str, commit: str, dest: Path) -> None:
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)
    url = f"https://github.com/{repo}.git"
    subprocess.run(["git", "init", "-q", str(dest)], check=True)
    subprocess.run(["git", "-C", str(dest), "remote", "add", "origin", url], check=True)
    subprocess.run(["git", "-C", str(dest), "fetch", "-q", "--depth", "1", "origin", commit], check=True)
    subprocess.run(["git", "-C", str(dest), "checkout", "-q", "FETCH_HEAD"], check=True)


def tar_filter(ti: tarfile.TarInfo) -> tarfile.TarInfo | None:
    parts = set(Path(ti.name).parts)
    if parts & SKIP_DIRS:
        return None
    if ti.isfile() and Path(ti.name).suffix.lower() in SKIP_EXTS:
        return None
    return ti


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workdir", type=Path, default=Path("/tmp/swebench_worktrees"))
    ap.add_argument("--out-tar", type=Path, default=Path("/tmp/swebench_bundle.tar.gz"))
    ap.add_argument("--manifest-out", type=Path, default=Path("logs/swebench_selected_16.json"))
    args = ap.parse_args()

    chosen = select_instances(seed=args.seed)
    print(f"[prep] Selected {len(chosen)} official SWE-bench Verified instances (seed={args.seed}):", flush=True)
    for idx, r in enumerate(chosen, 1):
        print(f"  {idx:2d}. {r['instance_id']} ({r['difficulty']})", flush=True)

    # Zero-leakage manifest (NO patch, NO test_patch, NO hints_text!)
    manifest = [
        {
            "instance_id": r["instance_id"],
            "repo": r["repo"],
            "base_commit": r["base_commit"],
            "difficulty": r.get("difficulty", ""),
            "problem_statement": r["problem_statement"],
        }
        for r in chosen
    ]
    args.manifest_out.parent.mkdir(parents=True, exist_ok=True)
    args.manifest_out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    repos_root = args.workdir / "repos"
    repos_root.mkdir(parents=True, exist_ok=True)
    manifest_tmp = args.workdir / "manifest.json"
    manifest_tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    for idx, r in enumerate(manifest, 1):
        dest = repos_root / r["instance_id"]
        marker = dest / ".kuon_base_commit"
        if marker.is_file() and marker.read_text().strip() == r["base_commit"]:
            print(f"[prep] [{idx}/{len(manifest)}] Cached {r['instance_id']}", flush=True)
            continue
        print(f"[prep] [{idx}/{len(manifest)}] Cloning {r['instance_id']} @ {r['base_commit'][:10]}...", flush=True)
        checkout_instance(r["repo"], r["base_commit"], dest)
        marker.write_text(r["base_commit"], encoding="utf-8")

    print(f"[prep] Packing {args.out_tar}...", flush=True)
    with tarfile.open(args.out_tar, "w:gz", compresslevel=5) as tf:
        tf.add(manifest_tmp, arcname="manifest.json")
        for r in manifest:
            dest = repos_root / r["instance_id"]
            # Remove helper marker before packing
            marker = dest / ".kuon_base_commit"
            saved_marker = marker.read_text() if marker.is_file() else None
            if marker.is_file():
                marker.unlink()
            tf.add(dest, arcname=f"repos/{r['instance_id']}", filter=tar_filter)
            if saved_marker:
                marker.write_text(saved_marker, encoding="utf-8")

    size_mb = args.out_tar.stat().st_size / (1024 * 1024)
    print(f"[prep] DONE: {args.out_tar} ({size_mb:.1f} MiB) | manifest: {args.manifest_out}", flush=True)


if __name__ == "__main__":
    main()
