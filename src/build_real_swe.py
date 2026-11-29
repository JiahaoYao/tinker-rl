"""Build & 3-Stage `bwrap`-Verify Real-World Open-Source Python SWE Datasets from `SWE-bench/SWE-smith-py`.

Produces:
  - `data/swe/train_real_swe.jsonl` (~200–300 verified real OSS tasks across 8–10 train repos)
  - `data/swe/test_real_swe.jsonl`  (~40–48 verified real OSS tasks across 4 COMPLETELY HELD-OUT repos)

Strict Verification on EVERY single task inside `bwrap --unshare-net --unshare-pid`:
  1. Clean upstream HEAD PASSES 100% of `FAIL_TO_PASS + regression_PASS_TO_PASS` tests.
  2. Applying `bug_patch` succeeds cleanly.
  3. Buggy checkout FAILS `FAIL_TO_PASS` tests.
  4. Strict 0% repo and `instance_id` overlap between train and test splits!
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from datasets import load_dataset

from agentic_tools import _exec_shell_in_dir, WorkspaceSandbox
from real_swe_env import (
    DEFAULT_REPOS_DIR,
    apply_unified_patch,
    build_pytest_cmd,
    is_test_relpath,
    prepare_buggy_repo_copy,
)

# 10 famous pure-Python OSS train repos
TRAIN_REPOS = [
    "swesmith/tobymao__sqlglot.036601ba",
    "swesmith/mahmoud__boltons.3bfcfdd0",
    "swesmith/lepture__mistune.bf54ef67",
    "swesmith/pallets__click.fde47b4b",
    "swesmith/davidhalter__parso.338a5760",
    "swesmith/andialbrecht__sqlparse.e57923b3",
    "swesmith/pyparsing__pyparsing.533adf47",
    "swesmith/kayak__pypika.1c9646f0",
    "swesmith/tkrajina__gpxpy.09fc46b3",
    "swesmith/pallets__jinja.ada0a9a6",
]

# Completely disjoint held-out pure-Python OSS test repos (0% overlap with TRAIN_REPOS)
TEST_REPOS = [
    "swesmith/pygments__pygments.27649ebb",
    "swesmith/marshmallow-code__marshmallow.9716fc62",
    "swesmith/jd__tenacity.0d40e76f",
    "swesmith/pytest-dev__iniconfig.16793ead",
    "swesmith/pyasn1__pyasn1.0f07d724",
    "swesmith/oauthlib__oauthlib.1fd52536",
]

_DIFF_FILE_RE = re.compile(r"^diff --git a/(.+?) b/(.+?)$", re.MULTILINE)


def _patch_files(patch: str) -> list[str]:
    return sorted({m.group(2).strip() for m in _DIFF_FILE_RE.finditer(patch or "")})


def _clone_repo(repo_full: str, repos_dir: Path) -> Path | None:
    slug = repo_full.split("/", 1)[1]
    dst = repos_dir / slug
    if dst.is_dir() and any(dst.iterdir()):
        return dst
    url = f"https://github.com/{repo_full}.git"
    print(f"  [CLONE] {url} -> {dst}", flush=True)
    res = subprocess.run(
        ["git", "clone", "--depth", "1", url, str(dst)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    if res.returncode != 0:
        print(f"  [WARN] Clone failed for {repo_full}: {res.stderr[:200]}", flush=True)
        shutil.rmtree(dst, ignore_errors=True)
        return None
    return dst


def _select_verify_tests(f2p: list[str], p2p: list[str], max_p2p: int = 20) -> tuple[list[str], list[str]]:
    """Keep 100% of FAIL_TO_PASS + up to `max_p2p` PASS_TO_PASS tests from the same test file(s)."""
    f2p_files = sorted({t.split("::", 1)[0] for t in f2p if "::" in t or t.endswith(".py")})
    same_file_p2p = [t for t in p2p if t.split("::", 1)[0] in f2p_files and t not in f2p]
    other_p2p = [t for t in p2p if t not in same_file_p2p and t not in f2p]
    chosen_p2p = (same_file_p2p + other_p2p)[:max_p2p]
    return list(f2p) + chosen_p2p, f2p_files


async def verify_instance_in_bwrap(
    row: dict[str, Any],
    repo_dir: Path,
    sem: asyncio.Semaphore,
    timeout_s: float = 15.0,
) -> dict[str, Any] | None:
    """Verify inside bwrap that clean HEAD passes and buggy patch fails."""
    f2p = list(row.get("FAIL_TO_PASS") or [])
    p2p = list(row.get("PASS_TO_PASS") or [])
    patch = str(row.get("patch") or "")
    problem = str(row.get("problem_statement") or "").strip()

    if len(problem) < 80 or not (1 <= len(f2p) <= 25) or len(patch) > 12000:
        return None
    mod_files = _patch_files(patch)
    if not mod_files or any(is_test_relpath(p) for p in mod_files):
        return None

    verify_tests, test_files = _select_verify_tests(f2p, p2p, max_p2p=18)
    pypath = "src:." if (repo_dir / "src").is_dir() else "."
    cmd = build_pytest_cmd(verify_tests, extra_pythonpath=pypath)

    td = Path(tempfile.mkdtemp(prefix="verify_realswe_"))
    try:
        # Stage 1: Clean HEAD (gold) MUST PASS inside bwrap
        gold_dir = td / "gold"
        shutil.copytree(
            repo_dir,
            gold_dir,
            ignore=shutil.ignore_patterns(".git", "__pycache__", "*.pyc", ".pytest_cache"),
            symlinks=True,
        )
        py_env = Path("/home/jimmy/anaconda3/envs/dl")
        bwrap_bin = shutil.which("bwrap") or "/usr/bin/bwrap"
        async with sem:
            sh_g = await _exec_shell_in_dir(
                gold_dir, cmd, python_env_dir=py_env, bwrap_path=bwrap_bin, timeout_s=timeout_s
            )
        if sh_g.returncode != 0 or sh_g.timed_out:
            return None

        # Stage 2: Apply bug patch cleanly
        ok_app, _ = apply_unified_patch(gold_dir, patch)
        if not ok_app:
            return None

        # Stage 3: Buggy checkout MUST FAIL FAIL_TO_PASS inside bwrap
        cmd_f2p = build_pytest_cmd(f2p, extra_pythonpath=pypath)
        async with sem:
            sh_b = await _exec_shell_in_dir(
                gold_dir, cmd_f2p, python_env_dir=py_env, bwrap_path=bwrap_bin, timeout_s=timeout_s
            )
        if sh_b.returncode == 0 or sh_b.timed_out:
            return None
    finally:
        shutil.rmtree(td, ignore_errors=True)

    slug = str(row["repo"]).split("/", 1)[1]
    return {
        "task_id": f"realswe_{row['instance_id']}",
        "instance_id": str(row["instance_id"]),
        "domain": "real_swe",
        "repo": str(row["repo"]),
        "repo_slug": slug,
        "repo_local_path": str(repo_dir.resolve()),
        "pythonpath": pypath,
        "problem_statement": problem,
        "bug_patch": patch,
        "affected_files": mod_files,
        "fail_to_pass": f2p,
        "verify_tests": verify_tests,
        "test_files_hint": test_files[:4],
    }


async def build_split(
    ds_by_repo: dict[str, list[dict[str, Any]]],
    repos: list[str],
    repos_dir: Path,
    *,
    target_per_repo: int,
    max_candidates_per_repo: int,
    max_total: int,
    concurrency: int,
    seed: int,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    sem = asyncio.Semaphore(concurrency)
    verified: list[dict[str, Any]] = []

    for repo_full in repos:
        if len(verified) >= max_total:
            break
        rows = list(ds_by_repo.get(repo_full, []))
        # Filter quickly before cloning
        eligible = [
            r
            for r in rows
            if len((r.get("problem_statement") or "").strip()) >= 80
            and 1 <= len(r.get("FAIL_TO_PASS") or []) <= 25
            and len(r.get("patch") or "") <= 12000
            and _patch_files(r.get("patch") or "")
            and not any(is_test_relpath(p) for p in _patch_files(r.get("patch") or ""))
        ]
        if not eligible:
            print(f"  [SKIP] {repo_full}: 0 eligible rows with problem_statement", flush=True)
            continue

        repo_dir = _clone_repo(repo_full, repos_dir)
        if repo_dir is None:
            continue

        rng.shuffle(eligible)
        cands = eligible[:max_candidates_per_repo]

        # Probe first 3 to fail-fast if repo has missing deps on Python 3.12
        probe = await asyncio.gather(*[verify_instance_in_bwrap(r, repo_dir, sem) for r in cands[:3]])
        repo_ok = [x for x in probe if x is not None]
        if not repo_ok:
            print(f"  [DROP] {repo_full}: 0/3 probe passed Py3.12 bwrap pytest check", flush=True)
            continue

        # Verify remaining candidates in batches until we hit target_per_repo
        rest = cands[3:]
        batch_sz = concurrency
        for i in range(0, len(rest), batch_sz):
            if len(repo_ok) >= target_per_repo:
                break
            batch = rest[i : i + batch_sz]
            res = await asyncio.gather(*[verify_instance_in_bwrap(r, repo_dir, sem) for r in batch])
            repo_ok.extend(x for x in res if x is not None)

        kept = repo_ok[:target_per_repo]
        verified.extend(kept)
        print(
            f"  [VERIFIED] {repo_full:48s} kept={len(kept):3d} (running total={len(verified)})",
            flush=True,
        )
    return verified[:max_total]


async def main_async(args: argparse.Namespace) -> None:
    repos_dir = Path(args.repos_dir)
    repos_dir.mkdir(parents=True, exist_ok=True)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    target_set = set(TRAIN_REPOS) | set(TEST_REPOS)
    assert set(TRAIN_REPOS).isdisjoint(set(TEST_REPOS)), "Train and test repos must be disjoint!"

    print("Loading SWE-bench/SWE-smith-py from local HF cache...", flush=True)
    ds = load_dataset("SWE-bench/SWE-smith-py", split="train")
    by_repo: dict[str, list[dict[str, Any]]] = {r: [] for r in target_set}
    for row in ds:
        rp = row.get("repo")
        if rp in by_repo:
            by_repo[rp].append(row)

    print("=== Building Verified Real-World OSS SWE Train Split ===", flush=True)
    train_tasks = await build_split(
        by_repo,
        TRAIN_REPOS,
        repos_dir,
        target_per_repo=args.train_per_repo,
        max_candidates_per_repo=args.train_per_repo * 2 + 12,
        max_total=args.max_train,
        concurrency=args.concurrency,
        seed=42,
    )

    print("=== Building Verified Held-Out Real-World OSS SWE Test Split ===", flush=True)
    test_tasks = await build_split(
        by_repo,
        TEST_REPOS,
        repos_dir,
        target_per_repo=args.test_per_repo,
        max_candidates_per_repo=args.test_per_repo * 2 + 12,
        max_total=args.max_test,
        concurrency=args.concurrency,
        seed=43,
    )

    tr_repos = {t["repo"] for t in train_tasks}
    te_repos = {t["repo"] for t in test_tasks}
    tr_ids = {t["instance_id"] for t in train_tasks}
    te_ids = {t["instance_id"] for t in test_tasks}
    assert tr_repos.isdisjoint(te_repos), f"Repo overlap: {tr_repos & te_repos}"
    assert tr_ids.isdisjoint(te_ids), f"ID overlap: {tr_ids & te_ids}"

    train_p = out_dir / "train_real_swe.jsonl"
    test_p = out_dir / "test_real_swe.jsonl"
    with train_p.open("w", encoding="utf-8") as f:
        for t in train_tasks:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    with test_p.open("w", encoding="utf-8") as f:
        for t in test_tasks:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")

    summary = {
        "train_count": len(train_tasks),
        "train_repos": sorted(tr_repos),
        "test_count": len(test_tasks),
        "test_repos": sorted(te_repos),
        "repo_overlap": 0,
    }
    print("\n=== REAL SWE DATASET SUMMARY ===")
    print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Build 3-stage bwrap-verified real OSS SWE datasets")
    p.add_argument("--repos-dir", default=str(DEFAULT_REPOS_DIR))
    p.add_argument("--out-dir", default="/home/jimmy/Documents/Github/tinker-math-rl/data/swe")
    p.add_argument("--train-per-repo", type=int, default=30)
    p.add_argument("--test-per-repo", type=int, default=12)
    p.add_argument("--max-train", type=int, default=240)
    p.add_argument("--max-test", type=int, default=44)
    p.add_argument("--concurrency", type=int, default=10)
    asyncio.run(main_async(p.parse_args()))


if __name__ == "__main__":
    main()
