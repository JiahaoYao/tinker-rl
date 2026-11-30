"""Build Scaled Phase 5 Real-World Open-Source Python SWE Datasets (`SWE-bench/SWE-smith-py`).

Expands Phase 4's 8 train repos (240 tasks) -> 16-20 verified real OSS train repos (500-650 tasks)
in `data/swe/train_real_swe_v5.jsonl`, PLUS builds a NEW completely disjoint harder held-out test
split `data/swe/test_real_swe_v5_hard.jsonl` (32-44 tasks across 4 new unseen repos) while keeping
Phase 4's `data/swe/test_real_swe.jsonl` (44 tasks across pygments, marshmallow, tenacity, iniconfig)
100% UNTOUCHED for exact apples-to-apples Phase 4 vs Phase 5 benchmarking!

Strict 0% Repo & Instance-ID Overlap across:
  1. `PHASE5_TRAIN_REPOS` (24 candidate pure-Python OSS repos -> ~16-20 pass Py3.12 bwrap pytest)
  2. `PHASE4_HELD_OUT_REPOS` (pygments, marshmallow, tenacity, iniconfig — NEVER touched for train!)
  3. `PHASE5_HARD_TEST_REPOS` (6 candidate NEW unseen repos -> 4 pass Py3.12 bwrap pytest)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

from datasets import load_dataset

REPO_ROOT = Path("/home/jimmy/Documents/Github/tinker-math-rl")
sys.path.insert(0, str(REPO_ROOT / "src"))

from build_real_swe import build_split, _patch_files  # noqa: E402
from real_swe_env import DEFAULT_REPOS_DIR  # noqa: E402

# Phase 4 held-out test repos — PERMANENTLY RESERVED (0% train leakage!)
PHASE4_HELD_OUT_REPOS = [
    "swesmith/pygments__pygments.27649ebb",
    "swesmith/marshmallow-code__marshmallow.9716fc62",
    "swesmith/jd__tenacity.0d40e76f",
    "swesmith/pytest-dev__iniconfig.16793ead",
]

# Phase 5 expanded train repos (Phase 4's 8 verified train repos + 16 diverse new OSS repos)
PHASE5_TRAIN_REPOS = [
    # Existing 8 Phase 4 verified train repos
    "swesmith/tobymao__sqlglot.036601ba",
    "swesmith/lepture__mistune.bf54ef67",
    "swesmith/pallets__click.fde47b4b",
    "swesmith/davidhalter__parso.338a5760",
    "swesmith/andialbrecht__sqlparse.e57923b3",
    "swesmith/pyparsing__pyparsing.533adf47",
    "swesmith/kayak__pypika.1c9646f0",
    "swesmith/tkrajina__gpxpy.09fc46b3",
    # New Phase 5 pure-Python & scientific OSS train repos (disjoint from all test splits)
    "swesmith/pallets__jinja.ada0a9a6",
    "swesmith/bottlepy__bottle.a8dfef30",
    "swesmith/seperman__deepdiff.ed252022",
    "swesmith/mahmoud__glom.fb3c4e76",
    "swesmith/pylint-dev__astroid.b114f6b5",
    "swesmith/pydata__patsy.a5d16484",
    "swesmith/encode__starlette.db5063c2",
    "swesmith/benoitc__gunicorn.bacbf8aa",
    "swesmith/tox-dev__pipdeptree.c31b6418",
    "swesmith/pydicom__pydicom.7d361b3d",
    "swesmith/python-openxml__python-docx.0cf6d71f",
    "swesmith/scanny__python-pptx.278b47b1",
    "swesmith/pdfminer__pdfminer.six.1a8bd2f7",
    "swesmith/cantools__cantools.0c6a7871",
    "swesmith/python-trio__trio.cfbbe2c1",
    "swesmith/paramiko__paramiko.23f92003",
]

# Phase 5 NEW completely unseen held-out test repos (disjoint from both Train and Phase 4 Test!)
PHASE5_HARD_TEST_REPOS = [
    "swesmith/pyasn1__pyasn1.0f07d724",
    "swesmith/oauthlib__oauthlib.1fd52536",
    "swesmith/arrow-py__arrow.1d70d009",
    "swesmith/Suor__funcy.207a7810",
    "swesmith/tweepy__tweepy.91a41c6e",
    "swesmith/graphql-python__graphene.82903263",
]


def _prioritize_harder_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Sort rows so multi-file and larger non-trivial patches are sampled preferentially."""
    def _score(r: dict[str, Any]) -> tuple[int, int]:
        files = _patch_files(r.get("patch") or "")
        multi = 1 if len(files) >= 2 else 0
        f2p_n = len(r.get("FAIL_TO_PASS") or [])
        return (multi, min(f2p_n, 10))
    # Keep diversity: interleave multi-file/harder rows at the front
    hard = [r for r in rows if _score(r)[0] == 1]
    single = [r for r in rows if _score(r)[0] == 0]
    return hard + single


async def main_async(args: argparse.Namespace) -> None:
    repos_dir = Path(args.repos_dir)
    repos_dir.mkdir(parents=True, exist_ok=True)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    s_train = set(PHASE5_TRAIN_REPOS)
    s_p4_test = set(PHASE4_HELD_OUT_REPOS)
    s_p5_test = set(PHASE5_HARD_TEST_REPOS)
    assert s_train.isdisjoint(s_p4_test), "Train overlaps Phase 4 test!"
    assert s_train.isdisjoint(s_p5_test), "Train overlaps Phase 5 test!"
    assert s_p4_test.isdisjoint(s_p5_test), "Phase 4 test overlaps Phase 5 test!"

    target_set = s_train | s_p5_test
    print("Loading SWE-bench/SWE-smith-py from local HF cache...", flush=True)
    ds = load_dataset("SWE-bench/SWE-smith-py", split="train")
    by_repo: dict[str, list[dict[str, Any]]] = {r: [] for r in target_set}
    for row in ds:
        rp = row.get("repo")
        if rp in by_repo:
            by_repo[rp].append(row)

    # Preserve existing 240 verified Phase 4 train tasks first, then add new tasks/repos
    existing_train_p = out_dir / "train_real_swe.jsonl"
    existing_tasks: list[dict[str, Any]] = []
    existing_ids: set[str] = set()
    existing_counts: dict[str, int] = {}
    if existing_train_p.is_file() and not args.rebuild_existing:
        for line in existing_train_p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            t = json.loads(line)
            if t["repo"] in s_train:
                existing_tasks.append(t)
                existing_ids.add(t["instance_id"])
                existing_counts[t["repo"]] = existing_counts.get(t["repo"], 0) + 1
        print(
            f"Loaded {len(existing_tasks)} pre-verified Phase 4 train tasks across {len(existing_counts)} repos.",
            flush=True,
        )

    # Filter out already-included instance_ids from by_repo for train
    new_train_repos: list[str] = []
    train_by_repo: dict[str, list[dict[str, Any]]] = {}
    for rp in PHASE5_TRAIN_REPOS:
        already = existing_counts.get(rp, 0)
        if already >= args.train_per_repo:
            continue
        rem = [r for r in by_repo.get(rp, []) if str(r.get("instance_id")) not in existing_ids]
        train_by_repo[rp] = _prioritize_harder_rows(rem)
        new_train_repos.append(rp)

    print(f"=== Verifying {len(new_train_repos)} Additional Train Repos ===", flush=True)
    added_train = await build_split(
        train_by_repo,
        new_train_repos,
        repos_dir,
        target_per_repo=args.train_per_repo,
        max_candidates_per_repo=args.train_per_repo * 2 + 12,
        max_total=max(0, args.max_train - len(existing_tasks)),
        concurrency=args.concurrency,
        seed=501,
    )
    all_train = existing_tasks + added_train

    print("=== Verifying Phase 5 NEW Held-Out Hard Test Split ===", flush=True)
    test_by_repo = {rp: _prioritize_harder_rows(by_repo.get(rp, [])) for rp in PHASE5_HARD_TEST_REPOS}
    hard_test = await build_split(
        test_by_repo,
        PHASE5_HARD_TEST_REPOS,
        repos_dir,
        target_per_repo=args.test_per_repo,
        max_candidates_per_repo=args.test_per_repo * 2 + 14,
        max_total=args.max_test,
        concurrency=args.concurrency,
        seed=502,
    )

    # Final strict anti-leakage assertions against Phase 4 test as well
    p4_test_ids: set[str] = set()
    p4_test_repos: set[str] = set()
    p4_test_p = out_dir / "test_real_swe.jsonl"
    if p4_test_p.is_file():
        for line in p4_test_p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                t = json.loads(line)
                p4_test_ids.add(t["instance_id"])
                p4_test_repos.add(t["repo"])

    tr_repos = {t["repo"] for t in all_train}
    tr_ids = {t["instance_id"] for t in all_train}
    te_repos = {t["repo"] for t in hard_test}
    te_ids = {t["instance_id"] for t in hard_test}

    assert tr_repos.isdisjoint(te_repos), f"Train/P5-test repo overlap: {tr_repos & te_repos}"
    assert tr_ids.isdisjoint(te_ids), f"Train/P5-test id overlap: {tr_ids & te_ids}"
    assert tr_repos.isdisjoint(p4_test_repos), f"Train/P4-test repo overlap: {tr_repos & p4_test_repos}"
    assert tr_ids.isdisjoint(p4_test_ids), f"Train/P4-test id overlap: {tr_ids & p4_test_ids}"
    assert te_repos.isdisjoint(p4_test_repos), f"P5-test/P4-test repo overlap: {te_repos & p4_test_repos}"

    train_out = out_dir / "train_real_swe_v5.jsonl"
    test_out = out_dir / "test_real_swe_v5_hard.jsonl"
    with train_out.open("w", encoding="utf-8") as f:
        for t in all_train:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    with test_out.open("w", encoding="utf-8") as f:
        for t in hard_test:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")

    multi_tr = sum(1 for t in all_train if len(t.get("affected_files") or []) >= 2)
    multi_te = sum(1 for t in hard_test if len(t.get("affected_files") or []) >= 2)
    summary = {
        "train_v5_count": len(all_train),
        "train_v5_repos_count": len(tr_repos),
        "train_v5_multi_file": multi_tr,
        "train_v5_repos": sorted(tr_repos),
        "test_v5_hard_count": len(hard_test),
        "test_v5_hard_repos_count": len(te_repos),
        "test_v5_hard_multi_file": multi_te,
        "test_v5_hard_repos": sorted(te_repos),
        "phase4_test_preserved_count": len(p4_test_ids),
        "zero_overlap_verified": True,
    }
    (out_dir / "real_swe_v5_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== PHASE 5 REAL SWE DATASET SUMMARY ===")
    print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Phase 5 Expanded Real-World OSS SWE Dataset")
    ap.add_argument("--repos-dir", default=str(DEFAULT_REPOS_DIR))
    ap.add_argument("--out-dir", default="/home/jimmy/Documents/Github/tinker-math-rl/data/swe")
    ap.add_argument("--train-per-repo", type=int, default=32)
    ap.add_argument("--test-per-repo", type=int, default=10)
    ap.add_argument("--max-train", type=int, default=620)
    ap.add_argument("--max-test", type=int, default=40)
    ap.add_argument("--concurrency", type=int, default=10)
    ap.add_argument("--rebuild-existing", action="store_true")
    asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    main()
