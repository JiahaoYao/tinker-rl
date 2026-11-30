"""Hard Multi-File SWE-Agent Benchmark Factory & 3-Stage `bwrap` Verifier.

Generates:
  - `data/swe/train_swe_hard.jsonl` (~180 tasks across 10 multi-file train repos)
  - `data/swe/test_swe_hard.jsonl` (40 completely held-out tasks across 4 held-out repos, 0% overlap)

Every generated task is verified inside `bwrap --unshare-net` on 3 strict invariants:
  1. Visible smoke tests (`tests/test_smoke.py`) PASS on the initial repo (no spoon-fed tracebacks!).
  2. Full hidden pytest suite FAILS on the initial repo.
  3. Full hidden pytest suite PASSES 100% after applying `gold_patch` (non-test source files only).
"""

from __future__ import annotations

import argparse
import asyncio
import difflib
import json
import sys
from pathlib import Path
from typing import Any

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from agentic_tools import WorkspaceSandbox
from swe_hard.schema import HardRepoBlueprint, HardTaskSpec


def _count_diff_lines(old_text: str, new_text: str) -> int:
    diff = list(difflib.unified_diff(old_text.splitlines(), new_text.splitlines(), lineterm=""))
    return sum(1 for ln in diff if (ln.startswith("+") and not ln.startswith("+++")) or (ln.startswith("-") and not ln.startswith("---")))


def build_hard_swe_task(repo: HardRepoBlueprint, spec: HardTaskSpec) -> dict[str, Any]:
    """Apply a HardTaskSpec's multi-file mutations to a gold repo to produce one verifiable hard task."""
    initial_files = dict(repo.files)
    gold_patch: dict[str, str] = {}

    for rel_path, gold_snippet, initial_snippet in spec.mutations:
        if rel_path not in initial_files:
            raise KeyError(f"[{repo.repo_id}/{spec.task_id}] Mutation targets missing file {rel_path!r}")
        cur = initial_files[rel_path]
        cnt = cur.count(gold_snippet)
        if cnt != 1:
            raise ValueError(
                f"[{repo.repo_id}/{spec.task_id}] Expected unique match for gold_snippet in {rel_path!r}, found {cnt}.\n"
                f"Snippet head: {gold_snippet[:160]!r}"
            )
        initial_files[rel_path] = cur.replace(gold_snippet, initial_snippet, 1)
        gold_patch[rel_path] = repo.files[rel_path]

    merged_hidden = dict(repo.hidden_tests)
    if spec.extra_hidden_tests:
        merged_hidden.update(spec.extra_hidden_tests)

    patch_diff_lines = sum(
        _count_diff_lines(initial_files[p], gold_patch[p]) for p in gold_patch
    )
    source_loc = sum(
        len(content.splitlines())
        for path, content in repo.files.items()
        if not path.startswith("tests/")
    )

    return {
        "task_id": f"swe_hard_{repo.repo_id}_{spec.task_id}",
        "domain": "swe_agent",
        "split": repo.split,
        "difficulty": "hard",
        "kind": spec.kind,
        "repo_id": repo.repo_id,
        "repo_summary": repo.summary,
        "bug_id": spec.task_id,
        "category": spec.category,
        "issue_title": spec.title,
        "issue_description": spec.description,
        "test_cmd": "pytest -q",
        "smoke_must_pass": bool(spec.smoke_must_pass),
        "repo_files": initial_files,
        "hidden_tests": merged_hidden,
        "gold_patch": gold_patch,
        "affected_files": sorted(gold_patch.keys()),
        "patch_diff_lines": patch_diff_lines,
        "repo_source_loc": source_loc,
    }


async def verify_hard_swe_task_in_bwrap(
    task: dict[str, Any],
    *,
    sem: asyncio.Semaphore | None = None,
    timeout_s: float = 15.0,
) -> tuple[bool, bool, bool, str]:
    """3-stage `bwrap` verification:
      1. smoke_passed: visible smoke tests pass on initial repo
      2. buggy_failed: hidden tests fail on initial repo
      3. gold_passed: hidden tests pass 100% after applying gold_patch
    """
    hidden_tests = task["hidden_tests"]
    test_cmd = task.get("test_cmd", "pytest -q")
    smoke_must_pass = bool(task.get("smoke_must_pass", True))

    with WorkspaceSandbox(files=task["repo_files"], semaphore=sem) as ws:
        # Stage 1: Visible smoke tests alone on initial repo
        smoke_res = await ws.run_shell(test_cmd, timeout_s=timeout_s)
        smoke_passed = (not smoke_res.timed_out) and (smoke_res.returncode == 0)

        # Stage 2: Untouched hidden tests on initial repo (must FAIL)
        res_bug = await ws.verify_with_hidden_tests(hidden_tests, test_cmd=test_cmd, timeout_s=timeout_s)
        buggy_failed = not res_bug.passed

        # Stage 3: Apply gold patch and re-verify hidden tests (must PASS)
        for rel_path, gold_content in task["gold_patch"].items():
            ws.write_file(rel_path, gold_content)
        res_gold = await ws.verify_with_hidden_tests(hidden_tests, test_cmd=test_cmd, timeout_s=timeout_s)
        gold_passed = res_gold.passed

    details: list[str] = []
    if smoke_must_pass and not smoke_passed:
        details.append(f"SMOKE FAILED on initial repo! out={(smoke_res.stdout + smoke_res.stderr)[:350]}")
    if not buggy_failed:
        details.append(f"HIDDEN PASSED unexpectedly on initial repo! out={res_bug.stdout[:350]}")
    if not gold_passed:
        details.append(f"GOLD PATCH FAILED hidden tests! out={(res_gold.stdout + res_gold.stderr)[:500]}")

    ok_smoke = smoke_passed if smoke_must_pass else True
    return ok_smoke, buggy_failed, gold_passed, " | ".join(details)


def load_all_hard_blueprints(*, include_train: bool = True, include_test: bool = True) -> list[HardRepoBlueprint]:
    from swe_hard import get_test_blueprints, get_train_blueprints

    bps: list[HardRepoBlueprint] = []
    if include_train:
        bps.extend(get_train_blueprints())
    if include_test:
        bps.extend(get_test_blueprints())
    return bps


async def build_and_verify_hard_swe_datasets(
    out_dir: str | Path = "/home/jimmy/Documents/Github/tinker-math-rl/data/swe",
    *,
    splits: tuple[str, ...] = ("train", "test"),
    max_concurrent: int = 12,
    verify_all: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    blueprints = load_all_hard_blueprints(
        include_train=("train" in splits),
        include_test=("test" in splits),
    )

    train_tasks: list[dict[str, Any]] = []
    test_tasks: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for repo in blueprints:
        for spec in repo.tasks:
            task = build_hard_swe_task(repo, spec)
            tid = task["task_id"]
            if tid in seen_ids:
                raise ValueError(f"Duplicate task_id: {tid}")
            seen_ids.add(tid)
            if repo.split == "train":
                train_tasks.append(task)
            elif repo.split == "test":
                test_tasks.append(task)
            else:
                raise ValueError(f"Unknown split {repo.split!r} for {repo.repo_id}")

    all_tasks = train_tasks + test_tasks
    if verify_all and all_tasks:
        sem = asyncio.Semaphore(max_concurrent)

        async def _check(t: dict[str, Any]) -> tuple[str, bool, bool, bool, str]:
            sp, bf, gp, det = await verify_hard_swe_task_in_bwrap(t, sem=sem)
            return t["task_id"], sp, bf, gp, det

        results = await asyncio.gather(*[_check(t) for t in all_tasks])
        failures = [
            (tid, sp, bf, gp, det)
            for tid, sp, bf, gp, det in results
            if not (sp and bf and gp)
        ]
        if failures:
            lines = [
                f"  - {tid}: smoke_ok={sp}, buggy_failed={bf}, gold_passed={gp} | {det}"
                for tid, sp, bf, gp, det in failures[:20]
            ]
            raise RuntimeError(
                f"{len(failures)}/{len(all_tasks)} Hard SWE tasks failed bwrap verification:\n"
                + "\n".join(lines)
            )

    if train_tasks and test_tasks:
        train_repos = {t["repo_id"] for t in train_tasks}
        test_repos = {t["repo_id"] for t in test_tasks}
        assert train_repos.isdisjoint(test_repos), f"Train/test repo overlap: {train_repos & test_repos}"
        train_ids = {t["task_id"] for t in train_tasks}
        test_ids = {t["task_id"] for t in test_tasks}
        assert train_ids.isdisjoint(test_ids), f"Train/test task_id overlap: {train_ids & test_ids}"

    if "train" in splits and train_tasks:
        train_path = out / "train_swe_hard.jsonl"
        with train_path.open("w", encoding="utf-8") as f:
            for t in train_tasks:
                f.write(json.dumps(t, ensure_ascii=False) + "\n")

    if "test" in splits and test_tasks:
        test_path = out / "test_swe_hard.jsonl"
        with test_path.open("w", encoding="utf-8") as f:
            for t in test_tasks:
                f.write(json.dumps(t, ensure_ascii=False) + "\n")

    return train_tasks, test_tasks


def main() -> None:
    ap = argparse.ArgumentParser(description="Build & verify Hard Multi-File SWE-Agent datasets.")
    ap.add_argument("--out-dir", default="/home/jimmy/Documents/Github/tinker-math-rl/data/swe")
    ap.add_argument("--splits", nargs="+", default=["train", "test"], choices=["train", "test"])
    ap.add_argument("--concurrency", type=int, default=12)
    ap.add_argument("--no-verify", action="store_true")
    args = ap.parse_args()

    tr, te = asyncio.run(
        build_and_verify_hard_swe_datasets(
            out_dir=args.out_dir,
            splits=tuple(args.splits),
            max_concurrent=args.concurrency,
            verify_all=not args.no_verify,
        )
    )
    print(
        f"[VERIFIED] Hard SWE datasets built in {args.out_dir}: "
        f"train={len(tr)} (repos={len({t['repo_id'] for t in tr})}), "
        f"test={len(te)} (repos={len({t['repo_id'] for t in te})})"
    )
    if tr:
        avg_f = sum(len(t["affected_files"]) for t in tr) / len(tr)
        avg_d = sum(t["patch_diff_lines"] for t in tr) / len(tr)
        print(f"  Train stats: avg_affected_files={avg_f:.2f}, avg_diff_lines={avg_d:.1f}")
    if te:
        avg_f = sum(len(t["affected_files"]) for t in te) / len(te)
        avg_d = sum(t["patch_diff_lines"] for t in te) / len(te)
        print(f"  Test  stats: avg_affected_files={avg_f:.2f}, avg_diff_lines={avg_d:.1f}")


if __name__ == "__main__":
    main()
