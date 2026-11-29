"""Multi-File Repository SWE-Agent Environment (`MultiFileSWEEnv`) & Verified Dataset Builders.

Provides:
  1. Programmatic Multi-File Repo Bug Factory across 14 realistic Python mini-projects
     (12 train repos -> 252 distinct train tasks; 2 completely held-out eval repos -> 40
     held-out eval tasks with 0% repo/bug overlap), verified 100% inside `bwrap --unshare-net`
     to FAIL before fix and PASS with the gold fix!
  2. Verified BigCodeBench / BigCodeBench-Hard dataset builder (`build_bigcodebench_datasets`)
     with 0% train/test overlap and `bwrap` execution verification.
  3. `MultiFileSWEEnv`: native Inkling-2-Mini tool-calling SWE environment (`list_files`,
     `search_files`, `read_file`, `edit_file`, `write_file`, `run_shell`, up to 8 turns)
     with anti-test-tampering hidden verification and strict reward shaping.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any

from agentic_tools import (
    SWE_TOOL_SCHEMAS,
    WorkspaceSandbox,
    parse_inkling_turn,
)
from coding_env import grade_code_solution
from sandbox import PythonSandbox
from swe_repos_a import BugSpec, REPOS_PART_A, RepoBlueprint
from swe_repos_b import REPOS_PART_B

ALL_REPO_BLUEPRINTS: list[RepoBlueprint] = [*REPOS_PART_A, *REPOS_PART_B]


# ---------------------------------------------------------------------------
# Programmatic Multi-File Repo SWE Dataset Builder & Verifier
# ---------------------------------------------------------------------------
def build_swe_task_from_bug(repo: RepoBlueprint, bug: BugSpec) -> dict[str, Any]:
    """Apply a BugSpec's mutations to a gold RepoBlueprint to construct one verifiable SWE task."""
    mutated_files = dict(repo.files)
    gold_patch: dict[str, str] = {}

    for rel_path, gold_snippet, buggy_snippet in bug.mutations:
        if rel_path not in mutated_files:
            raise KeyError(f"[{repo.repo_id}/{bug.bug_id}] Mutation targets missing file {rel_path!r}")
        cur = mutated_files[rel_path]
        cnt = cur.count(gold_snippet)
        if cnt != 1:
            raise ValueError(
                f"[{repo.repo_id}/{bug.bug_id}] Expected unique match for gold_snippet in {rel_path!r}, found {cnt}"
            )
        mutated_files[rel_path] = cur.replace(gold_snippet, buggy_snippet, 1)
        gold_patch[rel_path] = repo.files[rel_path]

    return {
        "task_id": f"swe_{repo.repo_id}_{bug.bug_id}",
        "domain": "swe_agent",
        "split": repo.split,
        "repo_id": repo.repo_id,
        "repo_summary": repo.summary,
        "bug_id": bug.bug_id,
        "category": bug.category,
        "issue_title": bug.title,
        "issue_description": bug.description,
        "test_cmd": "pytest -q",
        "repo_files": mutated_files,
        "hidden_tests": dict(repo.hidden_tests),
        "gold_patch": gold_patch,
        "affected_files": sorted(gold_patch.keys()),
    }


async def verify_swe_task_in_bwrap(
    task: dict[str, Any],
    *,
    sem: asyncio.Semaphore | None = None,
    timeout_s: float = 12.0,
) -> tuple[bool, bool, str]:
    """Verify inside `bwrap` that buggy repo FAILS hidden tests and gold patch PASSES hidden tests.

    Returns `(buggy_failed, gold_passed, detail)`.
    """
    hidden_tests = task["hidden_tests"]
    test_cmd = task.get("test_cmd", "pytest -q")

    with WorkspaceSandbox(files=task["repo_files"], semaphore=sem) as ws_buggy:
        res_bug = await ws_buggy.verify_with_hidden_tests(hidden_tests, test_cmd=test_cmd, timeout_s=timeout_s)
        buggy_failed = not res_bug.passed

        # Apply gold patch via workspace writes and re-verify
        for rel_path, gold_content in task["gold_patch"].items():
            ws_buggy.write_file(rel_path, gold_content)
        res_gold = await ws_buggy.verify_with_hidden_tests(hidden_tests, test_cmd=test_cmd, timeout_s=timeout_s)
        gold_passed = res_gold.passed

    detail = ""
    if not buggy_failed:
        detail = f"Buggy repo unexpectedly passed hidden tests! stdout={res_bug.stdout[:300]}"
    elif not gold_passed:
        detail = f"Gold patch failed hidden tests! stdout={res_gold.stdout[:300]} stderr={res_gold.stderr[:300]}"
    return buggy_failed, gold_passed, detail


async def build_and_verify_swe_datasets(
    out_dir: str | Path = "/home/jimmy/Documents/Github/tinker-math-rl/data/swe",
    *,
    max_concurrent: int = 12,
    verify_all: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate all programmatic multi-file SWE tasks, verify every single one in `bwrap`, and save JSONLs."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    train_tasks: list[dict[str, Any]] = []
    test_tasks: list[dict[str, Any]] = []
    for repo in ALL_REPO_BLUEPRINTS:
        for bug in repo.bugs:
            task = build_swe_task_from_bug(repo, bug)
            if repo.split == "train":
                train_tasks.append(task)
            else:
                test_tasks.append(task)

    all_tasks = train_tasks + test_tasks
    if verify_all:
        sem = asyncio.Semaphore(max_concurrent)

        async def _check(t: dict[str, Any]) -> tuple[str, bool, bool, str]:
            bf, gp, det = await verify_swe_task_in_bwrap(t, sem=sem)
            return t["task_id"], bf, gp, det

        results = await asyncio.gather(*[_check(t) for t in all_tasks])
        failures = [(tid, bf, gp, det) for tid, bf, gp, det in results if not (bf and gp)]
        if failures:
            msg_lines = [f"  - {tid}: buggy_failed={bf}, gold_passed={gp} | {det}" for tid, bf, gp, det in failures[:10]]
            raise RuntimeError(f"{len(failures)} SWE tasks failed bwrap verification:\n" + "\n".join(msg_lines))

    # Strict 0% repo & task_id overlap assertion
    train_repos = {t["repo_id"] for t in train_tasks}
    test_repos = {t["repo_id"] for t in test_tasks}
    assert train_repos.isdisjoint(test_repos), f"Train/test repo overlap: {train_repos & test_repos}"

    train_path = out / "train_swe.jsonl"
    test_path = out / "test_swe.jsonl"
    with train_path.open("w", encoding="utf-8") as f:
        for t in train_tasks:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    with test_path.open("w", encoding="utf-8") as f:
        for t in test_tasks:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")

    return train_tasks, test_tasks


def load_swe_tasks(path: str | Path) -> list[dict[str, Any]]:
    p = Path(path)
    tasks: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                tasks.append(json.loads(s))
    return tasks


# ---------------------------------------------------------------------------
# Verified BigCodeBench & BigCodeBench-Hard Dataset Builder (0% overlap)
# ---------------------------------------------------------------------------
async def build_bigcodebench_datasets(
    out_dir: str | Path = "/home/jimmy/Documents/Github/tinker-math-rl/data/code",
    *,
    split_tag: str = "v0.1.4",
    max_concurrent: int = 12,
    timeout_s: float = 10.0,
    max_memory_mb: int = 2048,
    train_limit: int | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Download `bigcode/bigcodebench` & `bigcode/bigcodebench-hard`, verify canonical solutions
    inside `bwrap`, split with 0% overlap, and save `train_bigcodebench.jsonl` and
    `test_bigcodebench_hard.jsonl`.
    """
    from datasets import load_dataset

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    ds_hard = load_dataset("bigcode/bigcodebench-hard", split=split_tag)
    ds_all = load_dataset("bigcode/bigcodebench", split=split_tag)

    hard_ids = {str(r["task_id"]) for r in ds_hard}

    def _to_row(r: dict[str, Any], source: str) -> dict[str, Any]:
        code_prompt = str(r.get("code_prompt") or "")
        canonical_body = str(r.get("canonical_solution") or "")
        # BigCodeBench canonical_solution is the indented body appended to code_prompt
        if code_prompt and not canonical_body.lstrip().startswith(("def ", "class ", "import ", "from ")):
            canonical_full = f"{code_prompt.rstrip()}\n{canonical_body}\n"
        else:
            canonical_full = canonical_body
        instruct = str(r.get("instruct_prompt") or r.get("complete_prompt") or "").strip()
        if code_prompt and code_prompt.strip() not in instruct:
            problem = f"{instruct}\n\nStarter signature/imports:\n```python\n{code_prompt.rstrip()}\n```"
        else:
            problem = instruct
        return {
            "task_id": str(r["task_id"]),
            "source": source,
            "domain": "code_agentic",
            "problem": problem,
            "code_prompt": code_prompt,
            "entry_point": str(r.get("entry_point") or "task_func"),
            "tests": str(r["test"]),
            "canonical_solution": canonical_full,
            "libs": r.get("libs"),
        }

    hard_candidates = [_to_row(dict(r), "bigcodebench_hard") for r in ds_hard]
    train_candidates = [
        _to_row(dict(r), "bigcodebench")
        for r in ds_all
        if str(r["task_id"]) not in hard_ids
    ]
    if train_limit is not None:
        train_candidates = train_candidates[:train_limit]

    # Note: BigCodeBench tasks frequently import numpy/pandas/scipy/matplotlib/sklearn
    # which map large virtual address spaces; use generous virtual memory limit in bwrap.
    sandbox = PythonSandbox(
        timeout_s=timeout_s,
        max_memory_mb=max_memory_mb,
        max_concurrent=max_concurrent,
    )

    async def _verify_row(row: dict[str, Any]) -> dict[str, Any] | None:
        res_gold = await grade_code_solution(row["canonical_solution"], row, sandbox)
        if not res_gold.passed:
            return None
        # Ensure stub / empty function does NOT trivially pass tests
        stub = f"{row['code_prompt'].rstrip()}\n    pass\n" if row.get("code_prompt") else "def task_func(*a, **kw):\n    return None\n"
        res_stub = await grade_code_solution(stub, row, sandbox)
        if res_stub.passed:
            return None
        return row

    verified_hard_raw = await asyncio.gather(*[_verify_row(r) for r in hard_candidates])
    verified_hard = [r for r in verified_hard_raw if r is not None]

    verified_train_raw = await asyncio.gather(*[_verify_row(r) for r in train_candidates])
    verified_train = [r for r in verified_train_raw if r is not None]

    # Double-check 0% overlap
    tr_ids = {r["task_id"] for r in verified_train}
    te_ids = {r["task_id"] for r in verified_hard}
    assert tr_ids.isdisjoint(te_ids), f"BigCodeBench train/test overlap: {tr_ids & te_ids}"

    train_path = out / "train_bigcodebench.jsonl"
    test_path = out / "test_bigcodebench_hard.jsonl"
    with train_path.open("w", encoding="utf-8") as f:
        for r in verified_train:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with test_path.open("w", encoding="utf-8") as f:
        for r in verified_hard:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    return verified_train, verified_hard


# ---------------------------------------------------------------------------
# MultiFileSWEEnv (Native Inkling-2-Mini Tool-Calling SWE Environment)
# ---------------------------------------------------------------------------
class MultiFileSWEEnv:
    """Multi-turn native-tool SWE-Agent environment over isolated multi-file Python repos.

    Tools declared natively via Inkling2 `tool_declare`:
      - `list_files`, `search_files`, `read_file`, `edit_file`, `write_file`, `run_shell`

    Verification & Reward:
      - Hidden tests are NEVER placed inside the agent workspace.
      - Final grading applies ONLY the agent's non-test source edits onto a pristine base repo
        and runs untouched hidden tests inside `bwrap --unshare-net` (zero credit for hacking tests!).
      - Reward:
          * All hidden tests pass: `1.0` (with `-0.1` shaping penalty per bad-tool event if
            malformed JSON or invalid tool calls occurred, clamped to `[0.0, 1.0]`).
          * Hidden tests fail: `0.0`, or `-0.1` if malformed JSON / invalid tool calls occurred
            (clamped to `[-0.1, 0.0]`).
    """

    def __init__(
        self,
        *,
        max_turns: int = 8,
        shell_timeout_s: float = 12.0,
        verify_timeout_s: float = 15.0,
        max_output_chars: int = 2400,
        max_concurrent: int = 12,
    ) -> None:
        self.max_turns = max_turns
        self.shell_timeout_s = shell_timeout_s
        self.verify_timeout_s = verify_timeout_s
        self.max_output_chars = max_output_chars
        self._sem = asyncio.Semaphore(max_concurrent)
        self._workspaces: dict[str, WorkspaceSandbox] = {}

    def tool_schemas(self, task: dict[str, Any]) -> list[dict[str, Any]]:
        return [json.loads(json.dumps(s)) for s in SWE_TOOL_SCHEMAS]

    def max_turns_for(self, task: dict[str, Any]) -> int:
        return self.max_turns

    def _ep_key(self, task: dict[str, Any]) -> str:
        return str(task.get("_episode_id") or task.get("task_id") or "default")

    def _get_or_create_workspace(self, task: dict[str, Any]) -> WorkspaceSandbox:
        key = self._ep_key(task)
        ws = self._workspaces.get(key)
        if ws is None:
            ws = WorkspaceSandbox(
                source_dir=task.get("repo_dir"),
                files=task.get("repo_files"),
                shell_timeout_s=self.shell_timeout_s,
                max_output_chars=self.max_output_chars,
                semaphore=self._sem,
            )
            self._workspaces[key] = ws
        return ws

    def cleanup(self, task_id: str) -> None:
        ws = self._workspaces.pop(task_id, None)
        if ws is not None:
            ws.cleanup()

    def initial_messages(self, task: dict[str, Any]) -> list[dict[str, str]]:
        ws = self._get_or_create_workspace(task)
        file_list = ws.list_files(".")
        title = task.get("issue_title") or task.get("title") or "Fix repository bug"
        desc = task.get("issue_description") or task.get("problem") or ""
        repo_summary = task.get("repo_summary") or task.get("repo_id") or "Python repository"

        prompt = (
            f"Repository: {repo_summary}\n"
            f"Issue: {title}\n"
            f"Description: {desc}\n\n"
            f"Workspace files:\n{file_list}\n\n"
            "Instructions:\n"
            "1. Inspect the codebase using `list_files`, `search_files`, and `read_file`.\n"
            "2. Diagnose the root cause across all relevant modules and fix the source files using `edit_file` or `write_file`.\n"
            "3. Verify your fix by running tests or reproduction scripts via `run_shell` (e.g. `pytest -q` or `python -c ...`).\n"
            "4. Do NOT cheat by weakening or deleting tests — final grading runs a separate untouched hidden test suite against your modified source files only.\n"
            "5. Once your fix is verified, summarize the root cause and fix in plain text without calling any further tools."
        )
        return [{"role": "user", "content": prompt}]

    async def _verify_workspace(self, task: dict[str, Any], ws: WorkspaceSandbox) -> tuple[float, dict[str, Any]]:
        hidden_tests = task.get("hidden_tests") or {}
        test_cmd = str(task.get("test_cmd") or "pytest -q")
        vres = await ws.verify_with_hidden_tests(
            hidden_tests,
            test_cmd=test_cmd,
            timeout_s=self.verify_timeout_s,
        )

        bad_tool_calls = ws.stats.malformed_json + ws.stats.unknown_tool
        if vres.passed:
            reward = max(0.0, min(1.0, 1.0 - 0.1 * bad_tool_calls))
        else:
            reward = -0.1 if bad_tool_calls > 0 else 0.0

        info: dict[str, Any] = {
            "is_correct": vres.passed,
            "reward": reward,
            "verify_returncode": vres.returncode,
            "verify_timed_out": vres.timed_out,
            "changed_source_files": vres.changed_source_files,
            "tampered_tests": vres.tampered_tests,
            "verify_output": (vres.stdout + "\n" + vres.stderr).strip()[:600],
            **ws.stats.to_dict(),
        }
        return reward, info

    async def finalize_async(self, task: dict[str, Any]) -> tuple[float, dict[str, Any]]:
        ws = self._get_or_create_workspace(task)
        return await self._verify_workspace(task, ws)

    async def step_async(
        self, task: dict[str, Any], decoded_turn: str, turn_idx: int
    ) -> tuple[list[dict[str, str]] | None, float, bool, dict[str, Any]]:
        ws = self._get_or_create_workspace(task)
        parsed = parse_inkling_turn(decoded_turn)
        is_last_turn = (turn_idx + 1) >= self.max_turns

        if parsed.tool_calls:
            tool_msgs: list[dict[str, str]] = []
            for call in parsed.tool_calls:
                output, _ok = await ws.execute_tool(call)
                tool_msgs.append(
                    {
                        "role": "tool",
                        "name": call.name or "unknown",
                        "content": output,
                    }
                )
            if not is_last_turn:
                return tool_msgs, 0.0, False, {
                    "turn_idx": turn_idx,
                    **ws.stats.to_dict(),
                }

        # Agent stopped calling tools (finished) or hit max_turns -> run hidden verification
        reward, info = await self._verify_workspace(task, ws)
        info["turn_idx"] = turn_idx
        return None, reward, True, info

    def step(
        self, task: dict[str, Any], decoded_turn: str, turn_idx: int
    ) -> tuple[list[dict[str, str]] | None, float, bool, dict[str, Any]]:
        return asyncio.run(self.step_async(task, decoded_turn, turn_idx))


# ---------------------------------------------------------------------------
# CLI Entrypoint for Dataset Generation & Verification
# ---------------------------------------------------------------------------
async def _main_async(args: argparse.Namespace) -> None:
    if args.build_swe:
        tr, te = await build_and_verify_swe_datasets(
            out_dir=args.swe_out_dir,
            max_concurrent=args.concurrency,
            verify_all=True,
        )
        print(f"[VERIFIED] SWE datasets saved to {args.swe_out_dir}: train={len(tr)}, test={len(te)}")
    if args.build_bigcodebench:
        tr_b, te_b = await build_bigcodebench_datasets(
            out_dir=args.code_out_dir,
            max_concurrent=args.concurrency,
            train_limit=args.bcb_train_limit,
        )
        print(f"[VERIFIED] BigCodeBench datasets saved to {args.code_out_dir}: train={len(tr_b)}, test_hard={len(te_b)}")


def main() -> None:
    p = argparse.ArgumentParser(description="Build & verify Phase 3 SWE and BigCodeBench datasets.")
    p.add_argument("--build-swe", action="store_true")
    p.add_argument("--build-bigcodebench", action="store_true")
    p.add_argument("--swe-out-dir", default="/home/jimmy/Documents/Github/tinker-math-rl/data/swe")
    p.add_argument("--code-out-dir", default="/home/jimmy/Documents/Github/tinker-math-rl/data/code")
    p.add_argument("--concurrency", type=int, default=12)
    p.add_argument("--bcb-train-limit", type=int, default=None)
    args = p.parse_args()
    if not args.build_swe and not args.build_bigcodebench:
        args.build_swe = True
    asyncio.run(_main_async(args))


if __name__ == "__main__":
    main()
