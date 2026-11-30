"""Real-World Open-Source Python Repository SWE-Agent Environment (`RealRepoSWEEnv`).

Runs multi-turn native-tool software engineering episodes (`list_files`, `search_files`,
`read_file`, `edit_file`, `write_file`, `run_shell`, 12–16 turns, 32K trajectory budget)
over real GitHub open-source Python repositories sourced from `SWE-bench/SWE-smith-py`
inside `bwrap --unshare-net --unshare-pid`.

Anti-cheat & Integrity Guarantees:
  1. Zero git-history leakage: each episode workspace strips the upstream `.git` directory,
     applies the bug patch, and initializes a fresh single-commit git repo at the buggy state
     so `git diff`/`git status` work naturally while `git log`/`git checkout` CANNOT reveal
     or revert to the gold solution.
  2. Anti-test-tampering verification: at grading time, ONLY the agent's modified non-test
     source files are copied onto a pristine buggy checkout before running the untouched
     `FAIL_TO_PASS` + `PASS_TO_PASS` pytest targets inside `bwrap --unshare-net --unshare-pid`.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from agentic_tools import (
    SWE_TOOL_SCHEMAS,
    ToolCall,
    VerificationResult,
    WorkspaceSandbox,
    _exec_shell_in_dir,
    parse_inkling_turn,
)

DEFAULT_REPOS_DIR = Path("/home/jimmy/Documents/Github/tinker-math-rl/artifacts/real_swe_repos")
CONDA_BIN = "/home/jimmy/anaconda3/envs/dl/bin"

_TEST_PATH_RE = re.compile(r"(^|/)(tests?|testing)(/|$)|(^|/)test_[^/]+\.py$|_test\.py$", re.IGNORECASE)


def is_test_relpath(rel_path: str) -> bool:
    norm = rel_path.replace("\\", "/").lstrip("./")
    return bool(_TEST_PATH_RE.search(norm))


def apply_unified_patch(repo_dir: Path, patch_text: str) -> tuple[bool, str]:
    """Apply a unified diff patch to `repo_dir` via `patch -p1 --batch --forward` (no .git required)."""
    if not patch_text or not patch_text.strip():
        return True, ""
    res = subprocess.run(
        ["patch", "-p1", "--batch", "--forward", "--silent", "--no-backup-if-mismatch"],
        input=patch_text,
        cwd=str(repo_dir),
        capture_output=True,
        text=True,
        timeout=20,
    )
    if res.returncode == 0:
        return True, ""
    # Fallback: git apply if patch had minor fuzz or git binary/rename headers
    res2 = subprocess.run(
        ["git", "apply", "--whitespace=nowarn", "-"],
        input=patch_text,
        cwd=str(repo_dir),
        capture_output=True,
        text=True,
        timeout=20,
    )
    if res2.returncode == 0:
        return True, ""
    return False, (res.stderr + "\n" + res2.stderr).strip()[:400]


def prepare_buggy_repo_copy(
    base_repo_dir: Path,
    bug_patch: str,
    dst_dir: Path,
    *,
    init_clean_git: bool = True,
) -> tuple[bool, str]:
    """Copy a cached repo (excluding `.git`), apply `bug_patch`, and optionally init a clean 1-commit git repo."""
    shutil.copytree(
        base_repo_dir,
        dst_dir,
        ignore=shutil.ignore_patterns(".git", "__pycache__", "*.pyc", ".pytest_cache", ".mypy_cache"),
        symlinks=True,
    )
    ok, err = apply_unified_patch(dst_dir, bug_patch)
    if not ok:
        return False, err

    if init_clean_git:
        # Single clean commit at buggy state so `git diff`/`git status` work without leaking gold history
        subprocess.run(["git", "init", "-q"], cwd=str(dst_dir), check=True, capture_output=True)
        subprocess.run(["git", "config", "user.email", "agent@local"], cwd=str(dst_dir), check=True, capture_output=True)
        subprocess.run(["git", "config", "user.name", "agent"], cwd=str(dst_dir), check=True, capture_output=True)
        subprocess.run(["git", "add", "-A"], cwd=str(dst_dir), check=True, capture_output=True)
        subprocess.run(
            ["git", "commit", "-q", "-m", "workspace snapshot"],
            cwd=str(dst_dir),
            check=True,
            capture_output=True,
        )
    return True, ""


def build_pytest_cmd(test_nodes: list[str], extra_pythonpath: str = "src:.") -> str:
    """Build a deterministic, fast pytest invocation bypassing repo-specific addopts (e.g. --cov)."""
    quoted = " ".join(f"'{t}'" for t in test_nodes)
    return f"PYTHONPATH={extra_pythonpath}:$PYTHONPATH pytest -q -o addopts='' --tb=short {quoted}"


def _collect_modified_non_test_files(ws_root: Path) -> tuple[list[str], list[str]]:
    """Use git status inside the single-commit workspace to list modified/untracked source vs test files."""
    res = subprocess.run(
        ["git", "status", "--porcelain", "-uall"],
        cwd=str(ws_root),
        capture_output=True,
        text=True,
        timeout=10,
    )
    changed_src: list[str] = []
    tampered_tests: list[str] = []
    for raw in res.stdout.splitlines():
        if len(raw) < 4:
            continue
        rel = raw[3:].strip()
        if " -> " in rel:
            rel = rel.split(" -> ", 1)[1].strip()
        rel = rel.strip('"')
        if not rel or rel.startswith(".git/"):
            continue
        if is_test_relpath(rel):
            tampered_tests.append(rel)
        else:
            changed_src.append(rel)
    return sorted(set(changed_src)), sorted(set(tampered_tests))


class RealRepoWorkspace(WorkspaceSandbox):
    """WorkspaceSandbox specialization backed by a real cloned OSS Python repository."""

    def __init__(
        self,
        base_repo_dir: Path,
        bug_patch: str,
        *,
        shell_timeout_s: float = 15.0,
        max_output_chars: int = 2800,
        semaphore: asyncio.Semaphore | None = None,
    ) -> None:
        self.base_repo_dir = Path(base_repo_dir)
        self.bug_patch = bug_patch
        # Create an empty WorkspaceSandbox temp dir first, then populate with clean buggy repo
        super().__init__(
            source_dir=None,
            files=None,
            shell_timeout_s=shell_timeout_s,
            max_output_chars=max_output_chars,
            semaphore=semaphore,
        )
        # Replace empty temp root contents with clean single-commit buggy checkout
        repo_tmp = self.root / "_init_tmp"
        ok, err = prepare_buggy_repo_copy(self.base_repo_dir, self.bug_patch, repo_tmp, init_clean_git=True)
        if not ok:
            self.cleanup()
            raise RuntimeError(f"Failed to prepare buggy real repo {self.base_repo_dir.name}: {err}")
        for child in repo_tmp.iterdir():
            shutil.move(str(child), str(self.root / child.name))
        repo_tmp.rmdir()

    def list_files(self, path: str = ".", max_entries: int = 120) -> str:
        """List files cleanly while hiding `.git` and `__pycache__` noise."""
        try:
            target = self._safe_resolve(path or ".")
        except ValueError as exc:
            return f"Error: {exc}"
        if not target.exists():
            return f"Error: path not found: {path}"
        if target.is_file():
            return path
        items: list[str] = []
        for p in sorted(target.rglob("*")):
            parts = p.relative_to(self.root).parts
            if any(part in (".git", "__pycache__", ".pytest_cache", ".egg-info") or part.endswith(".egg-info") for part in parts):
                continue
            if p.is_file():
                items.append("/".join(parts))
                if len(items) >= max_entries:
                    items.append(f"... (truncated at {max_entries} files; pass a subdirectory path to narrow)")
                    break
        return "\n".join(items) if items else "(empty directory)"

    async def verify_real_repo(
        self,
        test_nodes: list[str],
        *,
        pythonpath: str = "src:.",
        timeout_s: float = 20.0,
    ) -> VerificationResult:
        """Apply ONLY modified non-test source files onto a pristine buggy checkout and run pytest in bwrap."""
        changed_src, tampered_tests = _collect_modified_non_test_files(self.root)
        if not changed_src:
            return VerificationResult(
                passed=False,
                returncode=1,
                stdout="",
                stderr="No non-test source files were modified.",
                timed_out=False,
                changed_source_files=[],
                tampered_tests=tampered_tests,
            )

        verify_dir = Path(tempfile.mkdtemp(prefix="real_swe_verify_"))
        try:
            pristine = verify_dir / "repo"
            ok, err = prepare_buggy_repo_copy(self.base_repo_dir, self.bug_patch, pristine, init_clean_git=False)
            if not ok:
                return VerificationResult(
                    passed=False,
                    returncode=1,
                    stdout="",
                    stderr=f"Failed pristine setup: {err}",
                    timed_out=False,
                    changed_source_files=changed_src,
                    tampered_tests=tampered_tests,
                )

            # Copy ONLY non-test source modifications from agent workspace
            for rel in changed_src:
                src_p = self.root / rel
                dst_p = pristine / rel
                if src_p.is_file():
                    dst_p.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src_p, dst_p)
                elif dst_p.is_file():
                    dst_p.unlink()

            cmd = build_pytest_cmd(test_nodes, extra_pythonpath=pythonpath)
            if self._sem is not None:
                async with self._sem:
                    sh = await _exec_shell_in_dir(
                        pristine,
                        cmd,
                        python_env_dir=self.python_env_dir,
                        bwrap_path=self.bwrap_path,
                        timeout_s=timeout_s,
                    )
            else:
                sh = await _exec_shell_in_dir(
                    pristine,
                    cmd,
                    python_env_dir=self.python_env_dir,
                    bwrap_path=self.bwrap_path,
                    timeout_s=timeout_s,
                )
            return VerificationResult(
                passed=(sh.returncode == 0 and not sh.timed_out),
                returncode=sh.returncode,
                stdout=sh.stdout,
                stderr=sh.stderr,
                timed_out=sh.timed_out,
                changed_source_files=changed_src,
                tampered_tests=tampered_tests,
            )
        finally:
            shutil.rmtree(verify_dir, ignore_errors=True)


def load_real_swe_tasks(path: str | Path) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                tasks.append(json.loads(line))
    return tasks


class RealRepoSWEEnv:
    """Multi-turn native-tool SWE-Agent environment over real open-source Python GitHub repos."""

    def __init__(
        self,
        *,
        repos_dir: Path = DEFAULT_REPOS_DIR,
        max_turns: int = 14,
        shell_timeout_s: float = 15.0,
        verify_timeout_s: float = 25.0,
        max_output_chars: int = 2800,
        max_concurrent: int = 12,
    ) -> None:
        self.repos_dir = Path(repos_dir)
        self.max_turns = max_turns
        self.shell_timeout_s = shell_timeout_s
        self.verify_timeout_s = verify_timeout_s
        self.max_output_chars = max_output_chars
        self._sem = asyncio.Semaphore(max_concurrent)
        self._workspaces: dict[str, RealRepoWorkspace] = {}

    def tool_schemas(self, task: dict[str, Any]) -> list[dict[str, Any]]:
        return [json.loads(json.dumps(s)) for s in SWE_TOOL_SCHEMAS]

    def max_turns_for(self, task: dict[str, Any]) -> int:
        return self.max_turns

    def _ep_key(self, task: dict[str, Any]) -> str:
        return str(task.get("_episode_id") or task.get("task_id") or task.get("instance_id") or "default")

    def _get_or_create_workspace(self, task: dict[str, Any]) -> RealRepoWorkspace:
        key = self._ep_key(task)
        ws = self._workspaces.get(key)
        if ws is None:
            repo_slug = str(task["repo_slug"])
            base_dir = Path(task.get("repo_local_path") or (self.repos_dir / repo_slug))
            ws = RealRepoWorkspace(
                base_repo_dir=base_dir,
                bug_patch=str(task["bug_patch"]),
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
        top_entries = sorted(
            p.name + ("/" if p.is_dir() else "")
            for p in ws.root.iterdir()
            if p.name not in (".git", "__pycache__", ".pytest_cache")
        )
        repo_name = task.get("repo") or task.get("repo_slug") or "Python repository"
        problem = str(task.get("problem_statement") or "").strip()
        pypath = str(task.get("pythonpath") or "src:.")
        hint_files = task.get("test_files_hint") or []
        test_hint = f"\nRelevant test file(s): {', '.join(hint_files)}" if hint_files else ""

        prompt = (
            f"Repository: {repo_name}\n"
            f"Top-level layout: {', '.join(top_entries[:40])}{test_hint}\n\n"
            f"Issue Description:\n{problem}\n\n"
            "Instructions:\n"
            "1. Explore the repository using `list_files`, `search_files`, and `read_file`.\n"
            "2. Reproduce the bug using `run_shell` (e.g. "
            f"`PYTHONPATH={pypath}:$PYTHONPATH pytest -q -o addopts='' <test_file_or_node>`).\n"
            "3. Diagnose the root cause across all relevant source modules and fix it with `edit_file` or `write_file`.\n"
            "4. Verify your patch with `pytest` and inspect `git diff` via `run_shell` to ensure a clean minimal fix.\n"
            "5. Do NOT weaken or delete tests — final grading applies ONLY your non-test source edits onto a pristine repo and runs the untouched test suite.\n"
            "6. Once verified, briefly summarize the root cause and fix in plain text without calling further tools."
        )
        return [{"role": "user", "content": prompt}]

    async def _verify_workspace(self, task: dict[str, Any], ws: RealRepoWorkspace) -> tuple[float, dict[str, Any]]:
        test_nodes = list(task.get("verify_tests") or task.get("fail_to_pass") or [])
        pypath = str(task.get("pythonpath") or "src:.")
        vres = await ws.verify_real_repo(
            test_nodes,
            pythonpath=pypath,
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
                return tool_msgs, 0.0, False, {"turn_idx": turn_idx, **ws.stats.to_dict()}

        reward, info = await self._verify_workspace(task, ws)
        info["turn_idx"] = turn_idx
        return None, reward, True, info

    def step(
        self, task: dict[str, Any], decoded_turn: str, turn_idx: int
    ) -> tuple[list[dict[str, str]] | None, float, bool, dict[str, Any]]:
        return asyncio.run(self.step_async(task, decoded_turn, turn_idx))
