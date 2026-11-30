"""Bespoke Pi CLI / Terminal Coding Agent RL Environment & Verified Dataset Builder.

Provides 100% tool-schema and behavioral fidelity to `@earendil-works/pi-coding-agent`:
  1. `PI_TOOL_SCHEMAS`: exact `pi` CLI tool definitions (`read`, `bash`, `edit`, `write`,
     `grep`, `find`, `ls`), including `edit`'s batched atomic `edits: [{oldText, newText}]`
     semantics (unique match against original file, strict non-overlap check, reverse-offset
     application, and unified diff preview).
  2. `PiTerminalEnv`: full async `AgentEnv` protocol implementation supporting TWO task kinds:
     - `kind == "real_swe"`: real OSS Python repository bugs via `RealRepoWorkspace` with
       clean single-commit buggy checkout, `pi` tools, and anti-test-tampering verification.
     - `kind == "terminal_task"`: realistic multi-file local developer/DevOps/CLI/Git/Log/
       Config/Bugfix workspaces verified inside `bwrap --unshare-net --unshare-pid` via a
       read-only mounted hidden `verify_script` (NEVER exposed to the agent workspace!).
  3. Programmatic 6-archetype terminal dataset factory + balanced real_swe mixer with strict
     0% train/test overlap and 100% `bwrap` initial-FAIL + gold-PASS verification:
     - `data/pi_agent/train_pi_terminal.jsonl`: 180 terminal + 200 real_swe = 380 tasks
     - `data/pi_agent/test_pi_terminal.jsonl`:  24 terminal +  24 real_swe =  48 tasks
"""

from __future__ import annotations

import argparse
import asyncio
import difflib
import fnmatch
import json
import math
import os
import random
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from agentic_tools import (
    ShellResult,
    ToolCall,
    ToolStats,
    VerificationResult,
    WorkspaceSandbox,
    _build_bwrap_shell_cmd,
    _exec_shell_in_dir,
    parse_inkling_turn,
)
from real_swe_env import (
    DEFAULT_REPOS_DIR,
    RealRepoWorkspace,
    load_real_swe_tasks,
)

# ---------------------------------------------------------------------------
# Paths & Sandbox Constants
# ---------------------------------------------------------------------------
REPO_ROOT = Path("/home/jimmy/Documents/Github/tinker-math-rl")
DEFAULT_SWE_DATA_DIR = REPO_ROOT / "data" / "swe"
DEFAULT_PI_DATA_DIR = REPO_ROOT / "data" / "pi_agent"

MAX_BASH_TIMEOUT_S = 15.0
_SEARCH_IGNORED_DIRS = frozenset(
    {
        ".git",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        "node_modules",
    }
)
_LS_IGNORED_DIRS = frozenset(
    {
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
    }
)


class SchemaValidationError(ValueError):
    """Raised when tool call arguments violate the `pi` JSON schema contract."""


# ---------------------------------------------------------------------------
# Exact `pi` CLI Tool Schemas (100% Fidelity to @earendil-works/pi-coding-agent)
# ---------------------------------------------------------------------------
PI_TOOL_READ: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "read",
        "description": (
            "Read the contents of a text file. Use offset (1-indexed starting line) and "
            "limit (max lines) to inspect large files in slices."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Path to the file to read (relative to workspace root).",
                },
                "offset": {
                    "type": "integer",
                    "description": "Line number to start reading from (1-indexed).",
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum number of lines to read.",
                },
            },
            "required": ["path"],
        },
    },
}

PI_TOOL_BASH: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "bash",
        "description": (
            "Execute a bash command in the current working directory inside an isolated "
            "sandbox (no network). Returns stdout, stderr, and exit code. Optionally "
            "provide a timeout in seconds (capped at 15s)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "Shell command to execute.",
                },
                "timeout": {
                    "type": "number",
                    "description": "Optional timeout in seconds (capped at 15).",
                },
            },
            "required": ["command"],
        },
    },
}

PI_TOOL_EDIT: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "edit",
        "description": (
            "Edit a single file using exact text replacement. Every edits[].oldText must "
            "match a unique, non-overlapping region of the original file. Batch disjoint "
            "changes to one file in a single call; merge nearby changes into one edit "
            "instead of emitting overlapping edits."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Path to the file to edit (relative to workspace root).",
                },
                "edits": {
                    "type": "array",
                    "description": (
                        "One or more targeted replacements. Each edit is matched against "
                        "the original file, not incrementally. Do not include overlapping "
                        "or nested edits."
                    ),
                    "items": {
                        "type": "object",
                        "properties": {
                            "oldText": {
                                "type": "string",
                                "description": (
                                    "Exact text for one targeted replacement. Must be unique "
                                    "in the original file and must not overlap with any other "
                                    "edits[].oldText in the same call."
                                ),
                            },
                            "newText": {
                                "type": "string",
                                "description": "Replacement text for this targeted edit.",
                            },
                        },
                        "required": ["oldText", "newText"],
                    },
                },
            },
            "required": ["path", "edits"],
        },
    },
}

PI_TOOL_WRITE: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "write",
        "description": (
            "Write content to a file. Creates the file if it does not exist, overwrites "
            "if it does, and automatically creates parent directories."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Path to the file to write (relative to workspace root).",
                },
                "content": {
                    "type": "string",
                    "description": "Content to write to the file.",
                },
            },
            "required": ["path", "content"],
        },
    },
}

PI_TOOL_GREP: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "grep",
        "description": (
            "Search file contents for a pattern. Returns matching lines with file paths "
            "and line numbers, excluding .git and __pycache__."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "pattern": {
                    "type": "string",
                    "description": "Search pattern (regex or literal string).",
                },
                "path": {
                    "type": "string",
                    "description": "Directory or file to search (default: current directory).",
                },
                "glob": {
                    "type": "string",
                    "description": (
                        "Filter files by glob pattern relative to path, e.g. '*.py' or "
                        "'src/**/*.py'. A pattern without '/' matches file names at any depth."
                    ),
                },
                "ignoreCase": {
                    "type": "boolean",
                    "description": "Case-insensitive search (default: false).",
                },
                "literal": {
                    "type": "boolean",
                    "description": "Treat pattern as literal string instead of regex (default: false).",
                },
                "context": {
                    "type": "integer",
                    "description": "Number of lines to show before and after each match (default: 0).",
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum number of matches to return (default: 100).",
                },
            },
            "required": ["pattern"],
        },
    },
}

PI_TOOL_FIND: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "find",
        "description": (
            "Search for files by glob pattern. Returns matching file paths relative to "
            "workspace root, excluding .git and __pycache__."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "pattern": {
                    "type": "string",
                    "description": "Glob pattern to match files, e.g. '*.py', '**/*.json', or 'src/**/*.py'.",
                },
                "path": {
                    "type": "string",
                    "description": "Directory to search in (default: current directory).",
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum number of results (default: 200).",
                },
            },
            "required": ["pattern"],
        },
    },
}

PI_TOOL_LS: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "ls",
        "description": (
            "List directory contents sorted alphabetically, with '/' suffix for directories."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Directory to list (default: current directory).",
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum number of entries to return (default: 200).",
                },
            },
            "required": [],
        },
    },
}

PI_TOOL_SCHEMAS: list[dict[str, Any]] = [
    PI_TOOL_READ,
    PI_TOOL_BASH,
    PI_TOOL_EDIT,
    PI_TOOL_WRITE,
    PI_TOOL_GREP,
    PI_TOOL_FIND,
    PI_TOOL_LS,
]

PI_TOOL_NAMES: frozenset[str] = frozenset(t["function"]["name"] for t in PI_TOOL_SCHEMAS)


def get_pi_tool_schemas() -> list[dict[str, Any]]:
    """Return a fresh deep copy of `PI_TOOL_SCHEMAS`."""
    return [json.loads(json.dumps(s)) for s in PI_TOOL_SCHEMAS]


PI_SYSTEM_PROMPT = """You are a coding assistant running inside pi, a terminal coding agent harness. Help users inspect files, run commands, and modify code accurately.

<tools>
- read: Read file contents (supports 1-indexed offset and limit)
- bash: Execute bash commands in the workspace directory (isolated sandbox, no network, timeout <= 15s)
- edit: Make precise file edits with exact text replacement via edits=[{"oldText": "...", "newText": "..."}]
- write: Create or overwrite files (automatically creates parent directories)
- grep: Search file contents for regex or literal patterns (supports path, glob, ignoreCase, literal, context, limit)
- find: Find files by glob pattern relative to workspace root
- ls: List directory contents sorted alphabetically with '/' suffix for directories
</tools>

<rules>
- All paths passed to read, edit, write, grep, find, and ls must be relative to the workspace root (e.g. "src/app.py", ".").
- Use read, grep, find, and ls to explore files instead of cat/sed/find via bash when practical.
- Use edit for targeted changes and batch disjoint changes to one file in a single edits=[{"oldText": ..., "newText": ...}] call. Each oldText must uniquely match the original file and must not overlap with any other edit in the same call.
- Use write only for creating new files or complete rewrites.
- Use bash to run tests, git commands, make targets, CLIs, and verify your changes thoroughly.
- Once everything is verified, provide a concise plain-text summary of your fix without calling further tools.
</rules>"""


# ---------------------------------------------------------------------------
# Glob Matching & Atomic `pi` Edit Engine (matches pi's edit.js / edit-diff.js)
# ---------------------------------------------------------------------------
def _is_ignored_relpath(parts: tuple[str, ...], ignored: frozenset[str] = _SEARCH_IGNORED_DIRS) -> bool:
    for p in parts:
        if p in ignored or p.endswith(".egg-info"):
            return True
    return False


def _glob_to_regex(pattern: str) -> re.Pattern[str]:
    """Convert a POSIX glob pattern supporting `**`, `*`, `?`, and `[...]` into a regex."""
    i = 0
    n = len(pattern)
    out: list[str] = ["^"]
    while i < n:
        c = pattern[i]
        if c == "*":
            if i + 1 < n and pattern[i + 1] == "*":
                if i + 2 < n and pattern[i + 2] == "/":
                    out.append("(?:.+/)?")
                    i += 3
                else:
                    out.append(".*")
                    i += 2
            else:
                out.append("[^/]*")
                i += 1
        elif c == "?":
            out.append("[^/]")
            i += 1
        elif c == "[":
            j = i + 1
            if j < n and pattern[j] in ("!", "^"):
                j += 1
            if j < n and pattern[j] == "]":
                j += 1
            while j < n and pattern[j] != "]":
                j += 1
            if j >= n:
                out.append(re.escape(c))
                i += 1
            else:
                inner = pattern[i + 1 : j]
                if inner.startswith("!"):
                    inner = "^" + inner[1:]
                out.append(f"[{inner}]")
                i = j + 1
        else:
            out.append(re.escape(c))
            i += 1
    out.append("$")
    return re.compile("".join(out))


def _matches_glob(rel_posix: str, glob_pattern: str) -> bool:
    """Match `rel_posix` against a pi/rg-style glob (supports leading `!` negation and `./`)."""
    raw = glob_pattern.strip()
    if not raw:
        return True
    negated = raw.startswith("!")
    if negated:
        raw = raw[1:]
    while raw.startswith("./"):
        raw = raw[2:]
    if not raw:
        return not negated

    if "/" not in raw:
        name = rel_posix.rsplit("/", 1)[-1]
        matched = fnmatch.fnmatchcase(name, raw) or bool(_glob_to_regex(raw).match(rel_posix))
    else:
        matched = bool(_glob_to_regex(raw).match(rel_posix))
    return (not matched) if negated else matched


def _normalize_to_lf(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


@dataclass
class _MatchedEdit:
    edit_index: int
    start: int
    end: int
    new_text: str


def _apply_pi_edits(raw_content: str, edits: list[dict[str, Any]], display_path: str) -> tuple[str, str]:
    """Apply `pi`-style atomic edits against original content and return `(final_content, unified_diff)`.

    Semantics match `@earendil-works/pi-coding-agent`'s `edit.js` / `edit-diff.js`:
      - Every `edits[i].oldText` must be a non-empty string.
      - Every `edits[i].oldText` is matched against the ORIGINAL LF-normalized content
        (after stripping any leading UTF-8 BOM) and must occur uniquely (exactly once).
      - No two edits may overlap in character offsets.
      - All edits are applied atomically in descending offset order.
      - Produces an error if the net content is unchanged.
      - Restores original BOM and CRLF line endings if the original file used CRLF.
    """
    if not isinstance(edits, list) or len(edits) == 0:
        raise SchemaValidationError(
            "Edit tool input is invalid: `edits` must be a non-empty array of {oldText, newText} objects."
        )

    normalized_edits: list[tuple[str, str]] = []
    for idx, item in enumerate(edits):
        if not isinstance(item, dict):
            raise SchemaValidationError(
                f"Edit tool input is invalid: edits[{idx}] must be an object with `oldText` and `newText` strings."
            )
        if "oldText" not in item or "newText" not in item:
            raise SchemaValidationError(
                f"Edit tool input is invalid: edits[{idx}] must contain both `oldText` and `newText`."
            )
        old_t = item["oldText"]
        new_t = item["newText"]
        if not isinstance(old_t, str) or not isinstance(new_t, str):
            raise SchemaValidationError(
                f"Edit tool input is invalid: edits[{idx}].oldText and edits[{idx}].newText must be strings."
            )
        if len(old_t) == 0:
            if len(edits) == 1:
                raise ValueError(f"oldText must not be empty in {display_path}.")
            raise ValueError(f"edits[{idx}].oldText must not be empty in {display_path}.")
        normalized_edits.append((_normalize_to_lf(old_t), _normalize_to_lf(new_t)))

    bom = "\ufeff" if raw_content.startswith("\ufeff") else ""
    body = raw_content[1:] if bom else raw_content
    uses_crlf = "\r\n" in body and "\n" not in body.replace("\r\n", "")
    base_content = _normalize_to_lf(body)

    matched: list[_MatchedEdit] = []
    total_edits = len(normalized_edits)
    for idx, (old_t, new_t) in enumerate(normalized_edits):
        first = base_content.find(old_t)
        if first == -1:
            if total_edits == 1:
                raise ValueError(
                    f"Could not find the exact text in {display_path}. "
                    "The oldText must match exactly including all whitespace and newlines."
                )
            raise ValueError(
                f"Could not find edits[{idx}] in {display_path}. "
                "The oldText must match exactly including all whitespace and newlines."
            )
        # Count all occurrences (including overlapping positions) to enforce strict uniqueness
        occurrences = 0
        pos = 0
        while True:
            found = base_content.find(old_t, pos)
            if found == -1:
                break
            occurrences += 1
            pos = found + 1
        if occurrences > 1:
            if total_edits == 1:
                raise ValueError(
                    f"Found {occurrences} occurrences of the text in {display_path}. "
                    "The text must be unique. Please provide more context to make it unique."
                )
            raise ValueError(
                f"Found {occurrences} occurrences of edits[{idx}] in {display_path}. "
                "Each oldText must be unique. Please provide more context to make it unique."
            )
        matched.append(_MatchedEdit(edit_index=idx, start=first, end=first + len(old_t), new_text=new_t))

    # Sort ascending to detect any overlapping or nested spans
    matched.sort(key=lambda m: (m.start, m.end))
    for i in range(1, len(matched)):
        prev = matched[i - 1]
        cur = matched[i]
        if prev.end > cur.start:
            raise ValueError(
                f"edits[{prev.edit_index}] and edits[{cur.edit_index}] overlap in {display_path}. "
                "Merge them into one edit or target disjoint regions."
            )

    # Apply atomically in descending offset order
    updated = base_content
    for m in reversed(matched):
        updated = updated[: m.start] + m.new_text + updated[m.end :]

    if updated == base_content:
        if total_edits == 1:
            raise ValueError(f"No changes made to {display_path}. The replacement produced identical content.")
        raise ValueError(f"No changes made to {display_path}. The replacements produced identical content.")

    diff_lines = list(
        difflib.unified_diff(
            base_content.splitlines(keepends=True),
            updated.splitlines(keepends=True),
            fromfile=f"a/{display_path}",
            tofile=f"b/{display_path}",
            n=3,
        )
    )
    diff_preview = "".join(diff_lines).rstrip()

    final_body = updated.replace("\n", "\r\n") if uses_crlf else updated
    return bom + final_body, diff_preview


# ---------------------------------------------------------------------------
# Isolated bwrap Setup & Read-Only Hidden Verification Script Runner
# ---------------------------------------------------------------------------
def _run_setup_cmds_sync(
    workspace_dir: Path,
    setup_cmds: Sequence[str],
    *,
    python_env_dir: str,
    bwrap_path: str | None,
    timeout_s: float = 15.0,
) -> None:
    """Execute workspace initialization commands synchronously inside bwrap (deterministic git env)."""
    if not setup_cmds:
        return
    combined = "set -e\n" + "\n".join(setup_cmds)
    git_env_prefix = (
        "export GIT_AUTHOR_NAME='dev' GIT_AUTHOR_EMAIL='dev@local' "
        "GIT_COMMITTER_NAME='dev' GIT_COMMITTER_EMAIL='dev@local' "
        "GIT_AUTHOR_DATE='2026-01-15T10:00:00Z' GIT_COMMITTER_DATE='2026-01-15T10:00:00Z'\n"
    )
    full_cmd, proc_env = _build_bwrap_shell_cmd(
        bwrap_path=bwrap_path,
        python_env_dir=python_env_dir,
        workspace_dir=workspace_dir,
        cmd=git_env_prefix + combined,
    )
    cwd = None if bwrap_path else str(workspace_dir)
    res = subprocess.run(
        full_cmd,
        cwd=cwd,
        env=proc_env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=timeout_s,
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"Workspace setup_cmds failed (rc={res.returncode}):\n"
            f"stdout: {res.stdout[:500]}\nstderr: {res.stderr[:500]}"
        )


async def _exec_verify_script_in_bwrap(
    workspace_dir: Path,
    verify_script: str,
    *,
    python_env_dir: str,
    bwrap_path: str | None,
    timeout_s: float = 20.0,
) -> ShellResult:
    """Run hidden `verify_script` against `workspace_dir` without ever writing it into `/workspace`.

    When `bwrap` is available, mounts a separate temporary host directory containing `_verify.py`
    read-only at `/verify_ro` and runs `python /verify_ro/_verify.py` with `--unshare-net --unshare-pid`
    and `--chdir /workspace`. This keeps `/workspace` completely untouched (crucial for git tasks!).
    """
    verify_dir = Path(tempfile.mkdtemp(prefix="pi_verify_ro_")).resolve()
    try:
        script_host = verify_dir / "_verify.py"
        script_host.write_text(verify_script, encoding="utf-8")

        if bwrap_path:
            bwrap_cmd: list[str] = [bwrap_path]
            for ro_dir in ("/usr", "/lib", "/lib64", "/bin", "/sbin"):
                if os.path.exists(ro_dir):
                    bwrap_cmd.extend(["--ro-bind", ro_dir, ro_dir])
            for ro_etc in ("/etc/ld.so.cache", "/etc/localtime", "/etc/alternatives"):
                if os.path.exists(ro_etc):
                    bwrap_cmd.extend(["--ro-bind", ro_etc, ro_etc])
            bwrap_cmd.extend(["--ro-bind", python_env_dir, python_env_dir])
            bwrap_cmd.extend(["--ro-bind", str(verify_dir), "/verify_ro"])
            bwrap_cmd.extend(
                [
                    "--bind",
                    str(workspace_dir),
                    "/workspace",
                    "--proc",
                    "/proc",
                    "--dev",
                    "/dev",
                    "--tmpfs",
                    "/tmp",
                    "--unshare-net",
                    "--unshare-pid",
                    "--die-with-parent",
                    "--setenv",
                    "PATH",
                    f"{python_env_dir}/bin:/usr/bin:/bin",
                    "--setenv",
                    "PYTHONPATH",
                    "/workspace",
                    "--setenv",
                    "HOME",
                    "/tmp",
                    "--setenv",
                    "PYTHONDONTWRITEBYTECODE",
                    "1",
                    "--setenv",
                    "PYTHONNOUSERSITE",
                    "1",
                    "--setenv",
                    "PYTEST_DISABLE_PLUGIN_AUTOLOAD",
                    "1",
                    "--setenv",
                    "OPENBLAS_NUM_THREADS",
                    "1",
                    "--setenv",
                    "OMP_NUM_THREADS",
                    "1",
                    "--setenv",
                    "MKL_NUM_THREADS",
                    "1",
                    "--setenv",
                    "NUMEXPR_NUM_THREADS",
                    "1",
                    "--setenv",
                    "MPLBACKEND",
                    "Agg",
                    "--chdir",
                    "/workspace",
                    f"{python_env_dir}/bin/python",
                    "/verify_ro/_verify.py",
                ]
            )
            full_cmd = bwrap_cmd
            proc_env = {"PATH": "/usr/bin:/bin"}
            cwd = None
        else:
            full_cmd = [f"{python_env_dir}/bin/python", str(script_host)]
            proc_env = {
                "PATH": f"{python_env_dir}/bin:/usr/bin:/bin",
                "PYTHONPATH": str(workspace_dir),
                "HOME": "/tmp",
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONNOUSERSITE": "1",
                "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
            }
            cwd = str(workspace_dir)

        proc = await asyncio.create_subprocess_exec(
            *full_cmd,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=proc_env,
            cwd=cwd,
            start_new_session=True,
        )
        try:
            stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout_s)
            return ShellResult(
                stdout=stdout_b.decode("utf-8", errors="replace"),
                stderr=stderr_b.decode("utf-8", errors="replace"),
                returncode=int(proc.returncode or 0),
                timed_out=False,
            )
        except asyncio.TimeoutError:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            try:
                proc.kill()
            except ProcessLookupError:
                pass
            try:
                await asyncio.wait_for(proc.wait(), timeout=3.0)
            except asyncio.TimeoutError:
                pass
            return ShellResult(stdout="", stderr="", returncode=-9, timed_out=True)
    finally:
        shutil.rmtree(verify_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Pi Tools Mixin & Concrete Workspaces
# ---------------------------------------------------------------------------
def _require_str(args: dict[str, Any], key: str, *, allow_empty: bool = False) -> str:
    if key not in args:
        raise SchemaValidationError(f"Missing required argument `{key}`.")
    val = args[key]
    if not isinstance(val, str):
        raise SchemaValidationError(f"Argument `{key}` must be a string, got {type(val).__name__}.")
    if not allow_empty and not val:
        raise SchemaValidationError(f"Argument `{key}` must be a non-empty string.")
    return val


def _optional_int(args: dict[str, Any], key: str, default: int | None = None, *, min_val: int | None = None) -> int | None:
    if key not in args or args[key] is None:
        return default
    val = args[key]
    if isinstance(val, bool) or not isinstance(val, int):
        raise SchemaValidationError(f"Argument `{key}` must be an integer, got {type(val).__name__}.")
    if min_val is not None and val < min_val:
        raise SchemaValidationError(f"Argument `{key}` must be >= {min_val}, got {val}.")
    return val


def _optional_bool(args: dict[str, Any], key: str, default: bool = False) -> bool:
    if key not in args or args[key] is None:
        return default
    val = args[key]
    if not isinstance(val, bool):
        raise SchemaValidationError(f"Argument `{key}` must be a boolean, got {type(val).__name__}.")
    return val


def _optional_number(args: dict[str, Any], key: str, default: float | None = None) -> float | None:
    if key not in args or args[key] is None:
        return default
    val = args[key]
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise SchemaValidationError(f"Argument `{key}` must be a number, got {type(val).__name__}.")
    fval = float(val)
    if not math.isfinite(fval) or fval <= 0:
        raise SchemaValidationError(f"Argument `{key}` must be a positive finite number, got {val}.")
    return fval


class PiToolsMixin:
    """Implements all 7 `pi` CLI tools (`read`, `bash`, `edit`, `write`, `grep`, `find`, `ls`)
    on top of `WorkspaceSandbox` (`self.root`, `self._resolve_safe_path`, `self.run_shell`, `self.stats`).
    """

    root: Path
    stats: ToolStats
    max_output_chars: int
    shell_timeout_s: float

    def pi_read(self, path: str, *, offset: int | None = None, limit: int | None = None) -> str:
        target = self._resolve_safe_path(path)  # type: ignore[attr-defined]
        if not target.exists():
            raise FileNotFoundError(f"File not found: {path}")
        if target.is_dir():
            raise IsADirectoryError(f"Path is a directory, not a file: {path}")

        raw = target.read_text(encoding="utf-8", errors="replace")
        if raw == "":
            return "(empty file)"
        all_lines = raw.splitlines()
        total = len(all_lines)
        start_line = max(1, offset) if offset is not None else 1
        if start_line > total:
            raise ValueError(f"Offset {start_line} is beyond end of file ({total} lines total).")

        effective_limit = limit if limit is not None else 200
        start_idx = start_line - 1
        end_idx = min(total, start_idx + effective_limit)
        selected = all_lines[start_idx:end_idx]

        # Enforce max_output_chars on whole-line boundaries for clean continuation offset
        out_lines: list[str] = []
        used_chars = 0
        truncated_by_chars = False
        char_budget = max(256, self.max_output_chars - 120)
        for ln in selected:
            add_len = len(ln) + (1 if out_lines else 0)
            if out_lines and used_chars + add_len > char_budget:
                truncated_by_chars = True
                break
            if not out_lines and len(ln) > char_budget:
                out_lines.append(ln[:char_budget] + "...[line truncated]")
                truncated_by_chars = True
                break
            out_lines.append(ln)
            used_chars += add_len

        shown_end = start_line + len(out_lines) - 1
        text = "\n".join(out_lines)
        if truncated_by_chars:
            next_off = shown_end + 1
            text += f"\n\n[Showing lines {start_line}-{shown_end} of {total}. Use offset={next_off} to continue.]"
        elif end_idx < total:
            remaining = total - end_idx
            next_off = end_idx + 1
            text += f"\n\n[{remaining} more lines in file. Use offset={next_off} to continue.]"
        return text

    def pi_edit(self, path: str, edits: list[dict[str, Any]]) -> str:
        target = self._resolve_safe_path(path)  # type: ignore[attr-defined]
        if not target.exists():
            raise FileNotFoundError(f"Could not edit file: {path}. File not found.")
        if target.is_dir():
            raise IsADirectoryError(f"Could not edit file: {path}. Path is a directory.")

        raw_content = target.read_bytes().decode("utf-8")
        rel_display = target.relative_to(self.root).as_posix()
        final_content, diff_preview = _apply_pi_edits(raw_content, edits, rel_display)
        target.write_bytes(final_content.encode("utf-8"))

        header = f"Successfully replaced {len(edits)} block(s) in {rel_display}."
        combined = f"{header}\n\n{diff_preview}" if diff_preview else header
        if len(combined) > self.max_output_chars:
            combined = combined[: self.max_output_chars] + "\n...[diff truncated]"
        return combined

    def pi_write(self, path: str, content: str) -> str:
        target = self._resolve_safe_path(path)  # type: ignore[attr-defined]
        if target.exists() and target.is_dir():
            raise IsADirectoryError(f"Path is an existing directory: {path}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        rel_display = target.relative_to(self.root).as_posix()
        return f"Successfully wrote {len(content.encode('utf-8'))} bytes to {rel_display}."

    def pi_grep(
        self,
        pattern: str,
        *,
        path: str = ".",
        glob: str | None = None,
        ignore_case: bool = False,
        literal: bool = False,
        context: int = 0,
        limit: int = 100,
    ) -> str:
        target = self._resolve_safe_path(path or ".", allow_root=True)  # type: ignore[attr-defined]
        if not target.exists():
            raise FileNotFoundError(f"Path not found: {path}")

        flags = re.IGNORECASE if ignore_case else 0
        used_literal_fallback = False
        if literal:
            rx = re.compile(re.escape(pattern), flags)
        else:
            try:
                rx = re.compile(pattern, flags)
            except re.error:
                rx = re.compile(re.escape(pattern), flags)
                used_literal_fallback = True

        ctx = max(0, min(context, 10))
        eff_limit = max(1, min(limit, 500))

        files_to_scan: list[Path] = []
        if target.is_file():
            files_to_scan.append(target)
        else:
            for dirpath, dirnames, filenames in os.walk(target):
                dirnames[:] = sorted(
                    d for d in dirnames if d not in _SEARCH_IGNORED_DIRS and not d.endswith(".egg-info")
                )
                for fn in sorted(filenames):
                    p = Path(dirpath) / fn
                    if p.is_symlink() or not p.is_file():
                        continue
                    rel_to_search = p.relative_to(target).as_posix()
                    if glob and not _matches_glob(rel_to_search, glob):
                        continue
                    files_to_scan.append(p)

        output_lines: list[str] = []
        total_chars = 0
        match_count = 0
        limit_reached = False
        char_truncated = False

        for fp in files_to_scan:
            try:
                raw_bytes = fp.read_bytes()
                if b"\x00" in raw_bytes[:4096]:
                    continue
                content = raw_bytes.decode("utf-8")
            except (UnicodeDecodeError, OSError):
                continue

            lines = content.splitlines()
            match_indices: list[int] = []
            for idx, ln in enumerate(lines):
                if rx.search(ln):
                    match_indices.append(idx)
                    match_count += 1
                    if match_count >= eff_limit:
                        limit_reached = True
                        break

            if not match_indices:
                continue

            rel_ws = fp.relative_to(self.root).as_posix()
            match_set = set(match_indices)
            # Merge context windows cleanly
            windows: list[tuple[int, int]] = []
            for m_idx in match_indices:
                lo = max(0, m_idx - ctx)
                hi = min(len(lines) - 1, m_idx + ctx)
                if windows and lo <= windows[-1][1] + 1:
                    windows[-1] = (windows[-1][0], max(windows[-1][1], hi))
                else:
                    windows.append((lo, hi))

            for w_i, (lo, hi) in enumerate(windows):
                if w_i > 0 and ctx > 0:
                    if total_chars + 3 > self.max_output_chars:
                        char_truncated = True
                        break
                    output_lines.append("--")
                    total_chars += 3
                for idx in range(lo, hi + 1):
                    sep = ":" if idx in match_set else "-"
                    line_txt = lines[idx]
                    if len(line_txt) > 300:
                        line_txt = line_txt[:300] + "..."
                    entry = f"{rel_ws}{sep}{idx + 1}{sep} {line_txt}"
                    if total_chars + len(entry) + 1 > self.max_output_chars:
                        char_truncated = True
                        break
                    output_lines.append(entry)
                    total_chars += len(entry) + 1
                if char_truncated:
                    break

            if limit_reached or char_truncated:
                break

        if not output_lines:
            return "No matches found"

        prefix = "(note: invalid regex, searched literally)\n" if used_literal_fallback else ""
        notices: list[str] = []
        if limit_reached:
            notices.append(f"{eff_limit} matches limit reached")
        if char_truncated:
            notices.append("output truncated")
        suffix = f"\n\n[{'. '.join(notices)}]" if notices else ""
        return prefix + "\n".join(output_lines) + suffix

    def pi_find(self, pattern: str, *, path: str = ".", limit: int = 200) -> str:
        target = self._resolve_safe_path(path or ".", allow_root=True)  # type: ignore[attr-defined]
        if not target.exists():
            raise FileNotFoundError(f"Path not found: {path}")
        if not target.is_dir():
            raise NotADirectoryError(f"Not a directory: {path}")

        eff_limit = max(1, min(limit, 1000))
        results: list[str] = []
        limit_reached = False

        for dirpath, dirnames, filenames in os.walk(target):
            dirnames[:] = sorted(
                d for d in dirnames if d not in _SEARCH_IGNORED_DIRS and not d.endswith(".egg-info")
            )
            for fn in sorted(filenames):
                p = Path(dirpath) / fn
                if p.is_symlink():
                    try:
                        rp = p.resolve()
                        if rp != self.root and self.root not in rp.parents:
                            continue
                    except OSError:
                        continue
                rel_to_search = p.relative_to(target).as_posix()
                rel_to_root = p.relative_to(self.root).as_posix()
                if _matches_glob(rel_to_search, pattern) or _matches_glob(rel_to_root, pattern):
                    if len(results) >= eff_limit:
                        limit_reached = True
                        break
                    results.append(rel_to_root)
            if limit_reached:
                break

        if not results:
            return "No files found matching pattern"

        results.sort()
        out = "\n".join(results)
        notices: list[str] = []
        if limit_reached:
            notices.append(f"{eff_limit} results limit reached")
        if len(out) > self.max_output_chars:
            out = out[: self.max_output_chars]
            notices.append("output truncated")
        if notices:
            out += f"\n\n[{'. '.join(notices)}]"
        return out

    def pi_ls(self, *, path: str = ".", limit: int = 200) -> str:
        target = self._resolve_safe_path(path or ".", allow_root=True)  # type: ignore[attr-defined]
        if not target.exists():
            raise FileNotFoundError(f"Path not found: {path}")
        if not target.is_dir():
            raise NotADirectoryError(f"Not a directory: {path}")

        eff_limit = max(1, min(limit, 1000))
        raw_names = [n for n in os.listdir(target) if n not in _LS_IGNORED_DIRS and not n.endswith(".egg-info")]
        raw_names.sort(key=lambda s: (s.lower(), s))

        entries: list[str] = []
        limit_reached = False
        for name in raw_names:
            if len(entries) >= eff_limit:
                limit_reached = True
                break
            p = target / name
            try:
                suffix = "/" if p.is_dir() else ""
            except OSError:
                continue
            entries.append(name + suffix)

        if not entries:
            return "(empty directory)"
        out = "\n".join(entries)
        notices: list[str] = []
        if limit_reached:
            notices.append(f"{eff_limit} entries limit reached")
        if len(out) > self.max_output_chars:
            out = out[: self.max_output_chars]
            notices.append("output truncated")
        if notices:
            out += f"\n\n[{'. '.join(notices)}]"
        return out

    async def pi_bash(self, command: str, *, timeout: float | None = None) -> str:
        t_cap = min(self.shell_timeout_s, MAX_BASH_TIMEOUT_S)
        eff_timeout = min(timeout, t_cap) if timeout is not None else t_cap
        res: ShellResult = await self.run_shell(command, timeout_s=eff_timeout)  # type: ignore[attr-defined]
        if res.timed_out:
            return f"Command timed out after {eff_timeout:.1f} seconds"

        parts: list[str] = []
        if res.stdout:
            parts.append(res.stdout.rstrip("\n"))
        if res.stderr:
            if parts:
                parts.append(f"[stderr]\n{res.stderr.rstrip(chr(10))}")
            else:
                parts.append(res.stderr.rstrip("\n"))
        body = "\n".join(parts) if parts else "(no output)"

        # Tail-preserve truncation (matches pi's bash.js so pytest summaries stay visible)
        if len(body) > self.max_output_chars:
            keep = self.max_output_chars - 40
            body = "...[earlier output truncated]\n" + body[-keep:]

        if res.returncode != 0:
            return f"{body}\n\nCommand exited with code {res.returncode}"
        return body

    async def execute_pi_tool(self, call: ToolCall) -> tuple[str, bool]:
        """Dispatch a parsed `ToolCall` using exact `pi` tool schemas and strict stat tracking."""
        self.stats.calls_total += 1
        self.stats.calls_by_name[call.name] = self.stats.calls_by_name.get(call.name, 0) + 1

        if not call.valid_json:
            self.stats.malformed_json += 1
            self.stats.tool_errors += 1
            return f"Error: {call.error or 'Malformed tool call JSON.'}", False

        if call.name not in PI_TOOL_NAMES:
            self.stats.unknown_tool += 1
            self.stats.tool_errors += 1
            avail = ", ".join(sorted(PI_TOOL_NAMES))
            return f"Error: Unknown tool {call.name!r}. Available tools: {avail}.", False

        args = call.args
        if not isinstance(args, dict):
            self.stats.malformed_json += 1
            self.stats.tool_errors += 1
            return "Error: Tool arguments must be a JSON object.", False

        try:
            if call.name == "read":
                p = _require_str(args, "path")
                off = _optional_int(args, "offset", default=None, min_val=1)
                lim = _optional_int(args, "limit", default=None, min_val=1)
                out = self.pi_read(p, offset=off, limit=lim)
            elif call.name == "bash":
                cmd = _require_str(args, "command")
                t = _optional_number(args, "timeout", default=None)
                out = await self.pi_bash(cmd, timeout=t)
            elif call.name == "edit":
                p = _require_str(args, "path")
                if "edits" not in args:
                    raise SchemaValidationError(
                        "Missing required argument `edits` (expected non-empty array of {oldText, newText})."
                    )
                out = self.pi_edit(p, args["edits"])
            elif call.name == "write":
                p = _require_str(args, "path")
                content = _require_str(args, "content", allow_empty=True)
                out = self.pi_write(p, content)
            elif call.name == "grep":
                pat = _require_str(args, "pattern")
                p = str(args.get("path", ".")) if args.get("path") is not None else "."
                if not isinstance(args.get("path", "."), str):
                    raise SchemaValidationError("Argument `path` must be a string.")
                g = args.get("glob")
                if g is not None and not isinstance(g, str):
                    raise SchemaValidationError("Argument `glob` must be a string.")
                ic = _optional_bool(args, "ignoreCase", default=False)
                lit = _optional_bool(args, "literal", default=False)
                ctx = _optional_int(args, "context", default=0, min_val=0) or 0
                lim = _optional_int(args, "limit", default=100, min_val=1) or 100
                out = self.pi_grep(
                    pat,
                    path=p,
                    glob=g,
                    ignore_case=ic,
                    literal=lit,
                    context=ctx,
                    limit=lim,
                )
            elif call.name == "find":
                pat = _require_str(args, "pattern")
                p = args.get("path", ".")
                if p is None:
                    p = "."
                if not isinstance(p, str):
                    raise SchemaValidationError("Argument `path` must be a string.")
                lim = _optional_int(args, "limit", default=200, min_val=1) or 200
                out = self.pi_find(pat, path=p, limit=lim)
            elif call.name == "ls":
                p = args.get("path", ".")
                if p is None:
                    p = "."
                if not isinstance(p, str):
                    raise SchemaValidationError("Argument `path` must be a string.")
                lim = _optional_int(args, "limit", default=200, min_val=1) or 200
                out = self.pi_ls(path=p, limit=lim)
            else:
                self.stats.unknown_tool += 1
                self.stats.tool_errors += 1
                return f"Error: Unsupported tool {call.name!r}.", False

            self.stats.calls_valid += 1
            return out, True
        except SchemaValidationError as exc:
            self.stats.malformed_json += 1
            self.stats.tool_errors += 1
            return f"Error: {exc}", False
        except Exception as exc:
            self.stats.tool_errors += 1
            return f"Error: {exc}", False


class PiRealRepoWorkspace(PiToolsMixin, RealRepoWorkspace):
    """Real OSS Python repo workspace exposing the 7 `pi` CLI tools."""

    def __init__(
        self,
        base_repo_dir: Path,
        bug_patch: str,
        *,
        shell_timeout_s: float = MAX_BASH_TIMEOUT_S,
        max_output_chars: int = 3200,
        semaphore: asyncio.Semaphore | None = None,
    ) -> None:
        super().__init__(
            base_repo_dir=base_repo_dir,
            bug_patch=bug_patch,
            shell_timeout_s=min(shell_timeout_s, MAX_BASH_TIMEOUT_S),
            max_output_chars=max_output_chars,
            semaphore=semaphore,
        )


class PiTerminalWorkspace(PiToolsMixin, WorkspaceSandbox):
    """Isolated local developer/terminal workspace exposing the 7 `pi` CLI tools
    with read-only hidden `verify_script` grading inside `bwrap`.
    """

    def __init__(
        self,
        workspace_files: dict[str, str],
        setup_cmds: Sequence[str] | None = None,
        *,
        shell_timeout_s: float = MAX_BASH_TIMEOUT_S,
        max_output_chars: int = 3200,
        semaphore: asyncio.Semaphore | None = None,
    ) -> None:
        self._had_startup_hooks = {
            k.lstrip("./")
            for k in workspace_files
            if Path(k).name in ("sitecustomize.py", "usercustomize.py")
        }
        super().__init__(
            source_dir=None,
            files=workspace_files,
            shell_timeout_s=min(shell_timeout_s, MAX_BASH_TIMEOUT_S),
            max_output_chars=max_output_chars,
            allowed_tools=list(PI_TOOL_NAMES),
            semaphore=semaphore,
        )
        if setup_cmds:
            try:
                _run_setup_cmds_sync(
                    self.root,
                    setup_cmds,
                    python_env_dir=self.python_env_dir,
                    bwrap_path=self.bwrap_path,
                    timeout_s=15.0,
                )
            except Exception:
                self.cleanup()
                raise

    async def verify_terminal_task(
        self,
        verify_script: str,
        *,
        timeout_s: float = 20.0,
    ) -> VerificationResult:
        """Run hidden `verify_script` mounted read-only outside `/workspace` inside `bwrap`."""
        # Guard against agent planting Python startup hijackers
        for hook_name in ("sitecustomize.py", "usercustomize.py"):
            if hook_name not in self._had_startup_hooks and (self.root / hook_name).exists():
                return VerificationResult(
                    passed=False,
                    returncode=1,
                    stdout="",
                    stderr=f"Tampering detected: unauthorized {hook_name} created in workspace.",
                    timed_out=False,
                    tampered_tests=True,
                )

        if self._sem is not None:
            async with self._sem:
                sh = await _exec_verify_script_in_bwrap(
                    self.root,
                    verify_script,
                    python_env_dir=self.python_env_dir,
                    bwrap_path=self.bwrap_path,
                    timeout_s=timeout_s,
                )
        else:
            sh = await _exec_verify_script_in_bwrap(
                self.root,
                verify_script,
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
        )


# ---------------------------------------------------------------------------
# PiTerminalEnv (Full Async AgentEnv Protocol)
# ---------------------------------------------------------------------------
def load_pi_terminal_tasks(path: str | Path) -> list[dict[str, Any]]:
    """Load `pi_terminal` tasks from a JSONL file."""
    tasks: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                tasks.append(json.loads(s))
    return tasks


class PiTerminalEnv:
    """Multi-turn Pi CLI / Terminal Coding Agent RL Environment.

    Supports both:
      - `kind == "real_swe"` (real OSS Python repositories, 14 turns default)
      - `kind == "terminal_task"` (6-archetype local terminal/git/CLI/log/config/bugfix tasks, 10 turns default)

    Reward shaping (strictly verifier-grounded):
      - `is_correct = verified.passed`
      - `reward = 1.0` if `verified.passed` and `malformed_json == 0` and `unknown_tool == 0`
      - `reward = 0.92` if `verified.passed` with malformed/unknown tool calls
      - `reward = 0.0` if verification failed
    """

    def __init__(
        self,
        *,
        repos_dir: Path = DEFAULT_REPOS_DIR,
        real_swe_max_turns: int = 14,
        terminal_max_turns: int = 10,
        shell_timeout_s: float = MAX_BASH_TIMEOUT_S,
        verify_timeout_s: float = 25.0,
        max_output_chars: int = 3200,
        max_concurrent: int = 12,
    ) -> None:
        self.repos_dir = Path(repos_dir)
        self.real_swe_max_turns = real_swe_max_turns
        self.terminal_max_turns = terminal_max_turns
        self.shell_timeout_s = min(shell_timeout_s, MAX_BASH_TIMEOUT_S)
        self.verify_timeout_s = verify_timeout_s
        self.max_output_chars = max_output_chars
        self._sem = asyncio.Semaphore(max_concurrent)
        self._workspaces: dict[str, PiRealRepoWorkspace | PiTerminalWorkspace] = {}

    def tool_schemas(self, task: dict[str, Any]) -> list[dict[str, Any]]:
        return get_pi_tool_schemas()

    def _task_kind(self, task: dict[str, Any]) -> str:
        kind = str(task.get("kind") or "").strip().lower()
        if kind in ("real_swe", "terminal_task"):
            return kind
        if "bug_patch" in task and ("repo_slug" in task or "repo_local_path" in task):
            return "real_swe"
        return "terminal_task"

    def max_turns_for(self, task: dict[str, Any]) -> int:
        if task.get("max_turns") is not None:
            return max(1, int(task["max_turns"]))
        return self.real_swe_max_turns if self._task_kind(task) == "real_swe" else self.terminal_max_turns

    def _ep_key(self, task: dict[str, Any]) -> str:
        return str(task.get("_episode_id") or task.get("task_id") or task.get("instance_id") or "default")

    def _get_or_create_workspace(
        self, task: dict[str, Any]
    ) -> PiRealRepoWorkspace | PiTerminalWorkspace:
        key = self._ep_key(task)
        ws = self._workspaces.get(key)
        if ws is not None:
            return ws

        kind = self._task_kind(task)
        if kind == "real_swe":
            repo_slug = str(task["repo_slug"])
            base_dir = Path(task.get("repo_local_path") or (self.repos_dir / repo_slug))
            ws = PiRealRepoWorkspace(
                base_repo_dir=base_dir,
                bug_patch=str(task["bug_patch"]),
                shell_timeout_s=self.shell_timeout_s,
                max_output_chars=self.max_output_chars,
                semaphore=self._sem,
            )
        else:
            ws = PiTerminalWorkspace(
                workspace_files=dict(task.get("workspace_files") or {}),
                setup_cmds=list(task.get("setup_cmds") or []),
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
        kind = self._task_kind(task)
        top_entries = sorted(
            p.name + ("/" if p.is_dir() else "")
            for p in ws.root.iterdir()
            if p.name not in _LS_IGNORED_DIRS and p.name != ".git"
        )

        if kind == "real_swe":
            repo_name = task.get("repo") or task.get("repo_slug") or "Python repository"
            problem = str(task.get("problem_statement") or "").strip()
            pypath = str(task.get("pythonpath") or "src:.")
            hint_files = task.get("test_files_hint") or []
            test_hint = f"\nRelevant test file(s): {', '.join(hint_files)}" if hint_files else ""
            user_prompt = (
                f"Repository: {repo_name}\n"
                f"Top-level layout: {', '.join(top_entries[:40])}{test_hint}\n\n"
                f"Issue Description:\n{problem}\n\n"
                "Workflow:\n"
                "1. Inspect the repository using `ls`, `find`, `grep`, and `read`.\n"
                "2. Reproduce the failure via `bash` (e.g. "
                f"`PYTHONPATH={pypath}:$PYTHONPATH pytest -q -o addopts='' <test_file_or_node>`).\n"
                "3. Fix the root cause cleanly using `edit` (with `edits: [{oldText, newText}]`) or `write`.\n"
                "4. Re-run `pytest` and inspect `git diff` via `bash` to confirm a clean minimal patch.\n"
                "5. Do NOT weaken or delete tests — final grading applies only your non-test source edits "
                "onto a pristine checkout and runs the untouched test suite.\n"
                "6. Once verified, reply concisely in plain text summarizing the root cause and fix."
            )
        else:
            title = str(task.get("title") or "Terminal Engineering Task").strip()
            archetype = str(task.get("archetype") or "terminal_task")
            prompt_body = str(task.get("prompt") or "").strip()
            user_prompt = (
                f"Task: {title} ({archetype})\n"
                f"Top-level workspace layout: {', '.join(top_entries[:40])}\n\n"
                f"{prompt_body}\n\n"
                "Use the `pi` tools (`ls`, `find`, `grep`, `read`, `edit`, `write`, `bash`) to inspect, "
                "implement, and verify your work. When all checks pass, respond concisely in plain text "
                "without calling further tools."
            )

        return [
            {"role": "system", "content": PI_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]

    async def _verify_workspace(
        self, task: dict[str, Any], ws: PiRealRepoWorkspace | PiTerminalWorkspace
    ) -> tuple[float, dict[str, Any]]:
        kind = self._task_kind(task)
        if kind == "real_swe":
            assert isinstance(ws, PiRealRepoWorkspace)
            test_nodes = list(task.get("verify_tests") or task.get("fail_to_pass") or [])
            pypath = str(task.get("pythonpath") or "src:.")
            vres = await ws.verify_real_repo(
                test_nodes,
                pythonpath=pypath,
                timeout_s=self.verify_timeout_s,
            )
        else:
            assert isinstance(ws, PiTerminalWorkspace)
            verify_script = str(task.get("verify_script") or "")
            vres = await ws.verify_terminal_task(
                verify_script,
                timeout_s=self.verify_timeout_s,
            )

        is_correct = bool(vres.passed)
        has_bad_tool = (ws.stats.malformed_json > 0) or (ws.stats.unknown_tool > 0)
        if is_correct:
            reward = 0.92 if has_bad_tool else 1.0
        else:
            reward = 0.0

        info: dict[str, Any] = {
            "is_correct": is_correct,
            "reward": reward,
            "kind": kind,
            "archetype": str(task.get("archetype") or kind),
            "verify_returncode": vres.returncode,
            "verify_timed_out": vres.timed_out,
            "changed_source_files": vres.changed_source_files,
            "tampered_tests": vres.tampered_tests,
            "verify_output": (vres.stdout + "\n" + vres.stderr).strip()[:800],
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
        max_turns = self.max_turns_for(task)
        is_last_turn = (turn_idx + 1) >= max_turns

        if parsed.tool_calls:
            tool_msgs: list[dict[str, str]] = []
            for call in parsed.tool_calls:
                output, _ok = await ws.execute_pi_tool(call)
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
                    "kind": self._task_kind(task),
                    "archetype": str(task.get("archetype") or self._task_kind(task)),
                    **ws.stats.to_dict(),
                }

        reward, info = await self._verify_workspace(task, ws)
        info["turn_idx"] = turn_idx
        return None, reward, True, info

    def step(
        self, task: dict[str, Any], decoded_turn: str, turn_idx: int
    ) -> tuple[list[dict[str, str]] | None, float, bool, dict[str, Any]]:
        return asyncio.run(self.step_async(task, decoded_turn, turn_idx))


# ---------------------------------------------------------------------------
# Terminal Task Archetype Generators (6 Archetypes, Strict 0% Train/Test Overlap)
# ---------------------------------------------------------------------------
def _py_write_cmd(files: dict[str, str]) -> str:
    """Build a bash-safe `python -c ...` command that writes UTF-8 files cleanly."""
    body = (
        "import json; from pathlib import Path; "
        f"data = json.loads({json.dumps(json.dumps(files))}); "
        "[(Path(k).parent.mkdir(parents=True, exist_ok=True), Path(k).write_text(v, encoding='utf-8')) for k, v in data.items()]"
    )
    return f"python -c {shlex.quote(body)}"


def _make_terminal_task(
    *,
    task_id: str,
    split: str,
    archetype: str,
    repo: str,
    scenario_key: str,
    title: str,
    prompt: str,
    workspace_files: dict[str, str],
    verify_script: str,
    setup_cmds: list[str] | None = None,
    gold_files: dict[str, str] | None = None,
    gold_cmds: list[str] | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    task: dict[str, Any] = {
        "task_id": task_id,
        "domain": "pi_terminal",
        "kind": "terminal_task",
        "split": split,
        "archetype": archetype,
        "repo": repo,
        "scenario_key": scenario_key,
        "title": title,
        "prompt": prompt,
        "workspace_files": workspace_files,
        "setup_cmds": list(setup_cmds or []),
        "verify_script": verify_script,
        "_gold_files": dict(gold_files or {}),
        "_gold_cmds": list(gold_cmds or []),
    }
    if metadata:
        task["metadata"] = metadata
    return task


# ===========================================================================
# Archetype A: Git Rescue (Merge Conflict / Commit Revert / Selective Cherry-Pick)
# ===========================================================================
_GIT_TRAIN_SPECS: list[tuple[str, str, str, str, str, int, int, int]] = [
    # (slug, pkg, mod, branch, variant, p1, p2, p3)
    ("ledger_merge", "ledgkit", "posting", "feat/tier-cap", "merge_conflict", 500, 12, 5),
    ("parcel_merge", "shipkit", "pricing", "feat/zone-boost", "merge_conflict", 800, 15, 7),
    ("beacon_merge", "pingkit", "routing", "feat/backoff-cap", "merge_conflict", 600, 20, 4),
    ("quorum_merge", "votekit", "ballot", "feat/weight-floor", "merge_conflict", 450, 10, 6),
    ("vault_merge", "sealbox", "policy", "feat/ttl-clamp", "merge_conflict", 900, 25, 8),
    ("folio_merge", "portkit", "rebalance", "feat/drift-guard", "merge_conflict", 750, 18, 9),
    ("cinder_merge", "burnkit", "quota", "feat/burst-ceil", "merge_conflict", 640, 14, 3),
    ("harbor_merge", "dockkit", "berth", "feat/load-scale", "merge_conflict", 520, 16, 11),
    ("prism_merge", "lenskit", "filter", "feat/gain-clamp", "merge_conflict", 700, 22, 6),
    ("anvil_merge", "forgekit", "temper", "feat/heat-cap", "merge_conflict", 850, 19, 10),
    # Revert regression (10)
    ("spindle_rev", "loomkit", "scoring", "main", "revert_regression", 3, 15, 100),
    ("keel_rev", "hullkit", "ballast", "main", "revert_regression", 4, 20, 120),
    ("brazier_rev", "emberkit", "thermal", "main", "revert_regression", 5, 12, 90),
    ("trestle_rev", "spankit", "tension", "main", "revert_regression", 2, 18, 80),
    ("cobalt_rev", "orekit", "assay", "main", "revert_regression", 6, 25, 150),
    ("siphon_rev", "flowkit", "pressure", "main", "revert_regression", 3, 14, 110),
    ("lattice_rev", "meshkit", "density", "main", "revert_regression", 4, 16, 95),
    ("gimbal_rev", "gyrokit", "heading", "main", "revert_regression", 5, 22, 130),
    ("caliper_rev", "gaugekit", "margin", "main", "revert_regression", 2, 11, 75),
    ("mortar_rev", "kilnkit", "mixture", "main", "revert_regression", 7, 19, 140),
    # Cherry-pick hotfix (10)
    ("quartz_cp", "clockkit", "drift", "hotfix/drift-fix", "cherry_pick", 10, 4, 25),
    ("burlap_cp", "sackkit", "packing", "hotfix/pack-fix", "cherry_pick", 12, 5, 30),
    ("tarmac_cp", "runwaykit", "slot", "hotfix/slot-fix", "cherry_pick", 8, 3, 20),
    ("ferrule_cp", "joinerkit", "splice", "hotfix/splice-fix", "cherry_pick", 15, 6, 40),
    ("gantry_cp", "cranekit", "hoist", "hotfix/hoist-fix", "cherry_pick", 9, 4, 35),
    ("plumb_cp", "levelkit", "offset", "hotfix/offset-fix", "cherry_pick", 14, 7, 45),
    ("derrick_cp", "rigkit", "torque", "hotfix/torque-fix", "cherry_pick", 11, 3, 28),
    ("baffle_cp", "ductkit", "airflow", "hotfix/air-fix", "cherry_pick", 16, 5, 50),
    ("ratchet_cp", "pawlkit", "clicks", "hotfix/pawl-fix", "cherry_pick", 7, 2, 18),
    ("strake_cp", "ribkit", "camber", "hotfix/rib-fix", "cherry_pick", 13, 6, 36),
]

_GIT_TEST_SPECS: list[tuple[str, str, str, str, str, int, int, int]] = [
    ("zephyr_merge", "windbox", "dispatch", "feat/gust-limit", "merge_conflict", 680, 17, 7),
    ("basalt_merge", "cragbox", "grading", "feat/slope-cap", "merge_conflict", 740, 21, 9),
    ("verbena_rev", "florabox", "yields", "main", "revert_regression", 5, 17, 125),
    ("osprey_cp", "talonbox", "glide", "hotfix/glide-fix", "cherry_pick", 13, 5, 34),
]


def _generate_git_rescue_tasks(split: str) -> list[dict[str, Any]]:
    specs = _GIT_TRAIN_SPECS if split == "train" else _GIT_TEST_SPECS
    tasks: list[dict[str, Any]] = []
    for idx, (slug, pkg, mod, branch, variant, p1, p2, p3) in enumerate(specs):
        tid = f"pi_term_git_{split}_{idx:02d}_{slug}"
        repo = f"pi_term/git_rescue/{slug}"
        scenario_key = f"git_rescue::{variant}::{slug}"

        if variant == "merge_conflict":
            base_mod = f'''"""Core {mod} engine for {pkg}."""

DEFAULT_SETTINGS = {{
    "version": 1,
    "mode": "standard",
}}


def compute_record(amount: int, tag: str = "core") -> dict:
    """Compute normalized record payload."""
    final_amount = int(amount)
    return {{
        "tag": tag.strip(),
        "amount": final_amount,
    }}
'''
            feat_mod = f'''"""Core {mod} engine for {pkg}."""

DEFAULT_SETTINGS = {{
    "version": 1,
    "mode": "standard",
    "max_cap": {p1},
    "bonus_pct": {p2},
}}


def compute_record(amount: int, tag: str = "core") -> dict:
    """Compute normalized record payload with bonus and cap."""
    boosted = int(amount) + (int(amount) * {p2}) // 100
    final_amount = min(boosted, {p1})
    return {{
        "tag": tag.strip().lower(),
        "amount": final_amount,
        "capped": boosted > {p1},
    }}
'''
            main_mod = f'''"""Core {mod} engine for {pkg}."""

DEFAULT_SETTINGS = {{
    "version": 1,
    "mode": "standard",
    "flat_fee": {p3},
    "audit_source": "{slug}",
}}


def compute_record(amount: int, tag: str = "core") -> dict:
    """Compute normalized record payload with flat fee and audit metadata."""
    final_amount = max(0, int(amount) - {p3})
    return {{
        "tag": tag.strip(),
        "amount": final_amount,
        "fee_applied": {p3},
        "source": "{slug}",
    }}
'''
            gold_mod = f'''"""Core {mod} engine for {pkg}."""

DEFAULT_SETTINGS = {{
    "version": 1,
    "mode": "standard",
    "max_cap": {p1},
    "bonus_pct": {p2},
    "flat_fee": {p3},
    "audit_source": "{slug}",
}}


def compute_record(amount: int, tag: str = "core") -> dict:
    """Compute normalized record payload preserving both branch features."""
    boosted = int(amount) + (int(amount) * {p2}) // 100
    capped_val = min(boosted, {p1})
    final_amount = max(0, capped_val - {p3})
    return {{
        "tag": tag.strip().lower(),
        "amount": final_amount,
        "capped": boosted > {p1},
        "fee_applied": {p3},
        "source": "{slug}",
    }}
'''
            base_test = f'''from {pkg}.{mod} import DEFAULT_SETTINGS, compute_record


def test_base():
    res = compute_record(100, "Core")
    assert res["amount"] == 100
    assert DEFAULT_SETTINGS["version"] == 1
'''
            feat_test = f'''from {pkg}.{mod} import DEFAULT_SETTINGS, compute_record


def test_bonus_and_cap():
    assert DEFAULT_SETTINGS["max_cap"] == {p1}
    assert DEFAULT_SETTINGS["bonus_pct"] == {p2}
    res = compute_record(100, "  Alpha ")
    assert res["tag"] == "alpha"
    assert res["capped"] is False
    big = compute_record({p1} * 2, "BETA")
    assert big["capped"] is True
'''
            main_test = f'''from {pkg}.{mod} import DEFAULT_SETTINGS, compute_record


def test_fee_and_audit():
    assert DEFAULT_SETTINGS["flat_fee"] == {p3}
    assert DEFAULT_SETTINGS["audit_source"] == "{slug}"
    res = compute_record(100, "alpha")
    assert res["fee_applied"] == {p3}
    assert res["source"] == "{slug}"
'''
            gold_test = f'''from {pkg}.{mod} import DEFAULT_SETTINGS, compute_record


def test_combined_merge():
    assert DEFAULT_SETTINGS["max_cap"] == {p1}
    assert DEFAULT_SETTINGS["bonus_pct"] == {p2}
    assert DEFAULT_SETTINGS["flat_fee"] == {p3}
    assert DEFAULT_SETTINGS["audit_source"] == "{slug}"
    res = compute_record(100, "  Alpha ")
    expected_boost = 100 + (100 * {p2}) // 100
    assert res["tag"] == "alpha"
    assert res["amount"] == max(0, min(expected_boost, {p1}) - {p3})
    assert res["capped"] is (expected_boost > {p1})
    assert res["fee_applied"] == {p3}
    assert res["source"] == "{slug}"
    big = compute_record({p1} * 2, "BETA")
    assert big["capped"] is True
    assert big["amount"] == max(0, {p1} - {p3})
'''
            ws_files = {
                f"{pkg}/__init__.py": f"from .{mod} import DEFAULT_SETTINGS, compute_record\n",
                f"{pkg}/{mod}.py": base_mod,
                f"tests/test_{mod}.py": base_test,
            }
            setup_cmds = [
                "git -c init.defaultBranch=main init -q",
                "git config user.name 'dev'",
                "git config user.email 'dev@local'",
                "git add -A && git commit -q -m 'init: base implementation'",
                f"git checkout -q -b {branch}",
                _py_write_cmd({f"{pkg}/{mod}.py": feat_mod, f"tests/test_{mod}.py": feat_test}),
                "git add -A && git commit -q -m 'feat: add bonus pct and max cap'",
                "git checkout -q main",
                _py_write_cmd({f"{pkg}/{mod}.py": main_mod, f"tests/test_{mod}.py": main_test}),
                "git add -A && git commit -q -m 'feat: add flat fee and audit source'",
                f"git merge {branch} || true",
                "test -f .git/MERGE_HEAD",
            ]
            prompt = (
                f"A `git merge {branch}` into `main` left merge conflicts in `{pkg}/{mod}.py` and `tests/test_{mod}.py`.\n\n"
                "Requirements:\n"
                f"1. Inspect the conflicted files and git status. Resolve ALL merge conflicts while preserving BOTH branches' features:\n"
                f"   - Keep all keys in `DEFAULT_SETTINGS`: `version`, `mode`, `max_cap` ({p1}), `bonus_pct` ({p2}), `flat_fee` ({p3}), and `audit_source` (`\"{slug}\"`).\n"
                f"   - In `compute_record(amount, tag=\"core\")`: first apply the `{p2}%` integer bonus (`boosted = int(amount) + (int(amount) * {p2}) // 100`), "
                f"then clamp to `max_cap` (`capped_val = min(boosted, {p1})`), then subtract `flat_fee` clamped at 0 (`final_amount = max(0, capped_val - {p3})`).\n"
                f"   - Normalize `tag` with `.strip().lower()`, and include keys `tag`, `amount`, `capped` (`boosted > {p1}`), `fee_applied` ({p3}), and `source` (`\"{slug}\"`).\n"
                f"2. Update `tests/test_{mod}.py` so tests cover the combined behavior cleanly and pass with `pytest -q`.\n"
                "3. Stage all resolved files and finish the merge commit (`git commit`) so there are no conflict markers, no `.git/MERGE_HEAD`, and `git status` is clean."
            )
            verify_script = f'''import os, subprocess, sys
from pathlib import Path

# 1. Check no conflict markers anywhere
for p in Path(".").rglob("*"):
    if ".git" in p.parts or not p.is_file():
        continue
    txt = p.read_text(encoding="utf-8", errors="ignore")
    for marker in ("<<<<<<<", "=======", ">>>>>>>"):
        assert marker not in txt, f"Conflict marker {{marker}} left in {{p}}"

# 2. Check clean merge commit state
assert not Path(".git/MERGE_HEAD").exists(), "Merge not completed (.git/MERGE_HEAD still exists)"
st = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, check=True)
assert st.stdout.strip() == "", f"Working tree not clean: {{st.stdout}}"
parents = subprocess.run(["git", "rev-list", "--parents", "-n", "1", "HEAD"], capture_output=True, text=True, check=True).stdout.strip().split()
assert len(parents) == 3, f"HEAD must be a 2-parent merge commit, got {{parents}}"

# 3. Functional assertions
sys.path.insert(0, os.getcwd())
from {pkg}.{mod} import DEFAULT_SETTINGS, compute_record
assert DEFAULT_SETTINGS["max_cap"] == {p1}
assert DEFAULT_SETTINGS["bonus_pct"] == {p2}
assert DEFAULT_SETTINGS["flat_fee"] == {p3}
assert DEFAULT_SETTINGS["audit_source"] == "{slug}"

for amt in (0, 2, 100, {p1}, {p1} * 2):
    boosted = amt + (amt * {p2}) // 100
    expected = max(0, min(boosted, {p1}) - {p3})
    out = compute_record(amt, "  MiXeD ")
    assert out["tag"] == "mixed", out
    assert out["amount"] == expected, (amt, out, expected)
    assert out["capped"] is (boosted > {p1}), (amt, out)
    assert out["fee_applied"] == {p3}, out
    assert out["source"] == "{slug}", out

# 4. Pytest passes
r = subprocess.run(["pytest", "-q"], capture_output=True, text=True)
assert r.returncode == 0, f"pytest failed:\\n{{r.stdout}}\\n{{r.stderr}}"
print("PASS")
'''
            tasks.append(
                _make_terminal_task(
                    task_id=tid,
                    split=split,
                    archetype="git_rescue",
                    repo=repo,
                    scenario_key=scenario_key,
                    title=f"Resolve 3-way merge conflict in {pkg}/{mod}.py",
                    prompt=prompt,
                    workspace_files=ws_files,
                    setup_cmds=setup_cmds,
                    verify_script=verify_script,
                    gold_files={f"{pkg}/{mod}.py": gold_mod, f"tests/test_{mod}.py": gold_test},
                    gold_cmds=["git add -A", "git commit --no-edit"],
                    metadata={"variant": variant, "pkg": pkg, "branch": branch},
                )
            )

        elif variant == "revert_regression":
            # p1=multiplier, p2=offset, p3=cap
            good_core = f'''"""Core {mod} math for {pkg}."""


def evaluate_score(raw_value: int, bonus: int = 0) -> int:
    """Compute bounded score: clamp(raw_value * {p1} + {p2} + bonus, 0, {p3})."""
    total = int(raw_value) * {p1} + {p2} + int(bonus)
    if total < 0:
        return 0
    if total > {p3}:
        return {p3}
    return total
'''
            bad_core = f'''"""Core {mod} math for {pkg}."""


def evaluate_score(raw_value: int, bonus: int = 0) -> int:
    """Refactored score calculation (accidentally introduced regression)."""
    total = int(raw_value) * {p1} - {p2} + int(bonus)
    return max(0, total)
'''
            helpers_py = f'''"""Secondary helper added before regression."""


def format_badge(label: str, score: int) -> str:
    return f"{{label.strip().upper()}}:{{score}}"
'''
            extras_py = f'''"""Extra feature added AFTER the bad refactor commit (must be preserved)."""


def summarize_scores(values: list[int]) -> dict:
    if not values:
        return {{"count": 0, "max": 0, "sum": 0}}
    return {{"count": len(values), "max": max(values), "sum": sum(values)}}
'''
            test_core = f'''from {pkg}.{mod} import evaluate_score


def test_evaluate_score():
    assert evaluate_score(10, 5) == min({p3}, 10 * {p1} + {p2} + 5)
    assert evaluate_score(1000, 0) == {p3}
    assert evaluate_score(-500, 0) == 0
'''
            test_helpers = f'''from {pkg}.helpers import format_badge


def test_format_badge():
    assert format_badge("  ok ", 42) == "OK:42"
'''
            test_extras = f'''from {pkg}.extras import summarize_scores


def test_summarize_scores():
    assert summarize_scores([2, 8, 5]) == {{"count": 3, "max": 8, "sum": 15}}
    assert summarize_scores([]) == {{"count": 0, "max": 0, "sum": 0}}
'''
            ws_files = {
                f"{pkg}/__init__.py": f"from .{mod} import evaluate_score\n",
                f"{pkg}/{mod}.py": good_core,
                f"tests/test_{mod}.py": test_core,
            }
            setup_cmds = [
                "git -c init.defaultBranch=main init -q",
                "git config user.name 'dev'",
                "git config user.email 'dev@local'",
                "git add -A && git commit -q -m 'init: core scoring module'",
                _py_write_cmd({f"{pkg}/helpers.py": helpers_py, "tests/test_helpers.py": test_helpers}),
                "git add -A && git commit -q -m 'feat: add badge formatter helper'",
                _py_write_cmd({f"{pkg}/{mod}.py": bad_core}),
                "git add -A && git commit -q -m 'refactor: simplify evaluate_score arithmetic'",
                _py_write_cmd({f"{pkg}/extras.py": extras_py, "tests/test_extras.py": test_extras}),
                "git add -A && git commit -q -m 'feat: add score summary utility'",
            ]
            prompt = (
                f"Tests in `{pkg}` are currently failing because an earlier refactor commit introduced a regression in `{pkg}/{mod}.py`.\n\n"
                "Requirements:\n"
                "1. Inspect the git history (`git log --oneline`, `git show`) to identify the regression commit.\n"
                "2. Cleanly revert that regression commit with `git revert` (do NOT `git reset` and lose the subsequent `feat: add score summary utility` commit!).\n"
                "3. Verify that `helpers.format_badge`, `extras.summarize_scores`, and `evaluate_score` all work and `pytest -q` passes.\n"
                "4. Leave the git working tree completely clean on `main`."
            )
            verify_script = f'''import os, subprocess, sys
from pathlib import Path

st = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, check=True)
assert st.stdout.strip() == "", f"Working tree not clean: {{st.stdout}}"
cnt = int(subprocess.run(["git", "rev-list", "--count", "HEAD"], capture_output=True, text=True, check=True).stdout.strip())
assert cnt >= 5, f"Expected revert commit preserving history (>=5 commits), found {{cnt}}"

sys.path.insert(0, os.getcwd())
from {pkg}.{mod} import evaluate_score
from {pkg}.helpers import format_badge
from {pkg}.extras import summarize_scores

assert evaluate_score(0, 0) == min({p3}, {p2})
assert evaluate_score(10, 5) == min({p3}, 10 * {p1} + {p2} + 5)
assert evaluate_score(999, 50) == {p3}
assert evaluate_score(-999, 0) == 0
assert format_badge(" gold ", 9) == "GOLD:9"
assert summarize_scores([1, 4, 9]) == {{"count": 3, "max": 9, "sum": 14}}

r = subprocess.run(["pytest", "-q"], capture_output=True, text=True)
assert r.returncode == 0, f"pytest failed:\\n{{r.stdout}}\\n{{r.stderr}}"
print("PASS")
'''
            tasks.append(
                _make_terminal_task(
                    task_id=tid,
                    split=split,
                    archetype="git_rescue",
                    repo=repo,
                    scenario_key=scenario_key,
                    title=f"Revert regression commit cleanly in {pkg}",
                    prompt=prompt,
                    workspace_files=ws_files,
                    setup_cmds=setup_cmds,
                    verify_script=verify_script,
                    gold_cmds=["git revert --no-edit HEAD~1"],
                    metadata={"variant": variant, "pkg": pkg},
                )
            )

        else:  # cherry_pick
            # p1=window, p2=step, p3=ceiling
            buggy_mod = f'''"""Window calculation for {pkg}.{mod}."""


def clamp_window(values: list[int]) -> list[int]:
    """Keep values in [{p2}, {p3}] and cap list length to {p1}."""
    # Bug: wrong lower bound check (>) instead of (>=) and wrong slice
    filtered = [v for v in values if {p2} < v < {p3}]
    return filtered[: {p1} - 1]
'''
            fixed_mod = f'''"""Window calculation for {pkg}.{mod}."""


def clamp_window(values: list[int]) -> list[int]:
    """Keep values in [{p2}, {p3}] inclusive and cap list length to {p1}."""
    filtered = [v for v in values if {p2} <= v <= {p3}]
    return filtered[:{p1}]
'''
            debug_wip = f'''"""Unwanted experimental debug file (must NOT be cherry-picked to main)."""
DEBUG_LEAK = True


def noisy_probe():
    return "DO_NOT_SHIP_{slug}"
'''
            init_test = f'''from {pkg}.{mod} import clamp_window


def test_clamp_window_boundaries():
    vals = [{p2} - 1, {p2}, {p2} + 1, {p3}, {p3} + 1]
    assert clamp_window(vals) == [{p2}, {p2} + 1, {p3}]
    many = [{p2}] * ({p1} + 4)
    assert len(clamp_window(many)) == {p1}
'''
            readme = f"# {pkg}\n\nMaintained on `main` ({slug}).\n"
            ws_files = {
                f"{pkg}/__init__.py": f"from .{mod} import clamp_window\n",
                f"{pkg}/{mod}.py": buggy_mod,
                f"tests/test_{mod}.py": init_test,
            }
            setup_cmds = [
                "git -c init.defaultBranch=main init -q",
                "git config user.name 'dev'",
                "git config user.email 'dev@local'",
                "git add -A && git commit -q -m 'init: initial window module and tests'",
                f"git checkout -q -b {branch}",
                _py_write_cmd({f"{pkg}/debug_probe.py": debug_wip}),
                "git add -A && git commit -q -m 'wip: temporary noisy debug probe'",
                _py_write_cmd({f"{pkg}/{mod}.py": fixed_mod}),
                "git add -A && git commit -q -m 'fix: inclusive bounds and exact window cap'",
                "git checkout -q main",
                _py_write_cmd({"README.md": readme}),
                "git add -A && git commit -q -m 'docs: add repository README'",
            ]
            prompt = (
                f"Branch `{branch}` contains two commits: an unwanted WIP debug commit (`debug_probe.py`) and a clean bugfix commit for `{pkg}/{mod}.py`.\n\n"
                "Requirements:\n"
                f"1. Inspect `git log --all --oneline` and the commits on `{branch}`.\n"
                f"2. Stay on `main` and cherry-pick ONLY the bugfix commit onto `main` (do NOT merge the whole branch and do NOT bring `{pkg}/debug_probe.py` onto `main`).\n"
                "3. Keep `README.md` intact, verify `pytest -q` passes, and leave `git status` clean."
            )
            verify_script = f'''import os, subprocess, sys
from pathlib import Path

br = subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
assert br == "main", f"Must be on branch main, got {{br}}"
st = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, check=True)
assert st.stdout.strip() == "", f"Working tree not clean: {{st.stdout}}"
assert Path("README.md").exists(), "README.md was lost"
assert not Path("{pkg}/debug_probe.py").exists(), "Unwanted WIP file {pkg}/debug_probe.py leaked onto main!"
cnt = int(subprocess.run(["git", "rev-list", "--count", "HEAD"], capture_output=True, text=True, check=True).stdout.strip())
assert cnt >= 3, f"Expected cherry-pick commit on main (>=3 commits), got {{cnt}}"

sys.path.insert(0, os.getcwd())
from {pkg}.{mod} import clamp_window
assert clamp_window([{p2} - 1, {p2}, {p3}, {p3} + 1]) == [{p2}, {p3}]
assert len(clamp_window([{p2}] * ({p1} + 5))) == {p1}

r = subprocess.run(["pytest", "-q"], capture_output=True, text=True)
assert r.returncode == 0, f"pytest failed:\\n{{r.stdout}}\\n{{r.stderr}}"
print("PASS")
'''
            tasks.append(
                _make_terminal_task(
                    task_id=tid,
                    split=split,
                    archetype="git_rescue",
                    repo=repo,
                    scenario_key=scenario_key,
                    title=f"Cherry-pick hotfix without WIP commit in {pkg}",
                    prompt=prompt,
                    workspace_files=ws_files,
                    setup_cmds=setup_cmds,
                    verify_script=verify_script,
                    gold_cmds=[f"git cherry-pick {branch}"],
                    metadata={"variant": variant, "pkg": pkg, "branch": branch},
                )
            )
    return tasks


# ===========================================================================
# Archetype B: Multi-File Symbol Rename & API Signature / Config Schema Refactor
# ===========================================================================
_REFACTOR_FN_TRAIN: list[tuple[str, str, str, str, str, str, int]] = [
    # (slug, pkg, old_fn, new_fn, old_param, new_param, scale_div)  new_val = old_val / scale_div
    ("relay_sig", "relayops", "calc_wait", "compute_backoff", "delay_ms", "delay_s", 1000),
    ("meter_sig", "meterops", "tally_usage", "aggregate_quota", "limit_kb", "limit_mb", 1024),
    ("broker_sig", "brokerops", "quote_fee", "estimate_commission", "rate_bps", "rate_pct", 100),
    ("stream_sig", "streamops", "slice_batch", "partition_frames", "window_ms", "window_s", 1000),
    ("vault_sig", "vaultops", "check_lease", "validate_grant", "ttl_ms", "ttl_s", 1000),
    ("depot_sig", "depotops", "pack_crate", "allocate_pallet", "weight_g", "weight_kg", 1000),
    ("beacon_sig", "beaconops", "probe_node", "inspect_endpoint", "timeout_ms", "timeout_s", 1000),
    ("ledger_sig", "ledgerops", "post_entry", "record_journal", "cents_cap", "dollars_cap", 100),
    ("ingest_sig", "ingestops", "trim_queue", "prune_backlog", "max_kb", "max_mb", 1024),
    ("switch_sig", "switchops", "route_call", "forward_request", "budget_ms", "budget_s", 1000),
    ("quartz_sig", "quartzops", "align_tick", "calibrate_pulse", "skew_ms", "skew_s", 1000),
    ("silo_sig", "siloops", "flush_shard", "compact_segment", "chunk_kb", "chunk_mb", 1024),
    ("canopy_sig", "canopyops", "score_leaf", "rank_branch", "margin_bps", "margin_pct", 100),
    ("foundry_sig", "foundryops", "mold_cast", "shape_ingot", "cool_ms", "cool_s", 1000),
    ("turret_sig", "turretops", "track_arc", "resolve_bearing", "span_ms", "span_s", 1000),
]

_REFACTOR_FN_TEST: list[tuple[str, str, str, str, str, str, int]] = [
    ("zephyr_sig", "zephyrops", "trim_gust", "smooth_airflow", "interval_ms", "interval_s", 1000),
    ("granite_sig", "graniteops", "weigh_slab", "measure_block", "mass_g", "mass_kg", 1000),
]

_REFACTOR_CFG_TRAIN: list[tuple[str, str, str, str, int, int, int]] = [
    # (slug, pkg, flat_prefix, nested_section, default_port, default_retries, default_timeout)
    ("cache_cfg", "cacherun", "cache", "redis_pool", 6379, 3, 15),
    ("queue_cfg", "queuerun", "mq", "broker_link", 5672, 4, 20),
    ("store_cfg", "storerun", "db", "storage_node", 5432, 5, 30),
    ("index_cfg", "indexrun", "idx", "search_cluster", 9200, 2, 12),
    ("metric_cfg", "metricrun", "prom", "telemetry_sink", 9090, 3, 10),
    ("trace_cfg", "tracerun", "otel", "span_collector", 4317, 4, 25),
    ("auth_cfg", "authrun", "idp", "identity_hub", 8443, 2, 8),
    ("mail_cfg", "mailrun", "smtp", "mailer_relay", 2525, 5, 18),
    ("blob_cfg", "blobrun", "obj", "archive_bucket", 9000, 3, 40),
    ("sync_cfg", "syncrun", "rep", "replica_peer", 7443, 4, 22),
    ("edge_cfg", "edgerun", "cdn", "gateway_proxy", 8081, 3, 14),
    ("cron_cfg", "cronrun", "sched", "worker_grid", 7070, 6, 35),
    ("audit_cfg", "auditrun", "log", "ledger_stream", 6514, 2, 16),
    ("vault_cfg", "vaultrun", "kms", "signer_enclave", 8200, 3, 11),
    ("mesh_cfg", "meshrun", "svc", "service_bus", 6161, 4, 28),
]

_REFACTOR_CFG_TEST: list[tuple[str, str, str, str, int, int, int]] = [
    ("fjord_cfg", "fjordrun", "hyd", "turbine_link", 7788, 4, 19),
    ("cobalt_cfg", "cobaltrun", "smelt", "furnace_ctrl", 8899, 5, 24),
]


def _generate_symbol_refactor_tasks(split: str) -> list[dict[str, Any]]:
    fn_specs = _REFACTOR_FN_TRAIN if split == "train" else _REFACTOR_FN_TEST
    cfg_specs = _REFACTOR_CFG_TRAIN if split == "train" else _REFACTOR_CFG_TEST
    tasks: list[dict[str, Any]] = []

    for idx, (slug, pkg, old_fn, new_fn, old_param, new_param, div) in enumerate(fn_specs):
        tid = f"pi_term_ref_fn_{split}_{idx:02d}_{slug}"
        repo = f"pi_term/symbol_refactor/{slug}"
        scenario_key = f"symbol_refactor::fn_sig::{slug}"
        old_default = 2 * div
        new_default = 2.0
        old_flag = "--" + old_param.replace("_", "-")
        new_flag = "--" + new_param.replace("_", "-")
        audit_fn = f"{old_fn}_audit"

        def _make_files(migrated: bool) -> dict[str, str]:
            fn = new_fn if migrated else old_fn
            param = new_param if migrated else old_param
            flag = new_flag if migrated else old_flag
            default_repr = f"{new_default}" if migrated else f"{old_default}"
            norm_expr = f"round(float({param}) * {div})" if migrated else f"int({param})"
            call_a = f"{new_param}=1.5" if migrated else f"{old_param}={int(1.5 * div)}"
            call_b = f"{new_param}=3.0" if migrated else f"{old_param}={int(3.0 * div)}"
            cli_type = "float" if migrated else "int"

            init_py = f'from .core import {fn}, {audit_fn}\nfrom .handlers import run_primary, run_batch\n\n__all__ = ["{fn}", "{audit_fn}", "run_primary", "run_batch"]\n'
            models_py = '''from dataclasses import dataclass


@dataclass(frozen=True)
class WorkItem:
    name: str
    units: int
'''
            core_py = f'''from .models import WorkItem


def {audit_fn}(items: list[WorkItem]) -> int:
    """Unrelated audit helper — MUST keep its name."""
    return sum(max(0, it.units) for it in items)


def {fn}(items: list[WorkItem], *, {param}: {cli_type} = {default_repr}) -> dict:
    """Compute scaled work summary bounded by the configured threshold."""
    scaled_limit = {norm_expr}
    if scaled_limit <= 0:
        raise ValueError("{param} must be positive")
    total_units = sum(max(0, it.units) for it in items)
    effective = min(total_units, scaled_limit)
    return {{
        "count": len(items),
        "total_units": total_units,
        "effective_units": effective,
        "limit_base": scaled_limit,
    }}


def preview_single(name: str, units: int) -> dict:
    return {fn}([WorkItem(name=name, units=units)], {call_a})
'''
            handlers_py = f'''from .core import {fn}, {audit_fn}
from .models import WorkItem


def run_primary(raw_pairs: list[tuple[str, int]]) -> dict:
    items = [WorkItem(name=n, units=u) for n, u in raw_pairs]
    res = {fn}(items, {call_a})
    res["audit_total"] = {audit_fn}(items)
    return res


def run_batch(groups: list[list[tuple[str, int]]]) -> list[dict]:
    out = []
    for grp in groups:
        items = [WorkItem(name=n, units=u) for n, u in grp]
        out.append({fn}(items, {call_b}))
    return out
'''
            cli_py = f'''import argparse
import json
import sys
from .core import {fn}
from .models import WorkItem


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="{pkg}")
    parser.add_argument("{flag}", dest="{param}", type={cli_type}, default={default_repr})
    parser.add_argument("units", nargs="+", type=int)
    ns = parser.parse_args(argv)
    items = [WorkItem(name=f"item-{{i}}", units=u) for i, u in enumerate(ns.units)]
    res = {fn}(items, {param}=getattr(ns, "{param}"))
    print(json.dumps(res, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''
            test_py = f'''import json
import subprocess
import sys
from {pkg} import {fn}, {audit_fn}, run_primary, run_batch
from {pkg}.models import WorkItem


def test_core_and_handlers():
    items = [WorkItem("a", {div}), WorkItem("b", {div})]
    res = {fn}(items, {call_a})
    assert res["effective_units"] == {int(1.5 * div)}
    assert res["limit_base"] == {int(1.5 * div)}
    assert {audit_fn}(items) == {2 * div}

    prim = run_primary([("x", {div}), ("y", {div})])
    assert prim["effective_units"] == {int(1.5 * div)}
    assert prim["audit_total"] == {2 * div}

    batches = run_batch([[("a", {4 * div})]])
    assert batches[0]["effective_units"] == {3 * div}


def test_cli():
    cp = subprocess.run(
        [sys.executable, "-m", "{pkg}.cli", "{flag}", "{2.5 if migrated else int(2.5 * div)}", "{3 * div}"],
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(cp.stdout)
    assert data["effective_units"] == {int(2.5 * div)}
'''
            return {
                f"{pkg}/__init__.py": init_py,
                f"{pkg}/models.py": models_py,
                f"{pkg}/core.py": core_py,
                f"{pkg}/handlers.py": handlers_py,
                f"{pkg}/cli.py": cli_py,
                f"tests/test_{pkg}.py": test_py,
            }

        ws_files = _make_files(migrated=False)
        gold_files = _make_files(migrated=True)
        prompt = (
            f"Refactor the `{pkg}` package cleanly across all modules, CLI, and tests:\n\n"
            f"1. Rename the function `{old_fn}` to `{new_fn}` everywhere in `{pkg}/` and `tests/` (remove `{old_fn}` completely).\n"
            f"   - IMPORTANT: Do NOT rename the unrelated helper `{audit_fn}`.\n"
            f"2. Upgrade the keyword-only parameter `{old_param}` (int, default `{old_default}`) on `{new_fn}` to `{new_param}` (float, default `{new_default}`):\n"
            f"   - Internally convert via `scaled_limit = round(float({new_param}) * {div})` and raise `ValueError` if `scaled_limit <= 0`.\n"
            f"   - Update all call sites (`core.preview_single`, `handlers.run_primary` using `{new_param}=1.5`, `handlers.run_batch` using `{new_param}=3.0`, and `tests/test_{pkg}.py`).\n"
            f"3. Update `{pkg}/cli.py` to accept `{new_flag}` (float, default `{new_default}`) instead of `{old_flag}`.\n"
            f"4. Verify with `pytest -q` that all tests pass."
        )
        verify_script = f'''import inspect, json, os, re, subprocess, sys
from pathlib import Path

# 1. Ensure old symbol name is completely removed (while {audit_fn} remains!)
pat_old_fn = re.compile(r"\\b{old_fn}\\b")
pat_old_param = re.compile(r"\\b{old_param}\\b")
for p in list(Path("{pkg}").rglob("*.py")) + list(Path("tests").rglob("*.py")):
    txt = p.read_text(encoding="utf-8")
    assert not pat_old_fn.search(txt), f"Stale reference to {old_fn} in {{p}}"
    assert not pat_old_param.search(txt), f"Stale reference to {old_param} in {{p}}"

sys.path.insert(0, os.getcwd())
import {pkg}
from {pkg}.core import {new_fn}, {audit_fn}, preview_single
from {pkg}.handlers import run_primary, run_batch
from {pkg}.models import WorkItem

assert hasattr({pkg}, "{new_fn}") and not hasattr({pkg}, "{old_fn}")
sig = inspect.signature({new_fn})
assert "{new_param}" in sig.parameters and "{old_param}" not in sig.parameters
assert sig.parameters["{new_param}"].default == {new_default}

# Functional checks
res = {new_fn}([WorkItem("a", {2 * div})], {new_param}=1.25)
assert res["limit_base"] == {round(1.25 * div)}
assert res["effective_units"] == {round(1.25 * div)}
assert preview_single("z", {5 * div})["effective_units"] == {round(1.5 * div)}
assert run_primary([("k", {5 * div})])["effective_units"] == {round(1.5 * div)}
assert run_batch([[("k", {5 * div})]])[0]["effective_units"] == {round(3.0 * div)}
assert {audit_fn}([WorkItem("a", 7), WorkItem("b", 8)]) == 15

try:
    {new_fn}([WorkItem("a", 1)], {new_param}=0.0)
    raise AssertionError("Expected ValueError for non-positive {new_param}")
except ValueError:
    pass

cp = subprocess.run(
    [sys.executable, "-m", "{pkg}.cli", "{new_flag}", "1.5", "{4 * div}"],
    capture_output=True,
    text=True,
    check=True,
)
cli_out = json.loads(cp.stdout)
assert cli_out["effective_units"] == {round(1.5 * div)}

r = subprocess.run(["pytest", "-q"], capture_output=True, text=True)
assert r.returncode == 0, f"pytest failed:\\n{{r.stdout}}\\n{{r.stderr}}"
print("PASS")
'''
        tasks.append(
            _make_terminal_task(
                task_id=tid,
                split=split,
                archetype="symbol_refactor",
                repo=repo,
                scenario_key=scenario_key,
                title=f"Refactor {old_fn} -> {new_fn} and unit param across {pkg}",
                prompt=prompt,
                workspace_files=ws_files,
                verify_script=verify_script,
                gold_files=gold_files,
                metadata={"variant": "fn_sig_refactor", "pkg": pkg, "primary_symbol": old_fn},
            )
        )

    for idx, (slug, pkg, prefix, section, d_port, d_ret, d_to) in enumerate(cfg_specs):
        tid = f"pi_term_ref_cfg_{split}_{idx:02d}_{slug}"
        repo = f"pi_term/symbol_refactor/{slug}"
        scenario_key = f"symbol_refactor::config_schema::{slug}"

        flat_defaults = json.dumps(
            {
                "service_name": slug,
                f"{prefix}_host": "127.0.0.1",
                f"{prefix}_port": d_port,
                f"{prefix}_retries": d_ret,
                f"{prefix}_timeout": d_to,
            },
            indent=2,
        ) + "\n"

        nested_defaults = json.dumps(
            {
                "service_name": slug,
                section: {
                    "host": "127.0.0.1",
                    "port": d_port,
                    "max_retries": d_ret,
                    "timeout_sec": d_to,
                },
            },
            indent=2,
        ) + "\n"

        def _make_cfg_files(migrated: bool) -> dict[str, str]:
            if not migrated:
                loader_py = f'''import json
from pathlib import Path


def load_config(path: str | Path = "config/defaults.json") -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {{
        "service_name": data["service_name"],
        "{prefix}_host": data["{prefix}_host"],
        "{prefix}_port": int(data["{prefix}_port"]),
        "{prefix}_retries": int(data["{prefix}_retries"]),
        "{prefix}_timeout": int(data["{prefix}_timeout"]),
    }}
'''
                validator_py = f'''def validate_config(cfg: dict) -> dict:
    for key in ("{prefix}_host", "{prefix}_port", "{prefix}_retries", "{prefix}_timeout"):
        if key not in cfg:
            raise ValueError(f"Missing key: {{key}}")
    if not (1 <= int(cfg["{prefix}_port"]) <= 65535):
        raise ValueError("Invalid port")
    if int(cfg["{prefix}_retries"]) < 0:
        raise ValueError("Invalid retries")
    if int(cfg["{prefix}_timeout"]) <= 0:
        raise ValueError("Invalid timeout")
    return cfg
'''
                service_py = f'''from .loader import load_config
from .validator import validate_config


def build_endpoint_dsn(cfg: dict) -> str:
    validate_config(cfg)
    return f"{{cfg['{prefix}_host']}}:{{cfg['{prefix}_port']}}?retries={{cfg['{prefix}_retries']}}&timeout={{cfg['{prefix}_timeout']}}"


def load_and_build_dsn(path: str = "config/defaults.json") -> str:
    return build_endpoint_dsn(load_config(path))
'''
                cli_py = f'''import argparse
import json
from .loader import load_config
from .service import build_endpoint_dsn


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config/defaults.json")
    ns = p.parse_args(argv)
    cfg = load_config(ns.config)
    print(json.dumps({{"dsn": build_endpoint_dsn(cfg), "host": cfg["{prefix}_host"]}}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''
                test_py = f'''from {pkg}.loader import load_config
from {pkg}.service import build_endpoint_dsn, load_and_build_dsn


def test_defaults():
    cfg = load_config("config/defaults.json")
    assert cfg["{prefix}_port"] == {d_port}
    assert load_and_build_dsn() == "127.0.0.1:{d_port}?retries={d_ret}&timeout={d_to}"
'''
            else:
                loader_py = f'''import json
from pathlib import Path
from .validator import validate_config


def load_config(path: str | Path = "config/defaults.json") -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    validate_config(data)
    sec = data["{section}"]
    return {{
        "service_name": data["service_name"],
        "{section}": {{
            "host": str(sec["host"]),
            "port": int(sec["port"]),
            "max_retries": int(sec["max_retries"]),
            "timeout_sec": int(sec["timeout_sec"]),
        }},
    }}
'''
                validator_py = f'''LEGACY_KEYS = ("{prefix}_host", "{prefix}_port", "{prefix}_retries", "{prefix}_timeout")


def validate_config(cfg: dict) -> dict:
    for lk in LEGACY_KEYS:
        if lk in cfg:
            raise ValueError(f"Legacy flat config key not allowed: {{lk}}")
    sec = cfg.get("{section}")
    if not isinstance(sec, dict):
        raise ValueError("Missing nested section: {section}")
    for key in ("host", "port", "max_retries", "timeout_sec"):
        if key not in sec:
            raise ValueError(f"Missing {section}.{{key}}")
    if not isinstance(sec["host"], str) or not sec["host"].strip():
        raise ValueError("Invalid host")
    if not (1 <= int(sec["port"]) <= 65535):
        raise ValueError("Invalid port")
    if int(sec["max_retries"]) < 0:
        raise ValueError("Invalid max_retries")
    if int(sec["timeout_sec"]) <= 0:
        raise ValueError("Invalid timeout_sec")
    return cfg
'''
                service_py = f'''from .loader import load_config
from .validator import validate_config


def build_endpoint_dsn(cfg: dict) -> str:
    validate_config(cfg)
    sec = cfg["{section}"]
    return f"{{sec['host']}}:{{sec['port']}}?retries={{sec['max_retries']}}&timeout={{sec['timeout_sec']}}"


def load_and_build_dsn(path: str = "config/defaults.json") -> str:
    return build_endpoint_dsn(load_config(path))
'''
                cli_py = f'''import argparse
import json
from .loader import load_config
from .service import build_endpoint_dsn


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config/defaults.json")
    ns = p.parse_args(argv)
    cfg = load_config(ns.config)
    print(json.dumps({{"dsn": build_endpoint_dsn(cfg), "host": cfg["{section}"]["host"]}}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''
                test_py = f'''import pytest
from {pkg}.loader import load_config
from {pkg}.service import build_endpoint_dsn, load_and_build_dsn
from {pkg}.validator import validate_config


def test_nested_defaults():
    cfg = load_config("config/defaults.json")
    assert cfg["{section}"]["port"] == {d_port}
    assert load_and_build_dsn() == "127.0.0.1:{d_port}?retries={d_ret}&timeout={d_to}"


def test_reject_legacy():
    with pytest.raises(ValueError):
        validate_config({{"service_name": "{slug}", "{prefix}_host": "127.0.0.1", "{prefix}_port": {d_port}}})
'''
            return {
                "config/defaults.json": nested_defaults if migrated else flat_defaults,
                f"{pkg}/__init__.py": "from .loader import load_config\nfrom .validator import validate_config\nfrom .service import build_endpoint_dsn, load_and_build_dsn\n",
                f"{pkg}/loader.py": loader_py,
                f"{pkg}/validator.py": validator_py,
                f"{pkg}/service.py": service_py,
                f"{pkg}/cli.py": cli_py,
                "tests/test_config.py": test_py,
            }

        ws_files = _make_cfg_files(migrated=False)
        gold_files = _make_cfg_files(migrated=True)
        prompt = (
            f"Migrate `{pkg}` from flat config keys (`{prefix}_host`, `{prefix}_port`, `{prefix}_retries`, `{prefix}_timeout`) "
            f"to a nested `{section}` schema across `config/defaults.json`, `{pkg}/loader.py`, `{pkg}/validator.py`, "
            f"`{pkg}/service.py`, `{pkg}/cli.py`, and `tests/test_config.py`.\n\n"
            "Requirements:\n"
            f"1. `config/defaults.json` must have `{{\"service_name\": \"{slug}\", \"{section}\": {{\"host\": \"127.0.0.1\", \"port\": {d_port}, \"max_retries\": {d_ret}, \"timeout_sec\": {d_to}}}}}`.\n"
            f"2. `validate_config(cfg)` must raise `ValueError` if any legacy flat key (`{prefix}_*`) is present, if `{section}` is missing/non-dict, or if any field is missing/invalid.\n"
            f"3. `load_config(path)` must validate and return the nested schema.\n"
            f"4. `build_endpoint_dsn(cfg)` and `{pkg}.cli` must read from `cfg[\"{section}\"]` and keep the exact DSN format `<host>:<port>?retries=<max_retries>&timeout=<timeout_sec>`.\n"
            "5. Update tests and verify `pytest -q` passes."
        )
        verify_script = f'''import json, os, subprocess, sys
from pathlib import Path

raw = json.loads(Path("config/defaults.json").read_text(encoding="utf-8"))
assert "{section}" in raw and isinstance(raw["{section}"], dict)
for lk in ("{prefix}_host", "{prefix}_port", "{prefix}_retries", "{prefix}_timeout"):
    assert lk not in raw, f"Legacy key {{lk}} still in defaults.json"
assert raw["{section}"] == {{"host": "127.0.0.1", "port": {d_port}, "max_retries": {d_ret}, "timeout_sec": {d_to}}}

sys.path.insert(0, os.getcwd())
from {pkg}.loader import load_config
from {pkg}.validator import validate_config
from {pkg}.service import build_endpoint_dsn, load_and_build_dsn

cfg = load_config("config/defaults.json")
assert cfg["{section}"]["max_retries"] == {d_ret}
assert load_and_build_dsn() == "127.0.0.1:{d_port}?retries={d_ret}&timeout={d_to}"

custom = {{"service_name": "x", "{section}": {{"host": "10.0.0.5", "port": 9999, "max_retries": 0, "timeout_sec": 7}}}}
assert build_endpoint_dsn(custom) == "10.0.0.5:9999?retries=0&timeout=7"

for bad in [
    {{"service_name": "x", "{prefix}_host": "127.0.0.1", "{prefix}_port": 80, "{prefix}_retries": 1, "{prefix}_timeout": 5}},
    {{"service_name": "x", "{section}": {{"host": "10.0.0.1", "port": 70000, "max_retries": 1, "timeout_sec": 5}}}},
    {{"service_name": "x", "{section}": {{"host": "10.0.0.1", "port": 80, "max_retries": -1, "timeout_sec": 5}}}},
]:
    try:
        validate_config(bad)
        raise AssertionError(f"Expected ValueError for {{bad}}")
    except ValueError:
        pass

cp = subprocess.run([sys.executable, "-m", "{pkg}.cli"], capture_output=True, text=True, check=True)
out = json.loads(cp.stdout)
assert out == {{"dsn": "127.0.0.1:{d_port}?retries={d_ret}&timeout={d_to}", "host": "127.0.0.1"}}

r = subprocess.run(["pytest", "-q"], capture_output=True, text=True)
assert r.returncode == 0, f"pytest failed:\\n{{r.stdout}}\\n{{r.stderr}}"
print("PASS")
'''
        tasks.append(
            _make_terminal_task(
                task_id=tid,
                split=split,
                archetype="symbol_refactor",
                repo=repo,
                scenario_key=scenario_key,
                title=f"Migrate {pkg} flat config keys to nested `{section}` schema",
                prompt=prompt,
                workspace_files=ws_files,
                verify_script=verify_script,
                gold_files=gold_files,
                metadata={"variant": "config_schema_migrate", "pkg": pkg, "primary_symbol": f"{prefix}_host"},
            )
        )
    return tasks


# ===========================================================================
# Archetype C: CLI & Script Debugging (Argparse / Exit Codes / JSON / Pipes / Bash)
# ===========================================================================
_CLI_PY_TRAIN: list[tuple[str, str, str, int]] = [
    # (slug, cli_name, metric_key, seed)
    ("rank_orders", "order_cli", "amount", 301),
    ("rank_jobs", "job_cli", "duration", 302),
    ("rank_nodes", "node_cli", "latency", 303),
    ("rank_builds", "build_cli", "steps", 304),
    ("rank_alerts", "alert_cli", "severity_score", 305),
    ("rank_shards", "shard_cli", "bytes_used", 306),
    ("rank_routes", "route_cli", "hits", 307),
    ("rank_tasks", "task_cli", "points", 308),
    ("rank_users", "quota_cli", "credits", 309),
    ("rank_queues", "queue_cli", "depth", 310),
    ("rank_caches", "cache_cli", "evictions", 311),
    ("rank_disks", "disk_cli", "iops", 312),
    ("rank_pools", "pool_cli", "active", 313),
    ("rank_peers", "peer_cli", "rtt_ms", 314),
    ("rank_scans", "scan_cli", "findings", 315),
]

_CLI_PY_TEST: list[tuple[str, str, str, int]] = [
    ("rank_gliders", "glider_cli", "altitude", 9301),
    ("rank_beacons", "beacon_cli", "signal_db", 9302),
]

_CLI_PIPE_TRAIN: list[tuple[str, str, str, str, int]] = [
    # (slug, runner_name, worker_name, exclude_val, seed)
    ("pipe_billing", "run_billing", "sum_billing", "void", 401),
    ("pipe_shipping", "run_shipping", "sum_shipping", "cancelled", 402),
    ("pipe_telemetry", "run_telemetry", "sum_telemetry", "dropped", 403),
    ("pipe_inventory", "run_inventory", "sum_inventory", "damaged", 404),
    ("pipe_payroll", "run_payroll", "sum_payroll", "draft", 405),
    ("pipe_tickets", "run_tickets", "sum_tickets", "spam", 406),
    ("pipe_sensors", "run_sensors", "sum_sensors", "offline", 407),
    ("pipe_audits", "run_audits", "sum_audits", "ignored", 408),
    ("pipe_grants", "run_grants", "sum_grants", "revoked", 409),
    ("pipe_claims", "run_claims", "sum_claims", "rejected", 410),
    ("pipe_batches", "run_batches", "sum_batches", "aborted", 411),
    ("pipe_imports", "run_imports", "sum_imports", "skipped", 412),
    ("pipe_exports", "run_exports", "sum_exports", "failed", 413),
    ("pipe_meters", "run_meters", "sum_meters", "stale", 414),
    ("pipe_frames", "run_frames", "sum_frames", "corrupt", 415),
]

_CLI_PIPE_TEST: list[tuple[str, str, str, str, int]] = [
    ("pipe_voyages", "run_voyages", "sum_voyages", "berthed", 9401),
    ("pipe_assays", "run_assays", "sum_assays", "tainted", 9402),
]


def _generate_cli_debug_tasks(split: str) -> list[dict[str, Any]]:
    py_specs = _CLI_PY_TRAIN if split == "train" else _CLI_PY_TEST
    pipe_specs = _CLI_PIPE_TRAIN if split == "train" else _CLI_PIPE_TEST
    tasks: list[dict[str, Any]] = []

    for idx, (slug, cli_name, metric_key, seed) in enumerate(py_specs):
        tid = f"pi_term_cli_py_{split}_{idx:02d}_{slug}"
        repo = f"pi_term/cli_debug/{slug}"
        scenario_key = f"cli_debug::python_cli::{slug}"
        rng = random.Random(seed)
        names = [f"{slug.split('_')[1]}_{ch}" for ch in ("delta", "alpha", "gamma", "beta", "omega", "sigma")]
        vals = [rng.randint(10, 90) for _ in range(4)]
        # Guarantee an exact tie so tie-breaking (-metric, name) is tested!
        tie_val = vals[0]
        records = [
            {"name": names[0], metric_key: tie_val},
            {"name": names[1], metric_key: tie_val},
            {"name": names[2], metric_key: tie_val + 25},
            {"name": names[3], metric_key: max(1, tie_val - 15)},
            {"name": names[4], metric_key: tie_val + 10},
            {"name": names[5], metric_key: 5},
        ]
        sample_jsonl = "\n".join(json.dumps(r) for r in records) + "\n"

        buggy_cli = f'''#!/usr/bin/env python3
"""Filter and rank JSONL records by `{metric_key}`."""
import argparse
import json
import sys
from pathlib import Path


def load_records(input_path: str | None) -> list[dict]:
    # Bug 1: does not handle stdin when input_path is None or "-"
    p = Path(input_path)
    if not p.exists():
        print(f"File not found: {{input_path}}")
        sys.exit(0)  # Bug 2: exits 0 instead of 2 on missing file
    rows = []
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="{cli_name}")
    parser.add_argument("input", nargs="?", default="-", help="JSONL file path or '-' for stdin")
    parser.add_argument("--min-val", type=int, default=0)
    parser.add_argument("--top", type=int, default=3)
    parser.add_argument("--json", action="store_true", dest="as_json")
    parser.add_argument("--strict", action="store_true", help="Exit 2 if no records match")
    ns = parser.parse_args(argv)

    rows = load_records(ns.input)
    # Bug 3: diagnostic print goes to stdout, corrupting --json!
    print(f"Loaded {{len(rows)}} records")

    filtered = [r for r in rows if int(r["{metric_key}"]) >= ns.min_val]
    if not filtered and ns.strict:
        print("No matching records")
        return 0  # Bug 2b: should exit 2 with message on stderr

    # Bug 4: wrong tie-break (sorts descending by name too) and off-by-one top slice
    filtered.sort(key=lambda r: (int(r["{metric_key}"]), r["name"]), reverse=True)
    top_rows = filtered[: max(0, ns.top - 1)]

    if ns.as_json:
        print(json.dumps(top_rows))
    else:
        for r in top_rows:
            print(f"{{r['name']}}={{r['{metric_key}']}}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''
        gold_cli = f'''#!/usr/bin/env python3
"""Filter and rank JSONL records by `{metric_key}`."""
import argparse
import json
import sys
from pathlib import Path


def load_records(input_path: str | None) -> list[dict]:
    if not input_path or input_path == "-":
        raw_text = sys.stdin.read()
    else:
        p = Path(input_path)
        if not p.exists():
            print(f"Error: file not found: {{input_path}}", file=sys.stderr)
            raise SystemExit(2)
        raw_text = p.read_text(encoding="utf-8")
    rows = []
    for line in raw_text.splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="{cli_name}")
    parser.add_argument("input", nargs="?", default="-", help="JSONL file path or '-' for stdin")
    parser.add_argument("--min-val", type=int, default=0)
    parser.add_argument("--top", type=int, default=3)
    parser.add_argument("--json", action="store_true", dest="as_json")
    parser.add_argument("--strict", action="store_true", help="Exit 2 if no records match")
    ns = parser.parse_args(argv)

    rows = load_records(ns.input)
    print(f"Loaded {{len(rows)}} records", file=sys.stderr)

    filtered = [r for r in rows if int(r["{metric_key}"]) >= ns.min_val]
    if not filtered and ns.strict:
        print("Error: no matching records", file=sys.stderr)
        return 2

    filtered.sort(key=lambda r: (-int(r["{metric_key}"]), str(r["name"])))
    top_rows = filtered[: max(0, ns.top)]

    if ns.as_json:
        print(json.dumps(top_rows))
    else:
        for r in top_rows:
            print(f"{{r['name']}}={{r['{metric_key}']}}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''
        basic_test = f'''import subprocess, sys


def test_smoke_runs():
    cp = subprocess.run([sys.executable, "{cli_name}.py", "fixtures/sample.jsonl"], capture_output=True, text=True)
    assert cp.returncode == 0
'''
        prompt = (
            f"Debug and fix `{cli_name}.py` (a CLI that reads JSONL records containing `name` and `{metric_key}`).\n\n"
            "Known failures to fix:\n"
            "1. Stdin support: when no input path is supplied or the input path is `\"-\"`, read JSONL lines from `stdin`.\n"
            "2. Clean stdout/stderr separation: `--json` must output ONLY valid JSON on `stdout` (any diagnostic or error messages must go to `stderr`).\n"
            "3. Proper exit codes: exit with code `2` (and error text on `stderr`) when the input file does not exist OR when `--strict` is set and zero records match `--min-val`.\n"
            f"4. Exact ranking & limit: sort matching records by `(-int(record[\"{metric_key}\"]), record[\"name\"])` (descending `{metric_key}`, ascending `name` on ties) and return up to `--top N` records (not `N - 1`).\n"
            "5. Verify all behaviors via `bash` (including piping stdin and parsing `--json` output)."
        )
        verify_script = f'''import json, subprocess, sys

# 1. File input + --json + exact top & tie-breaking
cp = subprocess.run(
    [sys.executable, "{cli_name}.py", "fixtures/sample.jsonl", "--min-val", "{tie_val}", "--top", "4", "--json"],
    capture_output=True, text=True, check=True,
)
data = json.loads(cp.stdout)
expected = sorted(
    [r for r in {records!r} if r["{metric_key}"] >= {tie_val}],
    key=lambda r: (-r["{metric_key}"], r["name"]),
)[:4]
assert data == expected, f"Mismatch: {{data}} != {{expected}}"

# 2. Stdin piping with implicit default "-" and explicit "-"
pipe_in = "\\n".join(json.dumps(r) for r in [
    {{"name": "zeta", "{metric_key}": 50}},
    {{"name": "alpha", "{metric_key}": 50}},
    {{"name": "mid", "{metric_key}": 75}},
]) + "\\n"
for extra in ([], ["-"]):
    cp2 = subprocess.run(
        [sys.executable, "{cli_name}.py", *extra, "--top", "2", "--json"],
        input=pipe_in, capture_output=True, text=True, check=True,
    )
    out2 = json.loads(cp2.stdout)
    assert out2 == [{{"name": "mid", "{metric_key}": 75}}, {{"name": "alpha", "{metric_key}": 50}}], out2

# 3. --strict empty match exits 2 with stderr
cp3 = subprocess.run(
    [sys.executable, "{cli_name}.py", "fixtures/sample.jsonl", "--min-val", "999999", "--strict", "--json"],
    capture_output=True, text=True,
)
assert cp3.returncode == 2, f"Expected exit code 2 for --strict empty, got {{cp3.returncode}}"
assert cp3.stderr.strip() != "", "Expected error on stderr for --strict empty"
assert cp3.stdout.strip() == "", f"Unexpected stdout on error: {{cp3.stdout}}"

# 4. Missing file exits 2 with stderr
cp4 = subprocess.run(
    [sys.executable, "{cli_name}.py", "fixtures/does_not_exist.jsonl", "--json"],
    capture_output=True, text=True,
)
assert cp4.returncode == 2, f"Expected exit code 2 for missing file, got {{cp4.returncode}}"
assert cp4.stderr.strip() != "", "Expected error on stderr for missing file"
print("PASS")
'''
        tasks.append(
            _make_terminal_task(
                task_id=tid,
                split=split,
                archetype="cli_debug",
                repo=repo,
                scenario_key=scenario_key,
                title=f"Fix stdin, JSON stdout, exit codes, and sorting in {cli_name}.py",
                prompt=prompt,
                workspace_files={
                    f"{cli_name}.py": buggy_cli,
                    "fixtures/sample.jsonl": sample_jsonl,
                    "tests/test_cli.py": basic_test,
                },
                verify_script=verify_script,
                gold_files={f"{cli_name}.py": gold_cli},
                metadata={"variant": "python_cli", "cli_name": cli_name},
            )
        )

    for idx, (slug, runner, worker, exclude_val, seed) in enumerate(pipe_specs):
        tid = f"pi_term_cli_pipe_{split}_{idx:02d}_{slug}"
        repo = f"pi_term/cli_debug/{slug}"
        scenario_key = f"cli_debug::bash_python_pipe::{slug}"
        rng = random.Random(seed)
        v1, v2, v3, v4 = rng.randint(10, 40), rng.randint(15, 50), rng.randint(20, 60), rng.randint(5, 30)

        csv_a = f"id,category,status,value\n1, core , active , {v1}\n2, edge , {exclude_val} , 999\n3, core , active , {v2}\n"
        csv_b = f"id,category,status,value\n4, edge , active , {v3}\n5, core , {exclude_val} , 500\n6, edge , active , {v4}\n"

        buggy_sh = f'''#!/usr/bin/env bash
# Buggy wrapper: missing strict mode, unquoted filenames with spaces, swallows errors!
DATA_DIR=$1
shift || true
if [ ! -d $DATA_DIR ]; then
    echo "Missing dir"
    exit 0
fi
FILES=$(ls $DATA_DIR/*.csv 2>/dev/null)
python tools/{worker}.py $FILES || true
'''
        gold_sh = f'''#!/usr/bin/env bash
set -euo pipefail
if [ $# -lt 1 ]; then
    echo "Usage: $0 <data_dir> [extra worker args...]" >&2
    exit 2
fi
DATA_DIR="$1"
shift
if [ ! -d "$DATA_DIR" ]; then
    echo "Error: directory not found: $DATA_DIR" >&2
    exit 2
fi
shopt -s nullglob
FILES=("$DATA_DIR"/*.csv)
if [ ${{#FILES[@]}} -eq 0 ]; then
    echo "Error: no CSV files found in $DATA_DIR" >&2
    exit 2
fi
python tools/{worker}.py "$@" -- "${{FILES[@]}}"
'''
        buggy_worker = f'''import argparse
import csv
import json
from pathlib import Path


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--exclude-status", default="{exclude_val}")
    p.add_argument("files", nargs="+")
    ns = p.parse_args(argv)

    totals: dict[str, int] = {{}}
    row_count = 0
    for fpath in ns.files:
        with Path(fpath).open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                # Bug: does not strip whitespace and ignores --exclude-status!
                cat = row["category"]
                val = int(row["value"])
                totals[cat] = totals.get(cat, 0) + val
                row_count += 1
    print(json.dumps({{"rows": row_count, "by_category": totals}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''
        gold_worker = f'''import argparse
import csv
import json
from pathlib import Path


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--exclude-status", default="{exclude_val}")
    p.add_argument("files", nargs="+")
    ns = p.parse_args(argv)

    exclude = ns.exclude_status.strip().lower()
    totals: dict[str, int] = {{}}
    row_count = 0
    for fpath in ns.files:
        with Path(fpath).open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                status = row["status"].strip().lower()
                if exclude and status == exclude:
                    continue
                cat = row["category"].strip()
                val = int(row["value"].strip())
                totals[cat] = totals.get(cat, 0) + val
                row_count += 1
    ordered = {{k: totals[k] for k in sorted(totals)}}
    print(json.dumps({{"rows": row_count, "total": sum(ordered.values()), "by_category": ordered}}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''
        prompt = (
            f"Fix the bash+Python data pipeline in `scripts/{runner}.sh` and `tools/{worker}.py`.\n\n"
            "Requirements:\n"
            f"1. `scripts/{runner}.sh <data_dir> [extra worker flags...]` must:\n"
            "   - Use strict bash error handling (`set -euo pipefail`) and NOT swallow worker failures (`|| true`).\n"
            "   - Exit with non-zero status (and error on `stderr`) if `<data_dir>` is missing, does not exist, or has no `*.csv` files.\n"
            "   - Properly quote paths so CSV filenames containing spaces (like `data/batch 01.csv`) work seamlessly.\n"
            "   - Forward any extra CLI flags after `<data_dir>` (e.g., `--exclude-status active`) cleanly to `tools/{worker}.py`.\n"
            f"2. `tools/{worker}.py` must:\n"
            f"   - Strip surrounding whitespace from `category`, `status`, and `value`.\n"
            f"   - Skip rows whose stripped lowercased `status` matches `--exclude-status` (default `\"{exclude_val}\"`).\n"
            "   - Print a single JSON object on stdout with exact keys `rows` (count of included rows), `total` (sum of included values), and `by_category` (sorted map of category -> integer sum).\n"
            f"3. Test with `bash scripts/{runner}.sh data`."
        )
        verify_script = f'''import json, subprocess, tempfile
from pathlib import Path

# 1. Run on workspace data/ (contains filenames with spaces!)
cp = subprocess.run(["bash", "scripts/{runner}.sh", "data"], capture_output=True, text=True)
assert cp.returncode == 0, f"Runner failed: rc={{cp.returncode}} stderr={{cp.stderr}}"
out = json.loads(cp.stdout)
expected = {{
    "rows": 4,
    "total": {v1 + v2 + v3 + v4},
    "by_category": {{"core": {v1 + v2}, "edge": {v3 + v4}}},
}}
assert out == expected, f"Expected {{expected}}, got {{out}}"

# 2. Forwarded flag --exclude-status active should include only {exclude_val} rows!
cp2 = subprocess.run(
    ["bash", "scripts/{runner}.sh", "data", "--exclude-status", "active"],
    capture_output=True, text=True,
)
assert cp2.returncode == 0, f"Flag forwarding failed: {{cp2.stderr}}"
out2 = json.loads(cp2.stdout)
assert out2 == {{"rows": 2, "total": 1499, "by_category": {{"core": 500, "edge": 999}}}}, out2

# 3. Missing directory must exit non-zero
cp3 = subprocess.run(["bash", "scripts/{runner}.sh", "no_such_dir"], capture_output=True, text=True)
assert cp3.returncode != 0, "Expected non-zero exit for missing directory"

# 4. Unseen directory with multi-space filename
with tempfile.TemporaryDirectory() as td:
    p = Path(td) / "extra batch  file.csv"
    p.write_text("id,category,status,value\\n1, alpha , ok , 7\\n2, alpha , {exclude_val} , 99\\n", encoding="utf-8")
    cp4 = subprocess.run(["bash", "scripts/{runner}.sh", td], capture_output=True, text=True)
    assert cp4.returncode == 0, cp4.stderr
    assert json.loads(cp4.stdout) == {{"rows": 1, "total": 7, "by_category": {{"alpha": 7}}}}
print("PASS")
'''
        tasks.append(
            _make_terminal_task(
                task_id=tid,
                split=split,
                archetype="cli_debug",
                repo=repo,
                scenario_key=scenario_key,
                title=f"Fix bash quoting, error propagation, and CSV worker in {runner}.sh",
                prompt=prompt,
                workspace_files={
                    f"scripts/{runner}.sh": buggy_sh,
                    f"tools/{worker}.py": buggy_worker,
                    "data/batch 01.csv": csv_a,
                    "data/batch 02.csv": csv_b,
                },
                setup_cmds=[f"chmod +x scripts/{runner}.sh"],
                verify_script=verify_script,
                gold_files={f"scripts/{runner}.sh": gold_sh, f"tools/{worker}.py": gold_worker},
                metadata={"variant": "bash_python_pipe", "cli_name": runner},
            )
        )
    return tasks


# ===========================================================================
# Archetype D: Log Triage & Structured Data Pipeline Scripts
# ===========================================================================
_LOG_ACCESS_TRAIN: list[tuple[str, str, str, tuple[str, ...], int]] = [
    # (slug, script_name, report_name, services, seed)
    ("triage_edge", "analyze_edge", "edge_report.json", ("gateway", "auth", "billing"), 501),
    ("triage_shop", "analyze_shop", "shop_report.json", ("catalog", "cart", "checkout"), 502),
    ("triage_media", "analyze_media", "media_report.json", ("ingest", "transcode", "cdn"), 503),
    ("triage_chat", "analyze_chat", "chat_report.json", ("presence", "relay", "push"), 504),
    ("triage_bank", "analyze_bank", "bank_report.json", ("ledger", "kyc", "wire"), 505),
    ("triage_ride", "analyze_ride", "ride_report.json", ("match", "geo", "fare"), 506),
    ("triage_mail", "analyze_mail", "mail_report.json", ("mx", "spam", "dkim"), 507),
    ("triage_docs", "analyze_docs", "docs_report.json", ("render", "index", "export"), 508),
    ("triage_iot", "analyze_iot", "iot_report.json", ("broker", "rule", "alert"), 509),
    ("triage_ads", "analyze_ads", "ads_report.json", ("bid", "click", "budget"), 510),
    ("triage_search", "analyze_search", "search_report.json", ("query", "rank", "suggest"), 511),
    ("triage_ci", "analyze_ci", "ci_report.json", ("runner", "cache", "artifact"), 512),
    ("triage_dns", "analyze_dns", "dns_report.json", ("resolver", "zone", "health"), 513),
    ("triage_crm", "analyze_crm", "crm_report.json", ("lead", "sync", "webhook"), 514),
    ("triage_erp", "analyze_erp", "erp_report.json", ("stock", "invoice", "dispatch"), 515),
]

_LOG_ACCESS_TEST: list[tuple[str, str, str, tuple[str, ...], int]] = [
    ("triage_sat", "analyze_sat", "sat_report.json", ("uplink", "orbit", "beacon"), 9501),
    ("triage_port", "analyze_port", "port_report.json", ("customs", "crane", "berth"), 9502),
]

_LOG_CSV_TRAIN: list[tuple[str, str, str, tuple[str, ...], int, int]] = [
    # (slug, script_name, report_name, pipelines, sla_ms, seed)
    ("csv_compile", "rollup_compile", "compile_summary.json", ("lint", "build", "unit"), 4000, 601),
    ("csv_etl", "rollup_etl", "etl_summary.json", ("extract", "clean", "load"), 3500, 602),
    ("csv_ml", "rollup_ml", "ml_summary.json", ("prep", "train", "eval"), 5000, 603),
    ("csv_sec", "rollup_sec", "sec_summary.json", ("sast", "dast", "sbom"), 2800, 604),
    ("csv_release", "rollup_release", "release_summary.json", ("pack", "sign", "publish"), 3200, 605),
    ("csv_backup", "rollup_backup", "backup_summary.json", ("snap", "verify", "archive"), 4500, 606),
    ("csv_ingest", "rollup_ingest", "ingest_summary.json", ("parse", "enrich", "sink"), 2500, 607),
    ("csv_deploy", "rollup_deploy", "deploy_summary.json", ("plan", "apply", "smoke"), 3800, 608),
    ("csv_video", "rollup_video", "video_summary.json", ("probe", "encode", "thumb"), 4200, 609),
    ("csv_audio", "rollup_audio", "audio_summary.json", ("norm", "mix", "master"), 3100, 610),
    ("csv_geo", "rollup_geo", "geo_summary.json", ("tile", "route", "snap"), 2900, 611),
    ("csv_audit", "rollup_audit", "audit_summary.json", ("collect", "hash", "seal"), 3600, 612),
    ("csv_sync", "rollup_sync", "sync_summary.json", ("diff", "transfer", "check"), 3300, 613),
    ("csv_index", "rollup_index", "index_summary.json", ("crawl", "tokenize", "merge"), 4100, 614),
    ("csv_report", "rollup_report", "report_summary.json", ("query", "pivot", "pdf"), 2700, 615),
]

_LOG_CSV_TEST: list[tuple[str, str, str, tuple[str, ...], int, int]] = [
    ("csv_sonar", "rollup_sonar", "sonar_summary.json", ("ping", "filter", "map"), 3400, 9601),
    ("csv_lidar", "rollup_lidar", "lidar_summary.json", ("scan", "align", "mesh"), 3900, 9602),
]


def _synth_access_logs(services: tuple[str, ...], seed: int) -> tuple[str, str, str, dict[str, Any]]:
    rng = random.Random(seed)
    endpoints = [f"/v1/{s}/{op}" for s in services for op in ("get", "post")]
    lines_a = ["# Access log shard 01"]
    lines_b = ["# Access log shard 02"]

    per_svc_lat: dict[str, list[int]] = {s: [] for s in services}
    per_svc_err: dict[str, int] = {s: 0 for s in services}
    ep_lats: dict[str, list[int]] = {}
    total_reqs = 0

    for i in range(28):
        svc = services[i % len(services)]
        ep = f"/v1/{svc}/{'post' if (i % 3 == 0) else 'get'}"
        status = rng.choice([200, 200, 200, 201, 400, 404, 500, 502, 503])
        lat = rng.randint(15, 650)
        line = f"ts=2026-03-01T10:{i // 60:02d}:{i % 60:02d}Z service={svc} endpoint={ep} status={status} latency_ms={lat}"
        if i < 14:
            lines_a.append(line)
        else:
            lines_b.append(line)
        total_reqs += 1
        per_svc_lat[svc].append(lat)
        if 500 <= status <= 599:
            per_svc_err[svc] += 1
        ep_lats.setdefault(ep, []).append(lat)

    lines_a.append("")
    lines_b.append("# end of shard")

    err_lines: list[str] = []
    crit_ids: set[str] = set()
    malformed = 0
    for i in range(6):
        inc = f"INC-{seed % 1000}-{10 + (i % 4)}"
        sev = "CRITICAL" if i in (0, 2, 4, 5) else "WARN"
        svc = services[i % len(services)]
        err_lines.append(json.dumps({"incident_id": inc, "service": svc, "severity": sev, "msg": f"evt-{i}"}))
        if sev == "CRITICAL":
            crit_ids.add(inc)
    # Inject 2 malformed lines + 1 non-object JSON line
    err_lines.insert(2, '{"incident_id": "BROKEN_TRUNCATED')
    err_lines.insert(5, "not valid json at all")
    err_lines.append("[1, 2, 3]")
    malformed = 3

    svc_summary: dict[str, Any] = {}
    for svc in sorted(services):
        lats = sorted(per_svc_lat[svc])
        n = len(lats)
        p95 = lats[max(0, math.ceil(0.95 * n) - 1)]
        svc_summary[svc] = {
            "requests": n,
            "errors_5xx": per_svc_err[svc],
            "error_rate": round(per_svc_err[svc] / n, 4),
            "p95_latency_ms": p95,
        }

    ep_stats = [
        {"endpoint": ep, "avg_latency_ms": round(sum(vs) / len(vs), 2)}
        for ep, vs in ep_lats.items()
    ]
    ep_stats.sort(key=lambda x: (-x["avg_latency_ms"], x["endpoint"]))
    expected = {
        "total_requests": total_reqs,
        "malformed_error_lines": malformed,
        "services": svc_summary,
        "top_slow_endpoints": ep_stats[:3],
        "unique_critical_incidents": sorted(crit_ids),
    }
    return "\n".join(lines_a) + "\n", "\n".join(lines_b) + "\n", "\n".join(err_lines) + "\n", expected


def _synth_csv_telemetry(pipelines: tuple[str, ...], sla_ms: int, seed: int) -> tuple[str, str, str, dict[str, Any]]:
    rng = random.Random(seed)
    header = "job_id,pipeline,attempt,duration,unit,status"
    rows_a = [header]
    rows_b = [header]
    all_raw: list[tuple[str, str, int, str, str, str]] = []

    for i in range(12):
        jid = f"JOB-{seed % 1000}-{i:02d}"
        pipe = pipelines[i % len(pipelines)]
        unit = "s" if i % 3 == 0 else "ms"
        dur_ms = rng.randint(800, sla_ms + 1800)
        dur_str = f"{dur_ms / 1000:.3f}" if unit == "s" else str(dur_ms)
        st = "ok" if i % 4 != 3 else "fail"
        all_raw.append((jid, pipe, 1, dur_str, unit, st))
        if i in (1, 4, 7):
            # Retry with higher attempt (should overwrite attempt 1!)
            dur_ms2 = rng.randint(500, sla_ms + 1200)
            unit2 = "ms" if unit == "s" else "s"
            dur_str2 = f"{dur_ms2 / 1000:.3f}" if unit2 == "s" else str(dur_ms2)
            all_raw.append((jid, pipe, 2, dur_str2, unit2, "ok"))

    # Add 2 malformed duration rows (must be skipped & counted!)
    all_raw.append((f"JOB-{seed % 1000}-BAD1", pipelines[0], 1, "", "ms", "fail"))
    all_raw.append((f"JOB-{seed % 1000}-BAD2", pipelines[1], 1, "N/A", "s", "fail"))

    for idx, r in enumerate(all_raw):
        line = ",".join(str(x) for x in r)
        if idx % 2 == 0:
            rows_a.append(line)
        else:
            rows_b.append(line)

    # Compute exact ground truth
    skipped = 0
    latest: dict[str, tuple[int, str, int, str]] = {}
    for jid, pipe, att, dur_s, unit, st in all_raw:
        try:
            val = float(dur_s)
        except ValueError:
            skipped += 1
            continue
        ms = round(val * 1000) if unit == "s" else round(val)
        prev = latest.get(jid)
        if prev is None or att > prev[0]:
            latest[jid] = (att, pipe, ms, st)

    breaches = sorted(jid for jid, (_, _, ms, _) in latest.items() if ms > sla_ms)
    by_pipe: dict[str, dict[str, int]] = {}
    for jid, (_, pipe, ms, st) in latest.items():
        slot = by_pipe.setdefault(pipe, {"jobs": 0, "passed": 0, "total_duration_ms": 0, "max_duration_ms": 0})
        slot["jobs"] += 1
        if st == "ok":
            slot["passed"] += 1
        slot["total_duration_ms"] += ms
        slot["max_duration_ms"] = max(slot["max_duration_ms"], ms)

    expected = {
        "unique_jobs": len(latest),
        "skipped_rows": skipped,
        "sla_breaches": breaches,
        "by_pipeline": {k: by_pipe[k] for k in sorted(by_pipe)},
    }
    sla_json = json.dumps({"max_duration_ms": sla_ms}, indent=2) + "\n"
    return "\n".join(rows_a) + "\n", "\n".join(rows_b) + "\n", sla_json, expected


def _generate_log_pipeline_tasks(split: str) -> list[dict[str, Any]]:
    acc_specs = _LOG_ACCESS_TRAIN if split == "train" else _LOG_ACCESS_TEST
    csv_specs = _LOG_CSV_TRAIN if split == "train" else _LOG_CSV_TEST
    tasks: list[dict[str, Any]] = []

    for idx, (slug, script_name, report_name, services, seed) in enumerate(acc_specs):
        tid = f"pi_term_log_acc_{split}_{idx:02d}_{slug}"
        repo = f"pi_term/log_pipeline/{slug}"
        scenario_key = f"log_pipeline::access_error_triage::{slug}"

        log1, log2, err_jl, expected = _synth_access_logs(services, seed)
        h_log1, h_log2, h_err_jl, h_expected = _synth_access_logs(
            (f"{services[0]}_h", f"{services[1]}_h"), seed + 7777
        )

        gold_script = f'''#!/usr/bin/env python3
"""Reproducible log triage script for {slug}."""
import argparse
import json
import math
from pathlib import Path


def parse_kv_line(line: str) -> dict[str, str]:
    out = {{}}
    for tok in line.split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            out[k] = v
    return out


def analyze_logs(logs_dir: Path) -> dict:
    per_svc_lat: dict[str, list[int]] = {{}}
    per_svc_err: dict[str, int] = {{}}
    ep_lats: dict[str, list[int]] = {{}}
    total_requests = 0

    for fp in sorted(logs_dir.glob("access_*.log")):
        for raw in fp.read_text(encoding="utf-8").splitlines():
            s = raw.strip()
            if not s or s.startswith("#"):
                continue
            kv = parse_kv_line(s)
            svc = kv["service"]
            ep = kv["endpoint"]
            status = int(kv["status"])
            lat = int(kv["latency_ms"])
            total_requests += 1
            per_svc_lat.setdefault(svc, []).append(lat)
            per_svc_err.setdefault(svc, 0)
            if 500 <= status <= 599:
                per_svc_err[svc] += 1
            ep_lats.setdefault(ep, []).append(lat)

    malformed_error_lines = 0
    crit_ids: set[str] = set()
    err_path = logs_dir / "errors.jsonl"
    if err_path.exists():
        for raw in err_path.read_text(encoding="utf-8").splitlines():
            s = raw.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except ValueError:
                malformed_error_lines += 1
                continue
            if not isinstance(obj, dict):
                malformed_error_lines += 1
                continue
            if obj.get("severity") == "CRITICAL" and "incident_id" in obj:
                crit_ids.add(str(obj["incident_id"]))

    svc_summary = {{}}
    for svc in sorted(per_svc_lat):
        lats = sorted(per_svc_lat[svc])
        n = len(lats)
        p95 = lats[max(0, math.ceil(0.95 * n) - 1)]
        errs = per_svc_err.get(svc, 0)
        svc_summary[svc] = {{
            "requests": n,
            "errors_5xx": errs,
            "error_rate": round(errs / n, 4),
            "p95_latency_ms": p95,
        }}

    ep_stats = [
        {{"endpoint": ep, "avg_latency_ms": round(sum(vs) / len(vs), 2)}}
        for ep, vs in ep_lats.items()
    ]
    ep_stats.sort(key=lambda x: (-x["avg_latency_ms"], x["endpoint"]))
    return {{
        "total_requests": total_requests,
        "malformed_error_lines": malformed_error_lines,
        "services": svc_summary,
        "top_slow_endpoints": ep_stats[:3],
        "unique_critical_incidents": sorted(crit_ids),
    }}


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--logs-dir", default="logs")
    p.add_argument("--out", default="{report_name}")
    ns = p.parse_args(argv)
    report = analyze_logs(Path(ns.logs_dir))
    Path(ns.out).write_text(json.dumps(report, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''
        prompt = (
            f"The `logs/` directory contains multi-file service access logs (`access_*.log`) and an error event stream (`errors.jsonl`).\n\n"
            "Requirements:\n"
            f"1. Inspect the log files in `logs/` using `ls`/`read` to see their exact format (note comments `#`, blank lines, duplicate incident IDs, and malformed JSON lines).\n"
            f"2. Write a reproducible Python script `{script_name}.py` accepting `--logs-dir` (default `\"logs\"`) and `--out` (default `\"{report_name}\"`) that writes a JSON report with exact keys:\n"
            "   - `total_requests`: total parsed access log lines across all `access_*.log` files (skipping blank and `#` comment lines).\n"
            "   - `malformed_error_lines`: count of non-empty lines in `errors.jsonl` that fail JSON parsing OR decode to a non-object JSON value.\n"
            "   - `services`: dict keyed by sorted service name, each containing:\n"
            "       * `requests`: int\n"
            "       * `errors_5xx`: count of requests with `500 <= status <= 599`\n"
            "       * `error_rate`: `round(errors_5xx / requests, 4)`\n"
            "       * `p95_latency_ms`: nearest-rank 95th percentile (`sorted_lats[max(0, math.ceil(0.95 * n) - 1)]`)\n"
            "   - `top_slow_endpoints`: top 3 endpoints sorted by `(-avg_latency_ms, endpoint)` where `avg_latency_ms = round(sum(lats) / len(lats), 2)` -> `[{\"endpoint\": ..., \"avg_latency_ms\": ...}]`.\n"
            "   - `unique_critical_incidents`: sorted list of unique `incident_id` strings from valid object lines in `errors.jsonl` where `severity == \"CRITICAL\"`.\n"
            f"3. Run `python {script_name}.py` via `bash` to generate `{report_name}`, and verify your script also generalizes to arbitrary `--logs-dir` inputs."
        )
        verify_script = f'''import json, subprocess, sys, tempfile
from pathlib import Path

assert Path("{script_name}.py").is_file(), "Missing {script_name}.py"
assert Path("{report_name}").is_file(), "Missing {report_name}"

got = json.loads(Path("{report_name}").read_text(encoding="utf-8"))
expected = {expected!r}
assert got == expected, f"Workspace report mismatch:\\ngot={{got}}\\nexp={{expected}}"

# Anti-cheat generalization check on unseen logs in /tmp
with tempfile.TemporaryDirectory() as td:
    ld = Path(td) / "logs"
    ld.mkdir()
    (ld / "access_01.log").write_text({h_log1!r}, encoding="utf-8")
    (ld / "access_02.log").write_text({h_log2!r}, encoding="utf-8")
    (ld / "errors.jsonl").write_text({h_err_jl!r}, encoding="utf-8")
    out_p = Path(td) / "out.json"
    cp = subprocess.run(
        [sys.executable, "{script_name}.py", "--logs-dir", str(ld), "--out", str(out_p)],
        capture_output=True, text=True,
    )
    assert cp.returncode == 0, f"Script failed on hidden logs: {{cp.stderr}}"
    got_h = json.loads(out_p.read_text(encoding="utf-8"))
    exp_h = {h_expected!r}
    assert got_h == exp_h, f"Hidden logs mismatch:\\ngot={{got_h}}\\nexp={{exp_h}}"
print("PASS")
'''
        tasks.append(
            _make_terminal_task(
                task_id=tid,
                split=split,
                archetype="log_pipeline",
                repo=repo,
                scenario_key=scenario_key,
                title=f"Build log triage script {script_name}.py and generate {report_name}",
                prompt=prompt,
                workspace_files={
                    "logs/access_01.log": log1,
                    "logs/access_02.log": log2,
                    "logs/errors.jsonl": err_jl,
                },
                verify_script=verify_script,
                gold_files={f"{script_name}.py": gold_script},
                gold_cmds=[f"python {script_name}.py"],
                metadata={"variant": "access_error_triage", "script_name": script_name},
            )
        )

    for idx, (slug, script_name, report_name, pipelines, sla_ms, seed) in enumerate(csv_specs):
        tid = f"pi_term_log_csv_{split}_{idx:02d}_{slug}"
        repo = f"pi_term/log_pipeline/{slug}"
        scenario_key = f"log_pipeline::csv_metrics::{slug}"

        csv_a, csv_b, sla_json, expected = _synth_csv_telemetry(pipelines, sla_ms, seed)
        h_csv_a, h_csv_b, h_sla_json, h_expected = _synth_csv_telemetry(
            (f"{pipelines[0]}_h", f"{pipelines[1]}_h"), sla_ms - 300, seed + 8888
        )

        gold_script = f'''#!/usr/bin/env python3
"""Reproducible CSV metrics rollup script for {slug}."""
import argparse
import csv
import json
from pathlib import Path


def rollup(input_dir: Path) -> dict:
    sla_cfg = json.loads((input_dir / "sla.json").read_text(encoding="utf-8"))
    max_sla = int(sla_cfg["max_duration_ms"])

    skipped_rows = 0
    latest: dict[str, tuple[int, str, int, str]] = {{}}
    for fp in sorted(input_dir.glob("*.csv")):
        with fp.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                dur_raw = (row.get("duration") or "").strip()
                try:
                    val = float(dur_raw)
                except ValueError:
                    skipped_rows += 1
                    continue
                unit = (row.get("unit") or "ms").strip().lower()
                ms = round(val * 1000) if unit == "s" else round(val)
                jid = row["job_id"].strip()
                pipe = row["pipeline"].strip()
                att = int(row["attempt"].strip())
                st = row["status"].strip().lower()
                prev = latest.get(jid)
                if prev is None or att > prev[0]:
                    latest[jid] = (att, pipe, ms, st)

    breaches = sorted(jid for jid, (_, _, ms, _) in latest.items() if ms > max_sla)
    by_pipe: dict[str, dict[str, int]] = {{}}
    for _, pipe, ms, st in latest.values():
        slot = by_pipe.setdefault(pipe, {{"jobs": 0, "passed": 0, "total_duration_ms": 0, "max_duration_ms": 0}})
        slot["jobs"] += 1
        if st == "ok":
            slot["passed"] += 1
        slot["total_duration_ms"] += ms
        slot["max_duration_ms"] = max(slot["max_duration_ms"], ms)

    return {{
        "unique_jobs": len(latest),
        "skipped_rows": skipped_rows,
        "sla_breaches": breaches,
        "by_pipeline": {{k: by_pipe[k] for k in sorted(by_pipe)}},
    }}


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--input-dir", default="telemetry")
    p.add_argument("--out", default="{report_name}")
    ns = p.parse_args(argv)
    res = rollup(Path(ns.input_dir))
    Path(ns.out).write_text(json.dumps(res, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''
        prompt = (
            "The `telemetry/` directory contains multiple CSV job run shards (`*.csv`) and `sla.json` (`{\"max_duration_ms\": ...}`).\n\n"
            "Requirements:\n"
            "1. Inspect the CSV files and `sla.json` in `telemetry/`.\n"
            f"2. Write `{script_name}.py` accepting `--input-dir` (default `\"telemetry\"`) and `--out` (default `\"{report_name}\"`) that:\n"
            "   - Reads all `*.csv` files in `--input-dir` (`job_id,pipeline,attempt,duration,unit,status`).\n"
            "   - Skips any row whose `duration` is blank or non-numeric, counting them in `skipped_rows`.\n"
            "   - Converts `duration` to integer milliseconds: `round(float(duration) * 1000)` if `unit == \"s\"` else `round(float(duration))`.\n"
            "   - Deduplicates by `job_id`, keeping ONLY the valid row with the highest integer `attempt`.\n"
            "   - Writes JSON with exact keys:\n"
            "       * `unique_jobs`: int\n"
            "       * `skipped_rows`: int\n"
            "       * `sla_breaches`: sorted list of deduplicated `job_id`s with `duration_ms > max_duration_ms`\n"
            "       * `by_pipeline`: sorted map of `pipeline` -> `{\"jobs\": int, \"passed\": int, \"total_duration_ms\": int, \"max_duration_ms\": int}` (where `passed` counts `status == \"ok\"`).\n"
            f"3. Run `python {script_name}.py` via `bash` to generate `{report_name}`."
        )
        verify_script = f'''import json, subprocess, sys, tempfile
from pathlib import Path

assert Path("{script_name}.py").is_file(), "Missing {script_name}.py"
assert Path("{report_name}").is_file(), "Missing {report_name}"

got = json.loads(Path("{report_name}").read_text(encoding="utf-8"))
expected = {expected!r}
assert got == expected, f"Workspace summary mismatch:\\ngot={{got}}\\nexp={{expected}}"

with tempfile.TemporaryDirectory() as td:
    idir = Path(td) / "tel"
    idir.mkdir()
    (idir / "part_a.csv").write_text({h_csv_a!r}, encoding="utf-8")
    (idir / "part_b.csv").write_text({h_csv_b!r}, encoding="utf-8")
    (idir / "sla.json").write_text({h_sla_json!r}, encoding="utf-8")
    out_p = Path(td) / "out.json"
    cp = subprocess.run(
        [sys.executable, "{script_name}.py", "--input-dir", str(idir), "--out", str(out_p)],
        capture_output=True, text=True,
    )
    assert cp.returncode == 0, f"Script failed on hidden telemetry: {{cp.stderr}}"
    got_h = json.loads(out_p.read_text(encoding="utf-8"))
    assert got_h == {h_expected!r}, f"Hidden telemetry mismatch: {{got_h}}"
print("PASS")
'''
        tasks.append(
            _make_terminal_task(
                task_id=tid,
                split=split,
                archetype="log_pipeline",
                repo=repo,
                scenario_key=scenario_key,
                title=f"Build CSV telemetry rollup {script_name}.py and generate {report_name}",
                prompt=prompt,
                workspace_files={
                    "telemetry/part_a.csv": csv_a,
                    "telemetry/part_b.csv": csv_b,
                    "telemetry/sla.json": sla_json,
                },
                verify_script=verify_script,
                gold_files={f"{script_name}.py": gold_script},
                gold_cmds=[f"python {script_name}.py"],
                metadata={"variant": "csv_metrics_pipeline", "script_name": script_name},
            )
        )
    return tasks


# ===========================================================================
# Archetype E: Broken Config, Packaging, Makefile & Build Pipeline Repair
# ===========================================================================
_BUILD_PKG_TRAIN: list[tuple[str, str, str, str, int]] = [
    # (slug, pkg, cli_cmd, default_prefix, base_num)
    ("pkg_alder", "alderpkg", "alder-cli", "ALD", 10),
    ("pkg_birch", "birchpkg", "birch-cli", "BRC", 12),
    ("pkg_cedar", "cedarpkg", "cedar-cli", "CDR", 14),
    ("pkg_elm", "elmpkg", "elm-cli", "ELM", 16),
    ("pkg_firs", "firspkg", "firs-cli", "FIR", 18),
    ("pkg_hazel", "hazelpkg", "hazel-cli", "HZL", 20),
    ("pkg_larch", "larchpkg", "larch-cli", "LRC", 22),
    ("pkg_maple", "maplepkg", "maple-cli", "MPL", 24),
    ("pkg_olive", "olivepkg", "olive-cli", "OLV", 26),
    ("pkg_pine", "pinepkg", "pine-cli", "PIN", 28),
    ("pkg_rowan", "rowanpkg", "rowan-cli", "RWN", 30),
    ("pkg_spruce", "sprucepkg", "spruce-cli", "SPR", 32),
    ("pkg_teak", "teakpkg", "teak-cli", "TEK", 34),
    ("pkg_walnut", "walnutpkg", "walnut-cli", "WLN", 36),
    ("pkg_willow", "willowpkg", "willow-cli", "WLW", 38),
]

_BUILD_PKG_TEST: list[tuple[str, str, str, str, int]] = [
    ("pkg_sequoia", "sequoiapkg", "sequoia-cli", "SEQ", 44),
    ("pkg_cypress", "cypresspkg", "cypress-cli", "CYP", 48),
]

_BUILD_CFG_TRAIN: list[tuple[str, str, str, int, int]] = [
    # (slug, pkg, env_prefix, base_port, override_port)
    ("cfg_atlas", "atlasconf", "ATLAS", 8000, 8100),
    ("cfg_boreal", "borealconf", "BOREAL", 8010, 8110),
    ("cfg_corona", "coronaconf", "CORONA", 8020, 8120),
    ("cfg_draco", "dracoconf", "DRACO", 8030, 8130),
    ("cfg_eos", "eosconf", "EOS", 8040, 8140),
    ("cfg_fornax", "fornaxconf", "FORNAX", 8050, 8150),
    ("cfg_gemini", "geminiconf", "GEMINI", 8060, 8160),
    ("cfg_helios", "heliosconf", "HELIOS", 8070, 8170),
    ("cfg_indus", "indusconf", "INDUS", 8080, 8180),
    ("cfg_juno", "junoconf", "JUNO", 8090, 8190),
    ("cfg_kepler", "keplerconf", "KEPLER", 8200, 8300),
    ("cfg_lyra", "lyraconf", "LYRA", 8210, 8310),
    ("cfg_mira", "miraconf", "MIRA", 8220, 8320),
    ("cfg_nova", "novaconf", "NOVA", 8230, 8330),
    ("cfg_orion", "orionconf", "ORION", 8240, 8340),
]

_BUILD_CFG_TEST: list[tuple[str, str, str, int, int]] = [
    ("cfg_polaris", "polarisconf", "POLARIS", 8410, 8510),
    ("cfg_rigel", "rigelconf", "RIGEL", 8420, 8520),
]


def _generate_config_build_repair_tasks(split: str) -> list[dict[str, Any]]:
    pkg_specs = _BUILD_PKG_TRAIN if split == "train" else _BUILD_PKG_TEST
    cfg_specs = _BUILD_CFG_TRAIN if split == "train" else _BUILD_CFG_TEST
    tasks: list[dict[str, Any]] = []

    for idx, (slug, pkg, cli_cmd, prefix, base_num) in enumerate(pkg_specs):
        tid = f"pi_term_bld_pkg_{split}_{idx:02d}_{slug}"
        repo = f"pi_term/config_build_repair/{slug}"
        scenario_key = f"config_build_repair::pkg_import_makefile::{slug}"

        buggy_pyproject = f'''[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "{pkg}"
version = "0.2.0"
requires-python = ">=3.10"

[project.scripts]
{cli_cmd} = "{pkg}.app:start"

[tool.setuptools.packages.find]
where = ["lib"]
'''
        gold_pyproject = f'''[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "{pkg}"
version = "0.2.0"
requires-python = ">=3.10"

[project.scripts]
{cli_cmd} = "{pkg}.cli:main"

[tool.setuptools.packages.find]
where = ["src"]
'''
        # Notice 4 spaces instead of TAB in `test:` recipe AND wrong PYTHONPATH=lib
        buggy_makefile = (
            ".PHONY: test smoke\n\n"
            "test:\n"
            "    PYTHONPATH=lib pytest -q\n\n"
            "smoke:\n"
            f"\tPYTHONPATH=lib python -m {pkg}.cli demo\n"
        )
        gold_makefile = (
            ".PHONY: test smoke\n\n"
            "test:\n"
            "\tPYTHONPATH=src pytest -q\n\n"
            "smoke:\n"
            f"\tPYTHONPATH=src python -m {pkg}.cli demo\n"
        )
        buggy_models = f'''from dataclasses import dataclass
from .registry import DEFAULT_PREFIX


@dataclass(frozen=True)
class Entry:
    key: str
    value: int

    def code(self) -> str:
        return f"{{DEFAULT_PREFIX}}-{{self.key}}:{{self.value}}"
'''
        gold_models = f'''from dataclasses import dataclass

DEFAULT_PREFIX = "{prefix}"


@dataclass(frozen=True)
class Entry:
    key: str
    value: int

    def code(self) -> str:
        return f"{{DEFAULT_PREFIX}}-{{self.key}}:{{self.value}}"
'''
        buggy_registry = f'''from .models import Entry

DEFAULT_PREFIX = "{prefix}"


class Registry:
    def __init__(self) -> None:
        self._items: dict[str, Entry] = {{}}

    def register(self, key: str, value: int = {base_num}) -> Entry:
        e = Entry(key=key, value=value)
        self._items[key] = e
        return e

    def codes(self) -> list[str]:
        return [self._items[k].code() for k in sorted(self._items)]
'''
        gold_registry = f'''from .models import DEFAULT_PREFIX, Entry


class Registry:
    def __init__(self) -> None:
        self._items: dict[str, Entry] = {{}}

    def register(self, key: str, value: int = {base_num}) -> Entry:
        e = Entry(key=key, value=value)
        self._items[key] = e
        return e

    def codes(self) -> list[str]:
        return [self._items[k].code() for k in sorted(self._items)]
'''
        buggy_cli = f'''import argparse
import json
from registry import Registry


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="{cli_cmd}")
    p.add_argument("keys", nargs="+")
    ns = p.parse_args(argv)
    reg = Registry()
    for i, k in enumerate(ns.keys):
        reg.register(k, {base_num} + i)
    print(json.dumps({{"codes": reg.codes()}}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''
        gold_cli = f'''import argparse
import json
from .registry import Registry


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="{cli_cmd}")
    p.add_argument("keys", nargs="+")
    ns = p.parse_args(argv)
    reg = Registry()
    for i, k in enumerate(ns.keys):
        reg.register(k, {base_num} + i)
    print(json.dumps({{"codes": reg.codes()}}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''
        init_py = "from .models import DEFAULT_PREFIX, Entry\nfrom .registry import Registry\n\n__all__ = ['DEFAULT_PREFIX', 'Entry', 'Registry']\n"
        test_py = f'''import json, subprocess, sys
from {pkg} import DEFAULT_PREFIX, Entry, Registry


def test_registry():
    r = Registry()
    r.register("beta", {base_num} + 1)
    r.register("alpha", {base_num})
    assert DEFAULT_PREFIX == "{prefix}"
    assert r.codes() == ["{prefix}-alpha:{base_num}", "{prefix}-beta:{base_num + 1}"]


def test_cli():
    cp = subprocess.run([sys.executable, "-m", "{pkg}.cli", "one", "two"], capture_output=True, text=True, check=True)
    assert json.loads(cp.stdout) == {{"codes": ["{prefix}-one:{base_num}", "{prefix}-two:{base_num + 1}"]}}
'''
        prompt = (
            f"The `src/`-layout Python package `{pkg}` fails to import, build, and run `make test` / `make smoke`.\n\n"
            "Repair all broken configuration, imports, and Makefile targets:\n"
            f"1. `pyproject.toml`: fix `[project.scripts]` so `{cli_cmd}` points to `\"{pkg}.cli:main\"`, and fix `[tool.setuptools.packages.find]` `where` to `[\"src\"]`.\n"
            f"2. `src/{pkg}/`: break the circular import between `models.py` and `registry.py` (keeping `DEFAULT_PREFIX = \"{prefix}\"`, `Entry`, and `Registry` exported from `{pkg}` and `{pkg}.registry`), and fix the bare import in `src/{pkg}/cli.py` to use a proper package-relative import.\n"
            "3. `Makefile`: fix the recipe tab indentation error and set `PYTHONPATH=src` on `test` and `smoke` targets.\n"
            "4. Verify via `bash` that both `make test` and `make smoke` succeed cleanly."
        )
        verify_script = f'''import json, os, subprocess, sys, tomllib
from pathlib import Path

pp = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
assert pp["project"]["scripts"]["{cli_cmd}"] == "{pkg}.cli:main", pp["project"]["scripts"]
assert pp["tool"]["setuptools"]["packages"]["find"]["where"] == ["src"], pp["tool"]

cp_test = subprocess.run(["make", "test"], capture_output=True, text=True)
assert cp_test.returncode == 0, f"make test failed:\\n{{cp_test.stdout}}\\n{{cp_test.stderr}}"

cp_smoke = subprocess.run(["make", "smoke"], capture_output=True, text=True)
assert cp_smoke.returncode == 0, f"make smoke failed:\\n{{cp_smoke.stdout}}\\n{{cp_smoke.stderr}}"
# Last non-empty line of make smoke is JSON output
lines = [ln.strip() for ln in cp_smoke.stdout.splitlines() if ln.strip() and not ln.startswith("PYTHONPATH=")]
assert json.loads(lines[-1]) == {{"codes": ["{prefix}-demo:{base_num}"]}}, cp_smoke.stdout

sys.path.insert(0, os.path.join(os.getcwd(), "src"))
import {pkg}
from {pkg}.registry import DEFAULT_PREFIX, Registry
assert DEFAULT_PREFIX == "{prefix}"
reg = Registry()
reg.register("k", 99)
assert reg.codes() == ["{prefix}-k:99"]
print("PASS")
'''
        tasks.append(
            _make_terminal_task(
                task_id=tid,
                split=split,
                archetype="config_build_repair",
                repo=repo,
                scenario_key=scenario_key,
                title=f"Repair pyproject.toml, circular imports, and Makefile for {pkg}",
                prompt=prompt,
                workspace_files={
                    "pyproject.toml": buggy_pyproject,
                    "Makefile": buggy_makefile,
                    f"src/{pkg}/__init__.py": init_py,
                    f"src/{pkg}/models.py": buggy_models,
                    f"src/{pkg}/registry.py": buggy_registry,
                    f"src/{pkg}/cli.py": buggy_cli,
                    f"tests/test_{pkg}.py": test_py,
                },
                verify_script=verify_script,
                gold_files={
                    "pyproject.toml": gold_pyproject,
                    "Makefile": gold_makefile,
                    f"src/{pkg}/models.py": gold_models,
                    f"src/{pkg}/registry.py": gold_registry,
                    f"src/{pkg}/cli.py": gold_cli,
                },
                metadata={"variant": "pkg_import_makefile", "pkg": pkg},
            )
        )

    for idx, (slug, pkg, env_prefix, base_port, ov_port) in enumerate(cfg_specs):
        tid = f"pi_term_bld_cfg_{split}_{idx:02d}_{slug}"
        repo = f"pi_term/config_build_repair/{slug}"
        scenario_key = f"config_build_repair::config_precedence::{slug}"

        buggy_ini = f'''[servce]
host = 127.0.0.1
port = {base_port}
workers = 2
debug = true
'''
        gold_ini = f'''[service]
host = 127.0.0.1
port = {base_port}
workers = 2
debug = true
'''
        buggy_override = f'''{{
  "host": "0.0.0.0",
  "port": "{ov_port}",
  "workers": 4,
  "debug": "false",
}}
'''
        gold_override = json.dumps(
            {"host": "0.0.0.0", "port": ov_port, "workers": 4, "debug": False},
            indent=2,
        ) + "\n"

        buggy_makefile = (
            ".PHONY: validate test\n\n"
            "validate:\n"
            f"\tpython -m {pkg}.check\n\n"
            "test:\n"
            "\tpytest -q\n"
        )
        gold_makefile = (
            ".PHONY: validate test\n\n"
            "validate:\n"
            f"\tpython -m {pkg}.settings\n\n"
            "test:\n"
            "\tpytest -q\n"
        )
        buggy_settings = f'''import configparser
import json
import os
from pathlib import Path


def load_settings(base_path: str = "config/base.ini", override_path: str = "config/override.json") -> dict:
    # Bug 1: reversed precedence (base overwrites override) and ignores {env_prefix}_* env vars!
    override = json.loads(Path(override_path).read_text(encoding="utf-8"))
    cp = configparser.ConfigParser()
    cp.read(base_path, encoding="utf-8")
    sec = cp["service"]
    cfg = dict(override)
    cfg.update({{
        "host": sec["host"],
        "port": int(sec["port"]),
        "workers": int(sec["workers"]),
        "debug": sec["debug"].lower() == "true",
    }})
    return cfg


if __name__ == "__main__":
    print(json.dumps(load_settings(), sort_keys=True))
'''
        gold_settings = f'''import configparser
import json
import os
from pathlib import Path


def _parse_bool(val: object) -> bool:
    if isinstance(val, bool):
        return val
    s = str(val).strip().lower()
    if s in ("1", "true", "yes", "on"):
        return True
    if s in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"Invalid boolean value: {{val!r}}")


def load_settings(base_path: str = "config/base.ini", override_path: str = "config/override.json") -> dict:
    cp = configparser.ConfigParser()
    cp.read(base_path, encoding="utf-8")
    if "service" not in cp:
        raise ValueError("Missing [service] section in base.ini")
    sec = cp["service"]
    cfg: dict = {{
        "host": sec["host"].strip(),
        "port": int(sec["port"]),
        "workers": int(sec["workers"]),
        "debug": _parse_bool(sec["debug"]),
    }}

    override = json.loads(Path(override_path).read_text(encoding="utf-8"))
    if "host" in override:
        cfg["host"] = str(override["host"])
    if "port" in override:
        cfg["port"] = int(override["port"])
    if "workers" in override:
        cfg["workers"] = int(override["workers"])
    if "debug" in override:
        cfg["debug"] = _parse_bool(override["debug"])

    if "{env_prefix}_HOST" in os.environ:
        cfg["host"] = os.environ["{env_prefix}_HOST"]
    if "{env_prefix}_PORT" in os.environ:
        cfg["port"] = int(os.environ["{env_prefix}_PORT"])
    if "{env_prefix}_WORKERS" in os.environ:
        cfg["workers"] = int(os.environ["{env_prefix}_WORKERS"])
    if "{env_prefix}_DEBUG" in os.environ:
        cfg["debug"] = _parse_bool(os.environ["{env_prefix}_DEBUG"])
    return cfg


if __name__ == "__main__":
    print(json.dumps(load_settings(), sort_keys=True))
'''
        test_py = f'''from {pkg}.settings import load_settings


def test_precedence(monkeypatch):
    monkeypatch.delenv("{env_prefix}_HOST", raising=False)
    monkeypatch.delenv("{env_prefix}_PORT", raising=False)
    monkeypatch.delenv("{env_prefix}_WORKERS", raising=False)
    monkeypatch.delenv("{env_prefix}_DEBUG", raising=False)
    cfg = load_settings()
    assert cfg == {{"host": "0.0.0.0", "port": {ov_port}, "workers": 4, "debug": False}}

    monkeypatch.setenv("{env_prefix}_PORT", "{ov_port + 55}")
    monkeypatch.setenv("{env_prefix}_DEBUG", "true")
    cfg2 = load_settings()
    assert cfg2["port"] == {ov_port + 55}
    assert cfg2["debug"] is True
'''
        prompt = (
            f"Repair the broken multi-layer config loader and Makefile in `{pkg}`.\n\n"
            "Problems to fix:\n"
            "1. `config/base.ini`: fix the misspelled section header so it is `[service]`.\n"
            f"2. `config/override.json`: fix invalid JSON syntax (trailing comma) and store proper JSON types (`\"port\": {ov_port}` as integer, `\"debug\": false` as boolean).\n"
            f"3. `{pkg}/settings.py`: enforce strict precedence `environment ({env_prefix}_HOST, {env_prefix}_PORT, {env_prefix}_WORKERS, {env_prefix}_DEBUG) > config/override.json > config/base.ini`, converting `port`/`workers` to `int` and `debug` to `bool` (accepting `true`/`false`/`1`/`0`).\n"
            f"4. `Makefile`: fix `validate` target so it executes `python -m {pkg}.settings`.\n"
            "5. Verify both `make validate` and `make test` pass."
        )
        verify_script = f'''import configparser, json, os, subprocess, sys
from pathlib import Path

ov = json.loads(Path("config/override.json").read_text(encoding="utf-8"))
assert type(ov["port"]) is int and ov["port"] == {ov_port}, ov
assert type(ov["debug"]) is bool and ov["debug"] is False, ov

cp_ini = configparser.ConfigParser()
cp_ini.read("config/base.ini", encoding="utf-8")
assert "service" in cp_ini, cp_ini.sections()

cp_val = subprocess.run(["make", "validate"], capture_output=True, text=True)
assert cp_val.returncode == 0, f"make validate failed:\\n{{cp_val.stdout}}\\n{{cp_val.stderr}}"
lines = [ln.strip() for ln in cp_val.stdout.splitlines() if ln.strip() and not ln.startswith("python ")]
assert json.loads(lines[-1]) == {{"debug": False, "host": "0.0.0.0", "port": {ov_port}, "workers": 4}}, cp_val.stdout

cp_test = subprocess.run(["make", "test"], capture_output=True, text=True)
assert cp_test.returncode == 0, f"make test failed:\\n{{cp_test.stdout}}\\n{{cp_test.stderr}}"

# Verify env override precedence via clean subprocess
env = dict(os.environ)
env["{env_prefix}_HOST"] = "10.9.8.7"
env["{env_prefix}_PORT"] = "{ov_port + 77}"
env["{env_prefix}_WORKERS"] = "9"
env["{env_prefix}_DEBUG"] = "1"
cp_env = subprocess.run([sys.executable, "-m", "{pkg}.settings"], capture_output=True, text=True, env=env, check=True)
assert json.loads(cp_env.stdout) == {{"debug": True, "host": "10.9.8.7", "port": {ov_port + 77}, "workers": 9}}
print("PASS")
'''
        tasks.append(
            _make_terminal_task(
                task_id=tid,
                split=split,
                archetype="config_build_repair",
                repo=repo,
                scenario_key=scenario_key,
                title=f"Repair INI/JSON configs, env precedence, and Makefile for {pkg}",
                prompt=prompt,
                workspace_files={
                    "config/base.ini": buggy_ini,
                    "config/override.json": buggy_override,
                    "Makefile": buggy_makefile,
                    f"{pkg}/__init__.py": "from .settings import load_settings\n",
                    f"{pkg}/settings.py": buggy_settings,
                    "tests/test_settings.py": test_py,
                },
                verify_script=verify_script,
                gold_files={
                    "config/base.ini": gold_ini,
                    "config/override.json": gold_override,
                    "Makefile": gold_makefile,
                    f"{pkg}/settings.py": gold_settings,
                },
                metadata={"variant": "config_precedence_repair", "pkg": pkg},
            )
        )
    return tasks


# ===========================================================================
# Archetype F: Targeted Bugfix + Regression Test Writing
#   Train: 6 families x 5 variants = 30 tasks
#   Test:  2 completely held-out families x 2 variants = 4 tasks
# ===========================================================================
def _ast_test_check_snippet(test_file: str, orig_test_names: list[str], min_new: int = 2) -> str:
    return f'''
import ast as _ast
_tree = _ast.parse(Path({test_file!r}).read_text(encoding="utf-8"))
_fn_names = [n.name for n in _ast.walk(_tree) if isinstance(n, _ast.FunctionDef) and n.name.startswith("test_")]
for _orig in {orig_test_names!r}:
    assert _orig in _fn_names, f"Original test {{_orig}} was removed from {test_file}!"
_new_tests = [n for n in _fn_names if n not in {orig_test_names!r}]
assert len(_new_tests) >= {min_new}, f"Expected at least {min_new} new regression test functions in {test_file}, found {{_new_tests}}"
'''


def _gen_ttl_cache_tasks() -> list[dict[str, Any]]:
    variants = [
        ("ttl_cache_a", "cachebox_a", 3, 10.0),
        ("ttl_cache_b", "cachebox_b", 4, 15.0),
        ("ttl_cache_c", "cachebox_c", 2, 5.0),
        ("ttl_cache_d", "cachebox_d", 5, 20.0),
        ("ttl_cache_e", "cachebox_e", 3, 12.0),
    ]
    out: list[dict[str, Any]] = []
    for i, (slug, pkg, cap, ttl) in enumerate(variants):
        buggy = f'''from collections import OrderedDict


class TTLCache:
    """LRU cache with per-entry TTL expiration."""

    def __init__(self, capacity: int = {cap}, default_ttl: float = {ttl}) -> None:
        self.capacity = capacity
        self.default_ttl = default_ttl
        self._store: OrderedDict[str, tuple[object, float]] = OrderedDict()

    def set(self, key: str, value: object, now: float, ttl: float | None = None) -> None:
        exp = now + (self.default_ttl if ttl is None else ttl)
        # Bug 1: does not purge expired entries before checking capacity, so live keys get evicted!
        # Bug 2: updating existing key fails to move it to most-recently-used position
        if key not in self._store and len(self._store) >= self.capacity:
            self._store.popitem(last=False)
        self._store[key] = (value, exp)

    def get(self, key: str, now: float, default: object = None) -> object:
        item = self._store.get(key)
        if item is None:
            return default
        val, exp = item
        # Bug 3: uses `>` instead of `>=` (item at exact expiry timestamp is still returned)
        # Bug 4: fails to mark accessed key as most-recently-used!
        if now > exp:
            del self._store[key]
            return default
        return val

    def purge_expired(self, now: float) -> int:
        dead = [k for k, (_, exp) in self._store.items() if now > exp]
        for k in dead:
            del self._store[k]
        return len(dead)

    def active_keys(self, now: float) -> list[str]:
        self.purge_expired(now)
        return list(self._store.keys())
'''
        gold = f'''from collections import OrderedDict


class TTLCache:
    """LRU cache with per-entry TTL expiration."""

    def __init__(self, capacity: int = {cap}, default_ttl: float = {ttl}) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self.default_ttl = default_ttl
        self._store: OrderedDict[str, tuple[object, float]] = OrderedDict()

    def purge_expired(self, now: float) -> int:
        dead = [k for k, (_, exp) in self._store.items() if now >= exp]
        for k in dead:
            del self._store[k]
        return len(dead)

    def set(self, key: str, value: object, now: float, ttl: float | None = None) -> None:
        self.purge_expired(now)
        eff_ttl = self.default_ttl if ttl is None else ttl
        if eff_ttl <= 0:
            self._store.pop(key, None)
            return
        exp = now + eff_ttl
        if key in self._store:
            self._store[key] = (value, exp)
            self._store.move_to_end(key)
            return
        while len(self._store) >= self.capacity:
            self._store.popitem(last=False)
        self._store[key] = (value, exp)

    def get(self, key: str, now: float, default: object = None) -> object:
        item = self._store.get(key)
        if item is None:
            return default
        val, exp = item
        if now >= exp:
            del self._store[key]
            return default
        self._store.move_to_end(key)
        return val

    def active_keys(self, now: float) -> list[str]:
        self.purge_expired(now)
        return list(self._store.keys())
'''
        init_test = f'''from {pkg}.cache import TTLCache


def test_basic_set_get():
    c = TTLCache(capacity={cap}, default_ttl={ttl})
    c.set("a", 1, now=0.0)
    assert c.get("a", now=1.0) == 1
'''
        gold_test = init_test + f'''

def test_expiry_boundary_and_purge_before_eviction():
    c = TTLCache(capacity=2, default_ttl=5.0)
    c.set("short", 1, now=0.0, ttl=2.0)
    c.set("long", 2, now=0.0, ttl=10.0)
    assert c.get("short", now=2.0) is None
    c.set("fresh", 3, now=2.0, ttl=10.0)
    assert c.get("long", now=3.0) == 2
    assert c.get("fresh", now=3.0) == 3


def test_lru_refresh_on_get_and_update():
    c = TTLCache(capacity=2, default_ttl=50.0)
    c.set("a", 1, now=0.0)
    c.set("b", 2, now=1.0)
    assert c.get("a", now=2.0) == 1
    c.set("c", 3, now=3.0)
    assert c.get("b", now=4.0) is None
    assert c.get("a", now=4.0) == 1
'''
        prompt = (
            f"Fix the edge-case bugs in `{pkg}/cache.py` (`TTLCache`) and add at least 2 regression tests to `tests/test_{pkg}.py`.\n\n"
            "Specification:\n"
            "1. Expiration boundary is inclusive: an entry with `expires_at = set_time + ttl` is expired whenever `now >= expires_at` (in `get`, `purge_expired`, and `active_keys`).\n"
            "2. `set(...)` must purge expired entries BEFORE evicting for capacity so live entries are never evicted just because expired entries are lingering. If `ttl <= 0`, do not store the entry (remove any existing key).\n"
            "3. Both `get(...)` (on a cache hit) and `set(...)` (when updating an existing key) must refresh that key to most-recently-used so LRU eviction drops the true least-recently-used key.\n"
            f"4. Keep `test_basic_set_get` in `tests/test_{pkg}.py`, add at least 2 new `def test_*` regression tests covering these bugs, and verify `pytest -q` passes."
        )
        verify = f'''import os, subprocess, sys
from pathlib import Path
sys.path.insert(0, os.getcwd())
from {pkg}.cache import TTLCache

c = TTLCache(capacity=2, default_ttl=10.0)
c.set("k1", "v1", now=0.0, ttl=3.0)
c.set("k2", "v2", now=0.0, ttl=20.0)
assert c.get("k1", now=3.0) is None, "Exact boundary now == exp must expire"
c.set("k1", "v1_short", now=0.0, ttl=2.0)
c.set("k2", "v2_live", now=0.0, ttl=20.0)
# At t=2.0 k1 is expired, so inserting k3 must NOT evict k2!
c.set("k3", "v3", now=2.0, ttl=20.0)
assert c.get("k2", now=2.5) == "v2_live", "Expired entry caused live entry eviction!"
assert c.get("k3", now=2.5) == "v3"

# LRU promotion on get & set update
c2 = TTLCache(capacity=2, default_ttl=100.0)
c2.set("a", 1, now=0.0)
c2.set("b", 2, now=1.0)
assert c2.get("a", now=2.0) == 1
c2.set("c", 3, now=3.0)
assert c2.get("b", now=4.0) is None and c2.get("a", now=4.0) == 1
c2.set("a", 10, now=5.0)
c2.set("d", 4, now=6.0)
assert c2.get("c", now=7.0) is None and c2.get("a", now=7.0) == 10
c2.set("a", 99, now=8.0, ttl=0.0)
assert c2.get("a", now=8.0) is None
''' + _ast_test_check_snippet(f"tests/test_{pkg}.py", ["test_basic_set_get"]) + '''
r = subprocess.run(["pytest", "-q"], capture_output=True, text=True)
assert r.returncode == 0, f"pytest failed:\\n{r.stdout}\\n{r.stderr}"
print("PASS")
'''
        out.append(
            _make_terminal_task(
                task_id=f"pi_term_bug_train_{i:02d}_{slug}",
                split="train",
                archetype="bugfix_and_tests",
                repo=f"pi_term/bugfix_and_tests/{slug}",
                scenario_key=f"bugfix_and_tests::ttl_cache::{slug}",
                title=f"Fix TTL boundary and LRU eviction bugs in {pkg}",
                prompt=prompt,
                workspace_files={
                    f"{pkg}/__init__.py": "from .cache import TTLCache\n",
                    f"{pkg}/cache.py": buggy,
                    f"tests/test_{pkg}.py": init_test,
                },
                verify_script=verify,
                gold_files={f"{pkg}/cache.py": gold, f"tests/test_{pkg}.py": gold_test},
                metadata={"family": "ttl_cache", "pkg": pkg},
            )
        )
    return out


def _gen_rate_limiter_tasks() -> list[dict[str, Any]]:
    variants = [
        ("limiter_a", "limkit_a", 5.0, 2.0),
        ("limiter_b", "limkit_b", 10.0, 4.0),
        ("limiter_c", "limkit_c", 6.0, 1.5),
        ("limiter_d", "limkit_d", 8.0, 2.5),
        ("limiter_e", "limkit_e", 12.0, 3.0),
    ]
    out: list[dict[str, Any]] = []
    for i, (slug, pkg, burst, rate) in enumerate(variants):
        buggy = f'''class TokenBucketLimiter:
    def __init__(self, burst: float = {burst}, refill_per_sec: float = {rate}) -> None:
        self.burst = float(burst)
        self.refill_per_sec = float(refill_per_sec)
        self._buckets: dict[str, tuple[float, float]] = {{}}

    def allow(self, client_id: str, now: float, cost: float = 1.0) -> bool:
        tokens, last_ts = self._buckets.get(client_id, (self.burst, now))
        elapsed = now - last_ts
        # Bug 1: fails to clamp negative elapsed time and fails to cap tokens at self.burst!
        tokens = tokens + elapsed * self.refill_per_sec
        if tokens >= cost:
            self._buckets[client_id] = (tokens - cost, now)
            return True
        # Bug 2: does not update bucket timestamp/tokens on rejected request (or handles invalid cost wrong)
        return False

    def remaining(self, client_id: str, now: float) -> float:
        tokens, last_ts = self._buckets.get(client_id, (self.burst, now))
        return tokens + (now - last_ts) * self.refill_per_sec
'''
        gold = f'''class TokenBucketLimiter:
    def __init__(self, burst: float = {burst}, refill_per_sec: float = {rate}) -> None:
        if burst <= 0 or refill_per_sec < 0:
            raise ValueError("Invalid burst or refill rate")
        self.burst = float(burst)
        self.refill_per_sec = float(refill_per_sec)
        self._buckets: dict[str, tuple[float, float]] = {{}}

    def _refill(self, client_id: str, now: float) -> tuple[float, float]:
        if client_id not in self._buckets:
            return self.burst, float(now)
        tokens, last_ts = self._buckets[client_id]
        elapsed = max(0.0, float(now) - last_ts)
        updated = min(self.burst, tokens + elapsed * self.refill_per_sec)
        return updated, max(last_ts, float(now))

    def allow(self, client_id: str, now: float, cost: float = 1.0) -> bool:
        if cost <= 0:
            raise ValueError("cost must be positive")
        tokens, ts = self._refill(client_id, now)
        if cost > self.burst or tokens + 1e-12 < cost:
            self._buckets[client_id] = (tokens, ts)
            return False
        self._buckets[client_id] = (max(0.0, tokens - cost), ts)
        return True

    def remaining(self, client_id: str, now: float) -> float:
        tokens, _ = self._refill(client_id, now)
        return round(tokens, 6)
'''
        init_test = f'''from {pkg}.limiter import TokenBucketLimiter


def test_initial_allow():
    lim = TokenBucketLimiter(burst={burst}, refill_per_sec={rate})
    assert lim.allow("u1", now=0.0, cost=1.0) is True
'''
        gold_test = init_test + f'''

def test_burst_cap_and_clock_skew():
    lim = TokenBucketLimiter(burst=4.0, refill_per_sec=2.0)
    assert lim.allow("u1", now=0.0, cost=2.0) is True
    assert lim.remaining("u1", now=100.0) == 4.0
    assert lim.allow("u1", now=100.0, cost=4.0) is True
    assert lim.allow("u1", now=95.0, cost=0.5) is False


def test_invalid_cost_and_isolation():
    import pytest
    lim = TokenBucketLimiter(burst=3.0, refill_per_sec=1.0)
    with pytest.raises(ValueError):
        lim.allow("u1", now=0.0, cost=0.0)
    assert lim.allow("u1", now=0.0, cost=3.0) is True
    assert lim.allow("u1", now=0.0, cost=1.0) is False
    assert lim.allow("u2", now=0.0, cost=3.0) is True
'''
        prompt = (
            f"Fix the bugs in `{pkg}/limiter.py` (`TokenBucketLimiter`) and add at least 2 regression tests in `tests/test_{pkg}.py`.\n\n"
            "Requirements:\n"
            "1. Refilled tokens must NEVER exceed `self.burst` in both `allow()` and `remaining()`.\n"
            "2. Non-monotonic clock readings (`now < last_ts`) must NOT subtract tokens (`elapsed = max(0.0, now - last_ts)` and do not move `last_ts` backward).\n"
            "3. `allow(..., cost=...)` must raise `ValueError` if `cost <= 0`, and return `False` without deducting tokens when `cost > tokens` (or `cost > burst`).\n"
            "4. `remaining()` returns refilled tokens clamped to `burst` (rounded to 6 decimals).\n"
            f"5. Preserve `test_initial_allow`, add >= 2 new `def test_*` functions in `tests/test_{pkg}.py`, and verify `pytest -q` passes."
        )
        verify = f'''import os, subprocess, sys
from pathlib import Path
sys.path.insert(0, os.getcwd())
from {pkg}.limiter import TokenBucketLimiter

lim = TokenBucketLimiter(burst=5.0, refill_per_sec=2.0)
assert lim.allow("a", now=0.0, cost=3.0) is True
assert lim.remaining("a", now=1000.0) == 5.0, "Tokens exceeded burst cap!"
assert lim.allow("a", now=1000.0, cost=5.0) is True
assert lim.allow("a", now=1000.0, cost=0.5) is False
assert lim.remaining("a", now=990.0) == 0.0, "Backward clock caused negative tokens!"
assert lim.allow("a", now=1001.0, cost=2.0) is True
assert lim.allow("b", now=1001.0, cost=5.0) is True
assert lim.allow("b", now=1001.0, cost=6.0) is False
for bad_cost in (0.0, -2.0):
    try:
        lim.allow("a", now=1005.0, cost=bad_cost)
        raise AssertionError("Expected ValueError for non-positive cost")
    except ValueError:
        pass
''' + _ast_test_check_snippet(f"tests/test_{pkg}.py", ["test_initial_allow"]) + '''
r = subprocess.run(["pytest", "-q"], capture_output=True, text=True)
assert r.returncode == 0, f"pytest failed:\\n{r.stdout}\\n{r.stderr}"
print("PASS")
'''
        out.append(
            _make_terminal_task(
                task_id=f"pi_term_bug_train_{5 + i:02d}_{slug}",
                split="train",
                archetype="bugfix_and_tests",
                repo=f"pi_term/bugfix_and_tests/{slug}",
                scenario_key=f"bugfix_and_tests::rate_limiter::{slug}",
                title=f"Fix burst clamping and clock-skew bugs in {pkg}",
                prompt=prompt,
                workspace_files={
                    f"{pkg}/__init__.py": "from .limiter import TokenBucketLimiter\n",
                    f"{pkg}/limiter.py": buggy,
                    f"tests/test_{pkg}.py": init_test,
                },
                verify_script=verify,
                gold_files={f"{pkg}/limiter.py": gold, f"tests/test_{pkg}.py": gold_test},
                metadata={"family": "rate_limiter", "pkg": pkg},
            )
        )
    return out


def _gen_route_matcher_tasks() -> list[dict[str, Any]]:
    variants = [
        ("router_a", "routekit_a", "users"),
        ("router_b", "routekit_b", "orders"),
        ("router_c", "routekit_c", "items"),
        ("router_d", "routekit_d", "projects"),
        ("router_e", "routekit_e", "tickets"),
    ]
    out: list[dict[str, Any]] = []
    for i, (slug, pkg, res) in enumerate(variants):
        buggy = f'''class Router:
    def __init__(self) -> None:
        self._routes: list[tuple[str, str]] = []

    def add(self, pattern: str, handler_name: str) -> None:
        self._routes.append((pattern, handler_name))

    def parse_query(self, raw_query: str) -> dict[str, list[str]]:
        # Bug 1: does not percent-decode keys/values and overwrites duplicate keys!
        result: dict[str, list[str]] = {{}}
        if not raw_query:
            return result
        for pair in raw_query.split("&"):
            if "=" in pair:
                k, v = pair.split("=", 1)
                result[k] = [v]
        return result

    def match(self, raw_url: str) -> dict | None:
        path, _, query = raw_url.partition("?")
        # Bug 2: does not normalize trailing slashes; Bug 3: returns first match instead of preferring static over :param
        segs = [s for s in path.split("/") if s]
        for pattern, handler in self._routes:
            p_segs = [s for s in pattern.split("/") if s]
            if len(p_segs) != len(segs):
                continue
            params = {{}}
            ok = True
            for ps, vs in zip(p_segs, segs):
                if ps.startswith(":"):
                    params[ps[1:]] = vs
                elif ps != vs:
                    ok = False
                    break
            if ok:
                return {{"handler": handler, "params": params, "query": self.parse_query(query)}}
        return None
'''
        gold = f'''from urllib.parse import unquote, unquote_plus


class Router:
    def __init__(self) -> None:
        self._routes: list[tuple[str, str]] = []

    def add(self, pattern: str, handler_name: str) -> None:
        self._routes.append((pattern, handler_name))

    def parse_query(self, raw_query: str) -> dict[str, list[str]]:
        result: dict[str, list[str]] = {{}}
        if not raw_query:
            return result
        for pair in raw_query.split("&"):
            if not pair:
                continue
            if "=" in pair:
                k_raw, v_raw = pair.split("=", 1)
            else:
                k_raw, v_raw = pair, ""
            k = unquote_plus(k_raw)
            v = unquote_plus(v_raw)
            result.setdefault(k, []).append(v)
        return result

    def match(self, raw_url: str) -> dict | None:
        path, _, query = raw_url.partition("?")
        segs = [unquote(s) for s in path.strip("/").split("/") if s]
        best: tuple[int, int, dict] | None = None
        for idx, (pattern, handler) in enumerate(self._routes):
            p_segs = [s for s in pattern.strip("/").split("/") if s]
            if len(p_segs) != len(segs):
                continue
            params: dict[str, str] = {{}}
            static_score = 0
            ok = True
            for ps, vs in zip(p_segs, segs):
                if ps.startswith(":"):
                    params[ps[1:]] = vs
                elif ps == vs:
                    static_score += 1
                else:
                    ok = False
                    break
            if ok:
                cand = (static_score, -idx, {{"handler": handler, "params": params, "query": self.parse_query(query)}})
                if best is None or (cand[0], cand[1]) > (best[0], best[1]):
                    best = cand
        return best[2] if best is not None else None
'''
        init_test = f'''from {pkg}.router import Router


def test_basic_match():
    r = Router()
    r.add("/{res}/:id", "get_{res}")
    m = r.match("/{res}/42")
    assert m["handler"] == "get_{res}"
    assert m["params"] == {{"id": "42"}}
'''
        gold_test = init_test + f'''

def test_static_priority_and_trailing_slash():
    r = Router()
    r.add("/{res}/:id", "by_id")
    r.add("/{res}/new", "create_form")
    m = r.match("/{res}/new/")
    assert m["handler"] == "create_form"
    assert m["params"] == {{}}


def test_multi_value_and_decoded_query():
    r = Router()
    r.add("/{res}/:id", "by_id")
    m = r.match("/{res}/alice%20smith/?tag=a&tag=b+c&flag")
    assert m["params"] == {{"id": "alice smith"}}
    assert m["query"] == {{"tag": ["a", "b c"], "flag": [""]}}
'''
        prompt = (
            f"Fix the URL routing and query parsing bugs in `{pkg}/router.py` (`Router`) and add at least 2 regression tests in `tests/test_{pkg}.py`.\n\n"
            "Requirements:\n"
            "1. Static path segments must have higher priority than `:param` segments regardless of registration order (break ties by earliest registered route).\n"
            "2. Normalize trailing/leading slashes (so `/a/b/` matches `/a/b`) and percent-decode path segments with `urllib.parse.unquote`.\n"
            "3. `parse_query` must percent-decode keys and values via `unquote_plus`, preserve repeated keys as lists in order (`tag=a&tag=b` -> `{\"tag\": [\"a\", \"b\"]}`), and handle valueless flags (`flag` -> `{\"flag\": [\"\"]}`).\n"
            f"4. Keep `test_basic_match`, add >= 2 new `def test_*` functions in `tests/test_{pkg}.py`, and verify `pytest -q` passes."
        )
        verify = f'''import os, subprocess, sys
from pathlib import Path
sys.path.insert(0, os.getcwd())
from {pkg}.router import Router

r = Router()
r.add("/{res}/:id", "by_id")
r.add("/{res}/stats", "stats_page")
r.add("/{res}/:id/edit", "edit_page")
m1 = r.match("/{res}/stats/")
assert m1 is not None and m1["handler"] == "stats_page" and m1["params"] == {{}}, m1
m2 = r.match("/{res}/foo%20bar/edit?k=1&k=2+3&empty")
assert m2 == {{"handler": "edit_page", "params": {{"id": "foo bar"}}, "query": {{"k": ["1", "2 3"], "empty": [""]}}}}, m2
assert r.match("/unknown/path") is None
''' + _ast_test_check_snippet(f"tests/test_{pkg}.py", ["test_basic_match"]) + '''
res = subprocess.run(["pytest", "-q"], capture_output=True, text=True)
assert res.returncode == 0, f"pytest failed:\\n{res.stdout}\\n{res.stderr}"
print("PASS")
'''
        out.append(
            _make_terminal_task(
                task_id=f"pi_term_bug_train_{10 + i:02d}_{slug}",
                split="train",
                archetype="bugfix_and_tests",
                repo=f"pi_term/bugfix_and_tests/{slug}",
                scenario_key=f"bugfix_and_tests::route_matcher::{slug}",
                title=f"Fix route priority and query decoding bugs in {pkg}",
                prompt=prompt,
                workspace_files={
                    f"{pkg}/__init__.py": "from .router import Router\n",
                    f"{pkg}/router.py": buggy,
                    f"tests/test_{pkg}.py": init_test,
                },
                verify_script=verify,
                gold_files={f"{pkg}/router.py": gold, f"tests/test_{pkg}.py": gold_test},
                metadata={"family": "route_matcher", "pkg": pkg},
            )
        )
    return out


def _gen_interval_sched_tasks() -> list[dict[str, Any]]:
    variants = [
        ("sched_a", "schedkit_a", 10),
        ("sched_b", "schedkit_b", 20),
        ("sched_c", "schedkit_c", 30),
        ("sched_d", "schedkit_d", 15),
        ("sched_e", "schedkit_e", 25),
    ]
    out: list[dict[str, Any]] = []
    for i, (slug, pkg, base) in enumerate(variants):
        buggy = '''def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    # Bug 1: assumes input is already sorted and uses strict < so touching intervals [1,5] & [5,8] don't merge!
    if not intervals:
        return []
    merged = [intervals[0]]
    for s, e in intervals[1:]:
        ps, pe = merged[-1]
        if s < pe:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return merged


def subtract_blackouts(
    windows: list[tuple[int, int]],
    blackouts: list[tuple[int, int]],
) -> list[tuple[int, int]]:
    # Bug 2: fails when a blackout splits a window into TWO pieces or completely covers it
    result = merge_intervals(windows)
    for bs, be in merge_intervals(blackouts):
        nxt = []
        for ws, we in result:
            if be <= ws or bs >= we:
                nxt.append((ws, we))
            elif bs <= ws and be < we:
                nxt.append((be, we))
            elif ws < bs and we <= be:
                nxt.append((ws, bs))
            # Bug: drops both sides or fails on middle split (ws < bs and be < we)!
        result = nxt
    return result
'''
        gold = '''def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    valid = [(int(s), int(e)) for s, e in intervals if int(s) < int(e)]
    if not valid:
        return []
    valid.sort(key=lambda x: (x[0], x[1]))
    merged = [valid[0]]
    for s, e in valid[1:]:
        ps, pe = merged[-1]
        if s <= pe:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return merged


def subtract_blackouts(
    windows: list[tuple[int, int]],
    blackouts: list[tuple[int, int]],
) -> list[tuple[int, int]]:
    result = merge_intervals(windows)
    for bs, be in merge_intervals(blackouts):
        nxt: list[tuple[int, int]] = []
        for ws, we in result:
            if be <= ws or bs >= we:
                nxt.append((ws, we))
                continue
            if ws < bs:
                nxt.append((ws, bs))
            if be < we:
                nxt.append((be, we))
        result = nxt
    return result
'''
        init_test = f'''from {pkg}.intervals import merge_intervals, subtract_blackouts


def test_disjoint_merge():
    assert merge_intervals([({base}, {base + 5}), ({base + 10}, {base + 15})]) == [({base}, {base + 5}), ({base + 10}, {base + 15})]
'''
        gold_test = init_test + f'''

def test_unsorted_and_touching_merge():
    assert merge_intervals([(10, 15), (1, 5), (5, 10), (3, 3)]) == [(1, 15)]


def test_blackout_splits_and_full_cover():
    assert subtract_blackouts([(0, 20)], [(5, 10), (12, 15)]) == [(0, 5), (10, 12), (15, 20)]
    assert subtract_blackouts([(5, 10)], [(0, 20)]) == []
'''
        prompt = (
            f"Fix interval merging and blackout subtraction bugs in `{pkg}/intervals.py` and add at least 2 regression tests in `tests/test_{pkg}.py`.\n\n"
            "Requirements:\n"
            "1. `merge_intervals(intervals)` treats intervals as half-open `[start, end)`, ignores empty/degenerate intervals where `start >= end`, handles unsorted input, and merges both overlapping AND adjacent/touching intervals (`s <= prev_end`).\n"
            "2. `subtract_blackouts(windows, blackouts)` cleanly removes all blackout ranges from merged windows — handling full coverage, partial left/right overlap, AND interior blackouts that split one window into two segments.\n"
            f"3. Preserve `test_disjoint_merge`, add >= 2 new `def test_*` functions in `tests/test_{pkg}.py`, and verify `pytest -q` passes."
        )
        verify = f'''import os, subprocess, sys
from pathlib import Path
sys.path.insert(0, os.getcwd())
from {pkg}.intervals import merge_intervals, subtract_blackouts

assert merge_intervals([(8, 12), (1, 5), (5, 8), (4, 4), (9, 7)]) == [(1, 12)]
assert subtract_blackouts([(0, 30)], [(10, 20)]) == [(0, 10), (20, 30)]
assert subtract_blackouts([(0, 10), (10, 20)], [(5, 15), (15, 25)]) == [(0, 5)]
assert subtract_blackouts([(2, 8)], [(0, 10)]) == []
assert subtract_blackouts([(0, 10)], [(10, 15), (0, 0)]) == [(0, 10)]
''' + _ast_test_check_snippet(f"tests/test_{pkg}.py", ["test_disjoint_merge"]) + '''
r = subprocess.run(["pytest", "-q"], capture_output=True, text=True)
assert r.returncode == 0, f"pytest failed:\\n{r.stdout}\\n{r.stderr}"
print("PASS")
'''
        out.append(
            _make_terminal_task(
                task_id=f"pi_term_bug_train_{15 + i:02d}_{slug}",
                split="train",
                archetype="bugfix_and_tests",
                repo=f"pi_term/bugfix_and_tests/{slug}",
                scenario_key=f"bugfix_and_tests::interval_sched::{slug}",
                title=f"Fix interval merge and blackout split bugs in {pkg}",
                prompt=prompt,
                workspace_files={
                    f"{pkg}/__init__.py": "from .intervals import merge_intervals, subtract_blackouts\n",
                    f"{pkg}/intervals.py": buggy,
                    f"tests/test_{pkg}.py": init_test,
                },
                verify_script=verify,
                gold_files={f"{pkg}/intervals.py": gold, f"tests/test_{pkg}.py": gold_test},
                metadata={"family": "interval_sched", "pkg": pkg},
            )
        )
    return out


def _gen_expr_eval_tasks() -> list[dict[str, Any]]:
    variants = [
        ("expr_a", "calcbox_a", 2),
        ("expr_b", "calcbox_b", 3),
        ("expr_c", "calcbox_c", 4),
        ("expr_d", "calcbox_d", 5),
        ("expr_e", "calcbox_e", 6),
    ]
    out: list[dict[str, Any]] = []
    for i, (slug, pkg, base_x) in enumerate(variants):
        buggy = '''import re

_TOK_RE = re.compile(r"\\s*(?:(\\d+(?:\\.\\d+)?)|([A-Za-z_][A-Za-z0-9_]*)|(\\*\\*|[()+\\-*/]))")


def evaluate(expr: str, env: dict[str, float] | None = None) -> float:
    """Safe arithmetic evaluator supporting +, -, *, /, **, unary +/-, (), variables."""
    variables = env or {}
    tokens: list[tuple[str, str]] = []
    pos = 0
    while pos < len(expr):
        if expr[pos].isspace():
            pos += 1
            continue
        m = _TOK_RE.match(expr, pos)
        if not m:
            raise ValueError(f"Unexpected token at {pos}: {expr[pos:]!r}")
        if m.group(1) is not None:
            tokens.append(("NUM", m.group(1)))
        elif m.group(2) is not None:
            tokens.append(("ID", m.group(2)))
        else:
            tokens.append(("OP", m.group(3)))
        pos = m.end()

    idx = 0

    def peek():
        return tokens[idx] if idx < len(tokens) else ("EOF", "")

    def consume():
        nonlocal idx
        tok = tokens[idx]
        idx += 1
        return tok

    def parse_expr() -> float:
        val = parse_term()
        while peek()[1] in ("+", "-"):
            op = consume()[1]
            rhs = parse_term()
            val = val + rhs if op == "+" else val - rhs
        return val

    def parse_term() -> float:
        val = parse_power()
        while peek()[1] in ("*", "/"):
            op = consume()[1]
            rhs = parse_power()
            val = val * rhs if op == "*" else val / rhs
        return val

    def parse_power() -> float:
        # Bug 1: left-associative instead of right-associative (2**3**2 gives 64 instead of 512!)
        # Bug 2: unary minus binds tighter than ** (so -2**2 gives 4 instead of -4!)
        val = parse_unary()
        while peek()[1] == "**":
            consume()
            rhs = parse_unary()
            val = val ** rhs
        return val

    def parse_unary() -> float:
        if peek()[1] == "-":
            consume()
            return -parse_unary()
        if peek()[1] == "+":
            consume()
            return parse_unary()
        return parse_primary()

    def parse_primary() -> float:
        kind, text = peek()
        if kind == "NUM":
            consume()
            return float(text)
        if kind == "ID":
            consume()
            # Bug 3: returns 0.0 instead of raising KeyError/ValueError on unknown variable
            return float(variables.get(text, 0.0))
        if text == "(":
            consume()
            val = parse_expr()
            if peek()[1] != ")":
                raise ValueError("Missing closing parenthesis")
            consume()
            return val
        raise ValueError(f"Unexpected token: {text!r}")

    res = parse_expr()
    if peek()[0] != "EOF":
        raise ValueError(f"Trailing token: {peek()[1]!r}")
    return res
'''
        gold = '''import re

_TOK_RE = re.compile(r"\\s*(?:(\\d+(?:\\.\\d+)?)|([A-Za-z_][A-Za-z0-9_]*)|(\\*\\*|[()+\\-*/]))")


def evaluate(expr: str, env: dict[str, float] | None = None) -> float:
    """Safe arithmetic evaluator supporting +, -, *, /, **, unary +/-, (), variables."""
    variables = env or {}
    tokens: list[tuple[str, str]] = []
    pos = 0
    while pos < len(expr):
        if expr[pos].isspace():
            pos += 1
            continue
        m = _TOK_RE.match(expr, pos)
        if not m:
            raise ValueError(f"Unexpected token at {pos}: {expr[pos:]!r}")
        if m.group(1) is not None:
            tokens.append(("NUM", m.group(1)))
        elif m.group(2) is not None:
            tokens.append(("ID", m.group(2)))
        else:
            tokens.append(("OP", m.group(3)))
        pos = m.end()

    if not tokens:
        raise ValueError("Empty expression")

    idx = 0

    def peek():
        return tokens[idx] if idx < len(tokens) else ("EOF", "")

    def consume():
        nonlocal idx
        tok = tokens[idx]
        idx += 1
        return tok

    def parse_expr() -> float:
        val = parse_term()
        while peek()[1] in ("+", "-"):
            op = consume()[1]
            rhs = parse_term()
            val = val + rhs if op == "+" else val - rhs
        return val

    def parse_term() -> float:
        val = parse_unary()
        while peek()[1] in ("*", "/"):
            op = consume()[1]
            rhs = parse_unary()
            if op == "*":
                val = val * rhs
            else:
                if rhs == 0:
                    raise ZeroDivisionError("Division by zero")
                val = val / rhs
        return val

    def parse_unary() -> float:
        if peek()[1] == "-":
            consume()
            return -parse_unary()
        if peek()[1] == "+":
            consume()
            return parse_unary()
        return parse_power()

    def parse_power() -> float:
        base = parse_primary()
        if peek()[1] == "**":
            consume()
            exp = parse_unary()
            return base ** exp
        return base

    def parse_primary() -> float:
        kind, text = peek()
        if kind == "NUM":
            consume()
            return float(text)
        if kind == "ID":
            consume()
            if text not in variables:
                raise KeyError(f"Unknown variable: {text}")
            return float(variables[text])
        if text == "(":
            consume()
            val = parse_expr()
            if peek()[1] != ")":
                raise ValueError("Missing closing parenthesis")
            consume()
            return val
        raise ValueError(f"Unexpected token: {text!r}")

    res = parse_expr()
    if peek()[0] != "EOF":
        raise ValueError(f"Trailing token: {peek()[1]!r}")
    return res
'''
        init_test = f'''from {pkg}.evaluator import evaluate


def test_basic_arithmetic():
    assert evaluate("1 + {base_x} * 3") == {1 + base_x * 3}
'''
        gold_test = init_test + '''

def test_power_associativity_and_unary_precedence():
    assert evaluate("2 ** 3 ** 2") == 512.0
    assert evaluate("-2 ** 2") == -4.0
    assert evaluate("2 ** -2") == 0.25
    assert evaluate("(-2) ** 2") == 4.0


def test_unknown_variable_and_errors():
    import pytest
    with pytest.raises(KeyError):
        evaluate("x + 1", {})
    with pytest.raises(ZeroDivisionError):
        evaluate("10 / (2 - 2)")
'''
        prompt = (
            f"Fix operator precedence, associativity, and variable error bugs in `{pkg}/evaluator.py` (`evaluate`) and add at least 2 regression tests in `tests/test_{pkg}.py`.\n\n"
            "Requirements (matching Python arithmetic semantics):\n"
            "1. Exponentiation `**` is right-associative (`2 ** 3 ** 2 == 512`).\n"
            "2. Unary `-`/`+` has lower precedence than `**` on the left (`-2 ** 2 == -4`), while still allowed on the right exponent (`2 ** -2 == 0.25`).\n"
            "3. Unknown variable names must raise `KeyError` (NOT default to 0.0), division by zero raises `ZeroDivisionError`, and empty/malformed expressions raise `ValueError`.\n"
            f"4. Keep `test_basic_arithmetic`, add >= 2 new `def test_*` functions in `tests/test_{pkg}.py`, and verify `pytest -q` passes."
        )
        verify = f'''import os, subprocess, sys
from pathlib import Path
sys.path.insert(0, os.getcwd())
from {pkg}.evaluator import evaluate

assert evaluate("2 ** 3 ** 2") == 512.0
assert evaluate("-2 ** 2") == -4.0
assert evaluate("(-2) ** 2") == 4.0
assert evaluate("2 ** -2") == 0.25
assert evaluate("-(x + 1) ** 2", {{"x": {base_x}}}) == -((({base_x} + 1) ** 2))
try:
    evaluate("missing_var + 1", {{}})
    raise AssertionError("Expected KeyError for unknown var")
except KeyError:
    pass
try:
    evaluate("5 / 0")
    raise AssertionError("Expected ZeroDivisionError")
except ZeroDivisionError:
    pass
''' + _ast_test_check_snippet(f"tests/test_{pkg}.py", ["test_basic_arithmetic"]) + '''
r = subprocess.run(["pytest", "-q"], capture_output=True, text=True)
assert r.returncode == 0, f"pytest failed:\\n{r.stdout}\\n{r.stderr}"
print("PASS")
'''
        out.append(
            _make_terminal_task(
                task_id=f"pi_term_bug_train_{20 + i:02d}_{slug}",
                split="train",
                archetype="bugfix_and_tests",
                repo=f"pi_term/bugfix_and_tests/{slug}",
                scenario_key=f"bugfix_and_tests::expr_eval::{slug}",
                title=f"Fix operator precedence and variable lookup bugs in {pkg}",
                prompt=prompt,
                workspace_files={
                    f"{pkg}/__init__.py": "from .evaluator import evaluate\n",
                    f"{pkg}/evaluator.py": buggy,
                    f"tests/test_{pkg}.py": init_test,
                },
                verify_script=verify,
                gold_files={f"{pkg}/evaluator.py": gold, f"tests/test_{pkg}.py": gold_test},
                metadata={"family": "expr_eval", "pkg": pkg},
            )
        )
    return out


def _gen_mini_patch_tasks() -> list[dict[str, Any]]:
    variants = [
        ("patch_a", "patchkit_a", "alpha"),
        ("patch_b", "patchkit_b", "beta"),
        ("patch_c", "patchkit_c", "gamma"),
        ("patch_d", "patchkit_d", "delta"),
        ("patch_e", "patchkit_e", "epsilon"),
    ]
    out: list[dict[str, Any]] = []
    for i, (slug, pkg, tag) in enumerate(variants):
        buggy = '''class PatchError(ValueError):
    pass


def apply_hunks(original_lines: list[str], hunks: list[dict]) -> list[str]:
    """Apply line-based patch hunks atomically.

    Each hunk dict has:
      - `start_line`: 1-indexed starting line in `original_lines`
      - `old_lines`: exact list of lines expected starting at `start_line`
      - `new_lines`: replacement lines
    """
    result = list(original_lines)
    # Bug 1: does not track cumulative offset delta after prior hunks change length!
    # Bug 2: does not verify overlapping hunks or out-of-bounds indices cleanly!
    for h in hunks:
        idx = int(h["start_line"]) - 1
        old = list(h["old_lines"])
        new = list(h["new_lines"])
        if result[idx : idx + len(old)] != old:
            raise PatchError(f"Context mismatch at line {h['start_line']}")
        result[idx : idx + len(old)] = new
    return result
'''
        gold = '''class PatchError(ValueError):
    pass


def apply_hunks(original_lines: list[str], hunks: list[dict]) -> list[str]:
    """Apply line-based patch hunks atomically against `original_lines`."""
    n = len(original_lines)
    validated: list[tuple[int, int, list[str]]] = []
    for h in hunks:
        start_line = int(h["start_line"])
        old = list(h["old_lines"])
        new = list(h["new_lines"])
        idx = start_line - 1
        if idx < 0 or idx + len(old) > n:
            raise PatchError(f"Hunk out of bounds at line {start_line}")
        if original_lines[idx : idx + len(old)] != old:
            raise PatchError(f"Context mismatch at line {start_line}")
        validated.append((idx, idx + len(old), new))

    validated.sort(key=lambda x: (x[0], x[1]))
    for k in range(1, len(validated)):
        if validated[k - 1][1] > validated[k][0]:
            raise PatchError("Overlapping hunks are not allowed")

    result = list(original_lines)
    for start, end, new in reversed(validated):
        result[start:end] = new
    return result
'''
        init_test = f'''from {pkg}.patcher import apply_hunks


def test_single_hunk():
    lines = ["{tag}_1", "{tag}_2", "{tag}_3"]
    out = apply_hunks(lines, [{{"start_line": 2, "old_lines": ["{tag}_2"], "new_lines": ["{tag}_TWO"]}}])
    assert out == ["{tag}_1", "{tag}_TWO", "{tag}_3"]
'''
        gold_test = init_test + f'''

def test_multi_hunk_length_drift_and_unsorted():
    lines = ["L1", "L2", "L3", "L4", "L5"]
    hunks = [
        {{"start_line": 4, "old_lines": ["L4"], "new_lines": ["L4_new"]}},
        {{"start_line": 1, "old_lines": ["L1"], "new_lines": ["L1a", "L1b", "L1c"]}},
    ]
    assert apply_hunks(lines, hunks) == ["L1a", "L1b", "L1c", "L2", "L3", "L4_new", "L5"]


def test_overlap_and_out_of_bounds():
    import pytest
    from {pkg}.patcher import PatchError
    lines = ["a", "b", "c"]
    with pytest.raises(PatchError):
        apply_hunks(lines, [
            {{"start_line": 1, "old_lines": ["a", "b"], "new_lines": ["x"]}},
            {{"start_line": 2, "old_lines": ["b", "c"], "new_lines": ["y"]}},
        ])
    with pytest.raises(PatchError):
        apply_hunks(lines, [{{"start_line": 5, "old_lines": ["z"], "new_lines": ["w"]}}])
'''
        prompt = (
            f"Fix multi-hunk patching bugs in `{pkg}/patcher.py` (`apply_hunks`) and add at least 2 regression tests in `tests/test_{pkg}.py`.\n\n"
            "Requirements:\n"
            "1. All hunks' `start_line` (1-indexed) and `old_lines` refer to the ORIGINAL `original_lines` list (NOT incrementally mutated indices) — so inserting/deleting lines in an earlier hunk must NOT shift later hunks, and unsorted hunks must work.\n"
            "2. Validate bounds (`start_line >= 1` and `idx + len(old_lines) <= len(original_lines)`), exact context match against `original_lines`, and reject overlapping hunks by raising `PatchError`.\n"
            "3. Never mutate `original_lines` in place.\n"
            f"4. Keep `test_single_hunk`, add >= 2 new `def test_*` functions in `tests/test_{pkg}.py`, and verify `pytest -q` passes."
        )
        verify = f'''import os, subprocess, sys
from pathlib import Path
sys.path.insert(0, os.getcwd())
from {pkg}.patcher import PatchError, apply_hunks

orig = ["a", "b", "c", "d", "e"]
out = apply_hunks(orig, [
    {{"start_line": 1, "old_lines": ["a"], "new_lines": ["a1", "a2", "a3"]}},
    {{"start_line": 4, "old_lines": ["d", "e"], "new_lines": ["de"]}},
])
assert out == ["a1", "a2", "a3", "b", "c", "de"], out
assert orig == ["a", "b", "c", "d", "e"], "Input list mutated!"

# Pure insertion at EOF (old_lines=[])
out2 = apply_hunks(["x", "y"], [{{"start_line": 3, "old_lines": [], "new_lines": ["z"]}}])
assert out2 == ["x", "y", "z"], out2

for bad in [
    [{{"start_line": 1, "old_lines": ["a", "b"], "new_lines": ["x"]}}, {{"start_line": 2, "old_lines": ["b"], "new_lines": ["y"]}}],
    [{{"start_line": 0, "old_lines": ["a"], "new_lines": ["x"]}}],
    [{{"start_line": 5, "old_lines": ["e", "f"], "new_lines": ["x"]}}],
]:
    try:
        apply_hunks(orig, bad)
        raise AssertionError(f"Expected PatchError for {{bad}}")
    except PatchError:
        pass
''' + _ast_test_check_snippet(f"tests/test_{pkg}.py", ["test_single_hunk"]) + '''
r = subprocess.run(["pytest", "-q"], capture_output=True, text=True)
assert r.returncode == 0, f"pytest failed:\\n{r.stdout}\\n{r.stderr}"
print("PASS")
'''
        out.append(
            _make_terminal_task(
                task_id=f"pi_term_bug_train_{25 + i:02d}_{slug}",
                split="train",
                archetype="bugfix_and_tests",
                repo=f"pi_term/bugfix_and_tests/{slug}",
                scenario_key=f"bugfix_and_tests::mini_patch::{slug}",
                title=f"Fix multi-hunk offset drift and overlap validation in {pkg}",
                prompt=prompt,
                workspace_files={
                    f"{pkg}/__init__.py": "from .patcher import PatchError, apply_hunks\n",
                    f"{pkg}/patcher.py": buggy,
                    f"tests/test_{pkg}.py": init_test,
                },
                verify_script=verify,
                gold_files={f"{pkg}/patcher.py": gold, f"tests/test_{pkg}.py": gold_test},
                metadata={"family": "mini_patch", "pkg": pkg},
            )
        )
    return out


def _gen_heldout_semver_tasks() -> list[dict[str, Any]]:
    variants = [
        ("semver_alpha", "verbox_a", "1.4.2"),
        ("semver_beta", "verbox_b", "2.1.0"),
    ]
    out: list[dict[str, Any]] = []
    for i, (slug, pkg, base_ver) in enumerate(variants):
        buggy = '''import re

_VER_RE = re.compile(r"^(\\d+)\\.(\\d+)\\.(\\d+)(?:-([0-9A-Za-z.-]+))?(?:\\+([0-9A-Za-z.-]+))?$")


def parse_semver(raw: str) -> dict:
    m = _VER_RE.match(raw.strip())
    if not m:
        raise ValueError(f"Invalid semver: {raw!r}")
    return {
        "major": int(m.group(1)),
        "minor": int(m.group(2)),
        "patch": int(m.group(3)),
        "prerelease": m.group(4).split(".") if m.group(4) else [],
        "build": m.group(5) or "",
    }


def compare_semver(a: str, b: str) -> int:
    va, vb = parse_semver(a), parse_semver(b)
    t_a = (va["major"], va["minor"], va["patch"])
    t_b = (vb["major"], vb["minor"], vb["patch"])
    if t_a != t_b:
        return -1 if t_a < t_b else 1
    # Bug 1: treats prerelease as GREATER than release and compares build metadata!
    if va["prerelease"] != vb["prerelease"]:
        return -1 if va["prerelease"] < vb["prerelease"] else 1
    if va["build"] != vb["build"]:
        return -1 if va["build"] < vb["build"] else 1
    return 0


def satisfies(version: str, constraint: str) -> bool:
    # Bug 2: ignores comma-separated AND constraints and mishandles ^0.x.y caret upper bound!
    c = constraint.strip()
    if c.startswith("^"):
        base = parse_semver(c[1:])
        upper = f"{base['major'] + 1}.0.0"
        return compare_semver(version, c[1:]) >= 0 and compare_semver(version, upper) < 0
    if c.startswith("~"):
        base = parse_semver(c[1:])
        upper = f"{base['major']}.{base['minor'] + 1}.0"
        return compare_semver(version, c[1:]) >= 0 and compare_semver(version, upper) < 0
    if c.startswith(">="):
        return compare_semver(version, c[2:]) >= 0
    if c.startswith("<"):
        return compare_semver(version, c[1:]) < 0
    return compare_semver(version, c) == 0
'''
        gold = '''import re

_VER_RE = re.compile(r"^(\\d+)\\.(\\d+)\\.(\\d+)(?:-([0-9A-Za-z.-]+))?(?:\\+([0-9A-Za-z.-]+))?$")


def parse_semver(raw: str) -> dict:
    m = _VER_RE.match(raw.strip())
    if not m:
        raise ValueError(f"Invalid semver: {raw!r}")
    return {
        "major": int(m.group(1)),
        "minor": int(m.group(2)),
        "patch": int(m.group(3)),
        "prerelease": m.group(4).split(".") if m.group(4) else [],
        "build": m.group(5) or "",
    }


def _cmp_prerelease(pa: list[str], pb: list[str]) -> int:
    if not pa and not pb:
        return 0
    if not pa:
        return 1
    if not pb:
        return -1
    for xa, xb in zip(pa, pb):
        if xa == xb:
            continue
        a_num, b_num = xa.isdigit(), xb.isdigit()
        if a_num and b_num:
            ia, ib = int(xa), int(xb)
            if ia != ib:
                return -1 if ia < ib else 1
        elif a_num != b_num:
            return -1 if a_num else 1
        else:
            return -1 if xa < xb else 1
    if len(pa) == len(pb):
        return 0
    return -1 if len(pa) < len(pb) else 1


def compare_semver(a: str, b: str) -> int:
    va, vb = parse_semver(a), parse_semver(b)
    t_a = (va["major"], va["minor"], va["patch"])
    t_b = (vb["major"], vb["minor"], vb["patch"])
    if t_a != t_b:
        return -1 if t_a < t_b else 1
    return _cmp_prerelease(va["prerelease"], vb["prerelease"])


def _satisfies_single(version: str, clause: str) -> bool:
    c = clause.strip()
    if c.startswith("^"):
        target = c[1:].strip()
        base = parse_semver(target)
        if base["major"] > 0:
            upper = f"{base['major'] + 1}.0.0"
        elif base["minor"] > 0:
            upper = f"0.{base['minor'] + 1}.0"
        else:
            upper = f"0.0.{base['patch'] + 1}"
        return compare_semver(version, target) >= 0 and compare_semver(version, upper) < 0
    if c.startswith("~"):
        target = c[1:].strip()
        base = parse_semver(target)
        upper = f"{base['major']}.{base['minor'] + 1}.0"
        return compare_semver(version, target) >= 0 and compare_semver(version, upper) < 0
    if c.startswith(">="):
        return compare_semver(version, c[2:].strip()) >= 0
    if c.startswith("<="):
        return compare_semver(version, c[2:].strip()) <= 0
    if c.startswith(">"):
        return compare_semver(version, c[1:].strip()) > 0
    if c.startswith("<"):
        return compare_semver(version, c[1:].strip()) < 0
    if c.startswith("="):
        return compare_semver(version, c[1:].strip()) == 0
    return compare_semver(version, c) == 0


def satisfies(version: str, constraint: str) -> bool:
    clauses = [p.strip() for p in constraint.split(",") if p.strip()]
    if not clauses:
        raise ValueError("Empty constraint")
    return all(_satisfies_single(version, cl) for cl in clauses)
'''
        init_test = f'''from {pkg}.semver import compare_semver, satisfies


def test_basic_semver():
    assert compare_semver("{base_ver}", "{base_ver}") == 0
    assert satisfies("{base_ver}", ">={base_ver}") is True
'''
        gold_test = init_test + '''

def test_prerelease_and_build_precedence():
    assert compare_semver("1.0.0-alpha.2", "1.0.0-alpha.10") == -1
    assert compare_semver("1.0.0-alpha", "1.0.0") == -1
    assert compare_semver("1.0.0+build.1", "1.0.0+build.2") == 0


def test_zero_major_caret_and_compound_ranges():
    assert satisfies("0.2.5", "^0.2.3") is True
    assert satisfies("0.3.0", "^0.2.3") is False
    assert satisfies("0.0.3", "^0.0.3") is True
    assert satisfies("0.0.4", "^0.0.3") is False
    assert satisfies("1.5.0", ">=1.2.0, <2.0.0") is True
    assert satisfies("2.0.0", ">=1.2.0, <2.0.0") is False
'''
        prompt = (
            f"Fix SemVer 2.0 comparison and constraint matching bugs in `{pkg}/semver.py` and add at least 2 regression tests in `tests/test_{pkg}.py`.\n\n"
            "Requirements:\n"
            "1. Pre-release precedence (SemVer 2.0): a normal release has HIGHER precedence than a pre-release (`1.0.0-alpha < 1.0.0`); numeric dot-identifiers compare numerically (`alpha.2 < alpha.10`); numeric identifiers have lower precedence than non-numeric identifiers; build metadata (`+...`) is IGNORED in precedence.\n"
            "2. Caret (`^`) upper bounds: `^M.m.p` means `< (M+1).0.0` when `M > 0`, `< 0.(m+1).0` when `M == 0 and m > 0`, and `< 0.0.(p+1)` when `M == 0 and m == 0`.\n"
            "3. `satisfies(version, constraint)` must support comma-separated AND clauses (e.g. `>=1.2.0, <2.0.0`) as well as `^`, `~`, `>=`, `<=`, `>`, `<`, `=`.\n"
            f"4. Keep `test_basic_semver`, add >= 2 new `def test_*` functions in `tests/test_{pkg}.py`, and verify `pytest -q` passes."
        )
        verify = f'''import os, subprocess, sys
from pathlib import Path
sys.path.insert(0, os.getcwd())
from {pkg}.semver import compare_semver, satisfies

assert compare_semver("1.0.0-alpha", "1.0.0") == -1
assert compare_semver("1.0.0", "1.0.0-rc.1") == 1
assert compare_semver("1.0.0-alpha.2", "1.0.0-alpha.10") == -1
assert compare_semver("1.0.0-1", "1.0.0-alpha") == -1
assert compare_semver("1.0.0+001", "1.0.0+999") == 0
assert satisfies("0.2.9", "^0.2.3") is True
assert satisfies("0.3.0", "^0.2.3") is False
assert satisfies("0.0.3", "^0.0.3") is True
assert satisfies("0.0.4", "^0.0.3") is False
assert satisfies("1.8.0", ">=1.2.0, <2.0.0") is True
assert satisfies("2.0.0", ">=1.2.0, <2.0.0") is False
''' + _ast_test_check_snippet(f"tests/test_{pkg}.py", ["test_basic_semver"]) + '''
r = subprocess.run(["pytest", "-q"], capture_output=True, text=True)
assert r.returncode == 0, f"pytest failed:\\n{r.stdout}\\n{r.stderr}"
print("PASS")
'''
        out.append(
            _make_terminal_task(
                task_id=f"pi_term_bug_test_{i:02d}_{slug}",
                split="test",
                archetype="bugfix_and_tests",
                repo=f"pi_term/bugfix_and_tests/{slug}",
                scenario_key=f"bugfix_and_tests::semver_solver::{slug}",
                title=f"Fix SemVer 2.0 precedence and caret ranges in {pkg}",
                prompt=prompt,
                workspace_files={
                    f"{pkg}/__init__.py": "from .semver import parse_semver, compare_semver, satisfies\n",
                    f"{pkg}/semver.py": buggy,
                    f"tests/test_{pkg}.py": init_test,
                },
                verify_script=verify,
                gold_files={f"{pkg}/semver.py": gold, f"tests/test_{pkg}.py": gold_test},
                metadata={"family": "semver_solver", "pkg": pkg},
            )
        )
    return out


def _gen_heldout_dag_tasks() -> list[dict[str, Any]]:
    variants = [
        ("dag_alpha", "dagbox_a", 5),
        ("dag_beta", "dagbox_b", 8),
    ]
    out: list[dict[str, Any]] = []
    for i, (slug, pkg, base_dur) in enumerate(variants):
        buggy = '''class CycleError(ValueError):
    def __init__(self, message: str, cycle: list[str] | None = None) -> None:
        super().__init__(message)
        self.cycle = cycle or []


def topo_order(deps: dict[str, list[str]]) -> list[str]:
    """Return lexicographically smallest valid topological execution order.

    `deps[node]` lists prerequisite nodes that must run BEFORE `node`.
    """
    # Bug 1: uses FIFO queue instead of min-heap -> not lexicographically smallest!
    # Bug 2: fails to raise CycleError with cycle nodes on cyclic graphs!
    in_deg = {n: len(set(ps)) for n, ps in deps.items()}
    children: dict[str, list[str]] = {n: [] for n in deps}
    for n, ps in deps.items():
        for p in set(ps):
            children[p].append(n)
    q = [n for n, d in in_deg.items() if d == 0]
    order = []
    while q:
        cur = q.pop(0)
        order.append(cur)
        for ch in children[cur]:
            in_deg[ch] -= 1
            if in_deg[ch] == 0:
                q.append(ch)
    return order


def critical_path_duration(deps: dict[str, list[str]], durations: dict[str, int]) -> int:
    # Bug 3: sums all durations instead of computing longest dependency chain!
    return sum(durations[n] for n in topo_order(deps))
'''
        gold = '''import heapq


class CycleError(ValueError):
    def __init__(self, message: str, cycle: list[str] | None = None) -> None:
        super().__init__(message)
        self.cycle = cycle or []


def _find_cycle(deps: dict[str, list[str]]) -> list[str]:
    state: dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=done
    stack: list[str] = []
    pos: dict[str, int] = {}

    def dfs(u: str) -> list[str] | None:
        state[u] = 1
        pos[u] = len(stack)
        stack.append(u)
        for v in sorted(set(deps.get(u, []))):
            st = state.get(v, 0)
            if st == 1:
                return stack[pos[v] :] + [v]
            if st == 0:
                cyc = dfs(v)
                if cyc is not None:
                    return cyc
        stack.pop()
        state[u] = 2
        return None

    for node in sorted(deps):
        if state.get(node, 0) == 0:
            cyc = dfs(node)
            if cyc is not None:
                return cyc
    return []


def topo_order(deps: dict[str, list[str]]) -> list[str]:
    """Return lexicographically smallest valid topological order using a min-heap."""
    all_nodes = set(deps.keys())
    for ps in deps.values():
        all_nodes.update(ps)
    norm_deps = {n: sorted(set(deps.get(n, []))) for n in all_nodes}

    in_deg = {n: len(ps) for n, ps in norm_deps.items()}
    children: dict[str, list[str]] = {n: [] for n in all_nodes}
    for n, ps in norm_deps.items():
        for p in ps:
            children[p].append(n)

    heap = [n for n, d in in_deg.items() if d == 0]
    heapq.heapify(heap)
    order: list[str] = []
    while heap:
        cur = heapq.heappop(heap)
        order.append(cur)
        for ch in children[cur]:
            in_deg[ch] -= 1
            if in_deg[ch] == 0:
                heapq.heappush(heap, ch)

    if len(order) != len(all_nodes):
        cyc = _find_cycle(norm_deps)
        raise CycleError(f"Dependency cycle detected: {cyc}", cycle=cyc)
    return order


def critical_path_duration(deps: dict[str, list[str]], durations: dict[str, int]) -> int:
    """Compute makespan (longest dependency chain duration) of the DAG."""
    order = topo_order(deps)
    finish: dict[str, int] = {}
    for node in order:
        prereqs = set(deps.get(node, []))
        best_pre = max((finish[p] for p in prereqs), default=0)
        finish[node] = best_pre + int(durations[node])
    return max(finish.values(), default=0)
'''
        init_test = f'''from {pkg}.planner import topo_order


def test_linear_chain():
    assert topo_order({{"a": [], "b": ["a"], "c": ["b"]}}) == ["a", "b", "c"]
'''
        gold_test = init_test + f'''

def test_lexicographic_order_and_critical_path():
    from {pkg}.planner import critical_path_duration
    deps = {{"z": [], "a": ["z"], "b": [], "c": ["a", "b"]}}
    assert topo_order(deps) == ["b", "z", "a", "c"]
    durs = {{"z": {base_dur}, "a": 4, "b": 2, "c": 3}}
    assert critical_path_duration(deps, durs) == {base_dur} + 4 + 3


def test_cycle_raises_cycle_error():
    import pytest
    from {pkg}.planner import CycleError
    with pytest.raises(CycleError) as exc:
        topo_order({{"a": ["b"], "b": ["c"], "c": ["a"]}})
    assert len(exc.value.cycle) >= 3
'''
        prompt = (
            f"Fix DAG scheduling, cycle detection, and critical-path duration bugs in `{pkg}/planner.py` and add at least 2 regression tests in `tests/test_{pkg}.py`.\n\n"
            "Requirements:\n"
            "1. `topo_order(deps)` (where `deps[u]` lists prerequisites of `u`) must always choose the lexicographically smallest ready node next (using a min-heap / Kahn's algorithm) and deduplicate duplicate prerequisites.\n"
            "2. If a cycle exists, `topo_order` must raise `CycleError` with a non-empty `.cycle` attribute listing the cycle nodes.\n"
            "3. `critical_path_duration(deps, durations)` must compute the true longest-path (parallel makespan) duration through the DAG (NOT the sum of all task durations!), and raise `CycleError` on cyclic graphs.\n"
            f"4. Keep `test_linear_chain`, add >= 2 new `def test_*` functions in `tests/test_{pkg}.py`, and verify `pytest -q` passes."
        )
        verify = f'''import os, subprocess, sys
from pathlib import Path
sys.path.insert(0, os.getcwd())
from {pkg}.planner import CycleError, critical_path_duration, topo_order

# Lexicographic priority even when unlocking an earlier letter!
deps = {{"c": [], "a": ["c"], "d": []}}
assert topo_order(deps) == ["c", "a", "d"], topo_order(deps)

# Diamond DAG parallel makespan
diamond = {{"start": [], "fast": ["start"], "slow": ["start"], "end": ["fast", "slow", "slow"]}}
durs = {{"start": {base_dur}, "fast": 2, "slow": 9, "end": 4}}
assert critical_path_duration(diamond, durs) == {base_dur} + 9 + 4

# Cycle detection
try:
    topo_order({{"x": ["y"], "y": ["z"], "z": ["x"], "ok": []}})
    raise AssertionError("Expected CycleError")
except CycleError as exc:
    assert len(exc.cycle) >= 3 and set(exc.cycle).issubset({{"x", "y", "z"}}), exc.cycle
''' + _ast_test_check_snippet(f"tests/test_{pkg}.py", ["test_linear_chain"]) + '''
r = subprocess.run(["pytest", "-q"], capture_output=True, text=True)
assert r.returncode == 0, f"pytest failed:\\n{r.stdout}\\n{r.stderr}"
print("PASS")
'''
        out.append(
            _make_terminal_task(
                task_id=f"pi_term_bug_test_{2 + i:02d}_{slug}",
                split="test",
                archetype="bugfix_and_tests",
                repo=f"pi_term/bugfix_and_tests/{slug}",
                scenario_key=f"bugfix_and_tests::dag_planner::{slug}",
                title=f"Fix lexicographic DAG ordering, cycle detection, and critical path in {pkg}",
                prompt=prompt,
                workspace_files={
                    f"{pkg}/__init__.py": "from .planner import CycleError, topo_order, critical_path_duration\n",
                    f"{pkg}/planner.py": buggy,
                    f"tests/test_{pkg}.py": init_test,
                },
                verify_script=verify,
                gold_files={f"{pkg}/planner.py": gold, f"tests/test_{pkg}.py": gold_test},
                metadata={"family": "dag_planner", "pkg": pkg},
            )
        )
    return out


def _generate_bugfix_and_tests_tasks(split: str) -> list[dict[str, Any]]:
    if split == "train":
        return (
            _gen_ttl_cache_tasks()
            + _gen_rate_limiter_tasks()
            + _gen_route_matcher_tasks()
            + _gen_interval_sched_tasks()
            + _gen_expr_eval_tasks()
            + _gen_mini_patch_tasks()
        )
    return _gen_heldout_semver_tasks() + _gen_heldout_dag_tasks()


# ---------------------------------------------------------------------------
# Dataset Assembly, 100% bwrap Verification, Overlap Assertions & Smoke Tests
# ---------------------------------------------------------------------------
def generate_all_terminal_tasks(split: str) -> list[dict[str, Any]]:
    assert split in ("train", "test"), f"Invalid split: {split}"
    return (
        _generate_git_rescue_tasks(split)
        + _generate_symbol_refactor_tasks(split)
        + _generate_cli_debug_tasks(split)
        + _generate_log_pipeline_tasks(split)
        + _generate_config_build_repair_tasks(split)
        + _generate_bugfix_and_tests_tasks(split)
    )


async def verify_terminal_task_in_bwrap(
    task: dict[str, Any],
    *,
    sem: asyncio.Semaphore | None = None,
    timeout_s: float = 20.0,
) -> tuple[bool, bool, str]:
    """Verify inside `bwrap` that initial workspace FAILS `verify_script` and gold solution PASSES."""
    verify_script = str(task["verify_script"])
    ws_files = dict(task["workspace_files"])
    setup_cmds = list(task.get("setup_cmds") or [])
    gold_files = dict(task.get("_gold_files") or {})
    gold_cmds = list(task.get("_gold_cmds") or [])

    # 1. Initial workspace MUST FAIL
    with PiTerminalWorkspace(ws_files, setup_cmds=setup_cmds, semaphore=sem) as ws_init:
        res_init = await ws_init.verify_terminal_task(verify_script, timeout_s=timeout_s)
        init_failed = (not res_init.passed) and (not res_init.timed_out)

    # 2. Fresh workspace with gold files + gold commands MUST PASS
    with PiTerminalWorkspace(ws_files, setup_cmds=setup_cmds, semaphore=sem) as ws_gold:
        for rel_path, content in gold_files.items():
            ws_gold.pi_write(rel_path, content)
        for cmd in gold_cmds:
            sh = await ws_gold.run_shell(cmd, timeout_s=15.0)
            if sh.returncode != 0 or sh.timed_out:
                return (
                    init_failed,
                    False,
                    f"Gold cmd failed ({cmd!r}, rc={sh.returncode}): {sh.stdout[:200]} {sh.stderr[:200]}",
                )
        res_gold = await ws_gold.verify_terminal_task(verify_script, timeout_s=timeout_s)
        gold_passed = res_gold.passed

    detail = ""
    if not init_failed:
        detail = f"Initial workspace unexpectedly PASSED! stdout={res_init.stdout[:240]} stderr={res_init.stderr[:240]}"
    elif not gold_passed:
        detail = (
            f"Gold solution FAILED (rc={res_gold.returncode}, timed_out={res_gold.timed_out})! "
            f"stdout={res_gold.stdout[:300]} stderr={res_gold.stderr[:300]}"
        )
    return init_failed, gold_passed, detail


def _sample_balanced_real_swe(
    rows: list[dict[str, Any]],
    target_count: int,
    split: str,
) -> list[dict[str, Any]]:
    """Deterministically select `target_count` real_swe tasks balanced evenly across repos."""
    by_repo: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        repo_key = str(r.get("repo") or r.get("repo_slug"))
        by_repo.setdefault(repo_key, []).append(r)

    repo_names = sorted(by_repo.keys())
    for rk in repo_names:
        by_repo[rk].sort(key=lambda x: str(x.get("instance_id") or x.get("task_id")))

    selected: list[dict[str, Any]] = []
    round_idx = 0
    while len(selected) < target_count:
        progressed = False
        for rk in repo_names:
            bucket = by_repo[rk]
            if round_idx < len(bucket):
                raw = dict(bucket[round_idx])
                inst_id = str(raw.get("instance_id") or raw.get("task_id"))
                raw["task_id"] = f"pi_rswe_{split}_{raw['task_id']}"
                raw["domain"] = "pi_terminal"
                raw["kind"] = "real_swe"
                raw["split"] = split
                raw["archetype"] = "real_swe"
                raw["scenario_key"] = f"real_swe::{inst_id}"
                selected.append(raw)
                progressed = True
                if len(selected) >= target_count:
                    break
        if not progressed:
            break
        round_idx += 1
    return selected


def _strip_gold_fields(task: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in task.items() if not k.startswith("_gold_")}


def _assert_zero_overlap(train_tasks: list[dict[str, Any]], test_tasks: list[dict[str, Any]]) -> None:
    def _check_disjoint(label: str, tr_set: set[str], te_set: set[str]) -> None:
        overlap = tr_set & te_set
        assert not overlap, f"Train/Test overlap in {label}: {sorted(overlap)[:10]}"

    _check_disjoint("task_id", {t["task_id"] for t in train_tasks}, {t["task_id"] for t in test_tasks})
    _check_disjoint("repo", {str(t["repo"]) for t in train_tasks}, {str(t["repo"]) for t in test_tasks})
    _check_disjoint(
        "scenario_key",
        {str(t["scenario_key"]) for t in train_tasks},
        {str(t["scenario_key"]) for t in test_tasks},
    )

    tr_inst = {str(t["instance_id"]) for t in train_tasks if "instance_id" in t}
    te_inst = {str(t["instance_id"]) for t in test_tasks if "instance_id" in t}
    _check_disjoint("real_swe.instance_id", tr_inst, te_inst)

    for meta_key in ("pkg", "family", "cli_name", "script_name", "primary_symbol"):
        tr_m = {str(t.get("metadata", {}).get(meta_key)) for t in train_tasks if meta_key in t.get("metadata", {})}
        te_m = {str(t.get("metadata", {}).get(meta_key)) for t in test_tasks if meta_key in t.get("metadata", {})}
        _check_disjoint(f"metadata.{meta_key}", tr_m, te_m)


async def build_and_verify_pi_datasets(
    out_dir: str | Path = DEFAULT_PI_DATA_DIR,
    *,
    swe_data_dir: str | Path = DEFAULT_SWE_DATA_DIR,
    train_real_swe_count: int = 200,
    test_real_swe_count: int = 24,
    max_concurrent: int = 12,
    verify_all: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build, 100% bwrap-verify, overlap-check, and write train & test `pi_terminal` JSONL datasets."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    swe_dir = Path(swe_data_dir)

    train_term = generate_all_terminal_tasks("train")
    test_term = generate_all_terminal_tasks("test")
    all_term = train_term + test_term

    if verify_all:
        sem = asyncio.Semaphore(max_concurrent)

        async def _verify_one(t: dict[str, Any]) -> tuple[str, bool, bool, str]:
            bf, gp, det = await verify_terminal_task_in_bwrap(t, sem=sem)
            return t["task_id"], bf, gp, det

        results = await asyncio.gather(*[_verify_one(t) for t in all_term])
        failures = [(tid, bf, gp, det) for tid, bf, gp, det in results if not (bf and gp)]
        if failures:
            lines = [
                f"  - {tid}: init_failed={bf}, gold_passed={gp} | {det}"
                for tid, bf, gp, det in failures[:15]
            ]
            raise RuntimeError(
                f"{len(failures)}/{len(all_term)} terminal tasks failed bwrap verification:\n"
                + "\n".join(lines)
            )

    raw_train_rswe = load_real_swe_tasks(swe_dir / "train_real_swe.jsonl")
    raw_test_rswe = load_real_swe_tasks(swe_dir / "test_real_swe.jsonl")
    train_rswe = _sample_balanced_real_swe(raw_train_rswe, train_real_swe_count, "train")
    test_rswe = _sample_balanced_real_swe(raw_test_rswe, test_real_swe_count, "test")

    train_all = [_strip_gold_fields(t) for t in train_term] + train_rswe
    test_all = [_strip_gold_fields(t) for t in test_term] + test_rswe

    # Strict 0% train/test overlap checks across all identifiers and namespaces
    _assert_zero_overlap(train_all, test_all)

    train_path = out / "train_pi_terminal.jsonl"
    test_path = out / "test_pi_terminal.jsonl"
    with train_path.open("w", encoding="utf-8") as f:
        for t in train_all:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    with test_path.open("w", encoding="utf-8") as f:
        for t in test_all:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")

    return train_all, test_all


# ---------------------------------------------------------------------------
# Comprehensive Smoke Test Suite (Every pi Tool + Error Paths + Both Env Kinds)
# ---------------------------------------------------------------------------
async def run_smoke_tests() -> dict[str, Any]:
    """Exercise every `pi` tool, edit edge cases, path traversal rejection, bwrap isolation,
    and full `PiTerminalEnv` episodes for both `terminal_task` and `real_swe`.
    """
    from agentic_tools import format_inkling_tool_call

    report: dict[str, Any] = {}

    # 1. Tool-by-tool tests inside PiTerminalWorkspace
    sample_files = {
        "README.md": "# Demo Project\nLine 2\nLine 3\n",
        "src/app.py": (
            "def alpha():\n"
            "    val = 1\n"
            "    return val\n\n"
            "def dup_helper():\n"
            "    return 0\n\n"
            "def dup_other():\n"
            "    return 0\n\n"
            "def omega():\n"
            "    return 99\n"
        ),
        "src/sub/util.py": "TOKEN = 'HelloWorld'\n",
        "data/notes.txt": "alpha item\nBETA item\n",
    }
    with PiTerminalWorkspace(sample_files) as ws:
        # ls
        out_ls, ok = await ws.execute_pi_tool(ToolCall("ls", {}))
        assert ok and "data/" in out_ls and "README.md" in out_ls and "src/" in out_ls, out_ls

        # find
        out_find, ok = await ws.execute_pi_tool(ToolCall("find", {"pattern": "*.py"}))
        assert ok and "src/app.py" in out_find and "src/sub/util.py" in out_find and "README.md" not in out_find, out_find

        # grep (regex + ignoreCase + glob + context + literal)
        out_grep1, ok = await ws.execute_pi_tool(
            ToolCall("grep", {"pattern": "hello", "ignoreCase": True, "glob": "**/*.py"})
        )
        assert ok and "src/sub/util.py:1:" in out_grep1, out_grep1

        out_grep2, ok = await ws.execute_pi_tool(
            ToolCall("grep", {"pattern": "val = 1", "path": "src/app.py", "literal": True, "context": 1})
        )
        assert ok and "src/app.py-1-" in out_grep2 and "src/app.py:2:" in out_grep2 and "src/app.py-3-" in out_grep2, out_grep2

        # read (full + offset/limit)
        out_read, ok = await ws.execute_pi_tool(ToolCall("read", {"path": "src/app.py", "offset": 2, "limit": 2}))
        assert ok and "val = 1" in out_read and "return val" in out_read and "more lines in file" in out_read, out_read

        # edit: batched multiple non-overlapping edits + unified diff preview
        out_edit, ok = await ws.execute_pi_tool(
            ToolCall(
                "edit",
                {
                    "path": "src/app.py",
                    "edits": [
                        {"oldText": "    val = 1\n    return val", "newText": "    val = 10\n    return val * 2"},
                        {"oldText": "def omega():\n    return 99", "newText": "def omega():\n    return 999"},
                    ],
                },
            )
        )
        assert ok and "Successfully replaced 2 block(s)" in out_edit and "+    val = 10" in out_edit and "+    return 999" in out_edit, out_edit
        updated_app = (ws.root / "src/app.py").read_text(encoding="utf-8")
        assert "val = 10" in updated_app and "return 999" in updated_app

        # edit: overlapping edits MUST FAIL atomically (file untouched)
        snap_before = (ws.root / "src/app.py").read_text(encoding="utf-8")
        out_ov, ok = await ws.execute_pi_tool(
            ToolCall(
                "edit",
                {
                    "path": "src/app.py",
                    "edits": [
                        {"oldText": "def alpha():\n    val = 10", "newText": "def alpha():\n    val = 20"},
                        {"oldText": "val = 10", "newText": "val = 30"},
                    ],
                },
            )
        )
        assert (not ok) and "overlap" in out_ov.lower(), out_ov
        assert (ws.root / "src/app.py").read_text(encoding="utf-8") == snap_before

        # edit: non-unique / ambiguous oldText MUST FAIL atomically
        out_dup, ok = await ws.execute_pi_tool(
            ToolCall("edit", {"path": "src/app.py", "edits": [{"oldText": "return 0", "newText": "return 1"}]})
        )
        assert (not ok) and "2 occurrences" in out_dup, out_dup
        assert (ws.root / "src/app.py").read_text(encoding="utf-8") == snap_before

        # edit: malformed args (missing edits array / empty edits) increments malformed_json
        mal_before = ws.stats.malformed_json
        out_mal1, ok1 = await ws.execute_pi_tool(ToolCall("edit", {"path": "src/app.py", "oldText": "x", "newText": "y"}))
        out_mal2, ok2 = await ws.execute_pi_tool(ToolCall("edit", {"path": "src/app.py", "edits": []}))
        assert (not ok1) and (not ok2) and ws.stats.malformed_json == mal_before + 2, (out_mal1, out_mal2, ws.stats)

        # write: creates nested directories
        out_wr, ok = await ws.execute_pi_tool(ToolCall("write", {"path": "nested/dir/new.txt", "content": "ok\n"}))
        assert ok and (ws.root / "nested/dir/new.txt").read_text(encoding="utf-8") == "ok\n", out_wr

        # bash inside bwrap (runs in /workspace, non-zero exit code counts as valid tool call)
        valid_before = ws.stats.calls_valid
        out_sh, ok = await ws.execute_pi_tool(ToolCall("bash", {"command": "pwd && cat nested/dir/new.txt", "timeout": 5}))
        assert ok and "/workspace" in out_sh and "ok" in out_sh and ws.stats.calls_valid == valid_before + 1, out_sh

        out_sh_nz, ok = await ws.execute_pi_tool(ToolCall("bash", {"command": "exit 7"}))
        assert ok and "Command exited with code 7" in out_sh_nz, out_sh_nz

        # Path traversal rejection across read/write/edit/ls/find/grep
        for bad_path in ("../etc/passwd", "/etc/passwd", "~/secret", "src/../../outside.txt"):
            for tname, targs in [
                ("read", {"path": bad_path}),
                ("write", {"path": bad_path, "content": "x"}),
                ("edit", {"path": bad_path, "edits": [{"oldText": "a", "newText": "b"}]}),
                ("ls", {"path": bad_path}),
                ("find", {"pattern": "*", "path": bad_path}),
                ("grep", {"pattern": "root", "path": bad_path}),
            ]:
                err_out, ok = await ws.execute_pi_tool(ToolCall(tname, targs))
                assert not ok, f"Path traversal NOT rejected for {tname}({bad_path!r}): {err_out}"

        report["tool_smoke_stats"] = ws.stats.to_dict()

    # 2. End-to-end PiTerminalEnv test on a terminal_task (clean pass -> 1.0, malformed pass -> 0.92, fail -> 0.0)
    env = PiTerminalEnv()
    sample_term = _gen_ttl_cache_tasks()[0]
    assert len(env.tool_schemas(sample_term)) == 7
    assert env.max_turns_for(sample_term) == 10
    init_msgs = env.initial_messages(sample_term)
    assert init_msgs[0]["role"] == "system" and init_msgs[1]["role"] == "user"

    # Turn 0: fail immediately (no edits) -> reward 0.0
    t_fail = {**sample_term, "_episode_id": "smoke_fail"}
    env.initial_messages(t_fail)
    _, rew_f, done_f, info_f = await env.step_async(t_fail, "<|message_model|><|content_text|>Done.<|end_message|>", 0)
    env.cleanup("smoke_fail")
    assert done_f and (not info_f["is_correct"]) and rew_f == 0.0, (rew_f, info_f)

    # Clean pass -> reward 1.0
    t_clean = {**sample_term, "_episode_id": "smoke_clean"}
    env.initial_messages(t_clean)
    calls_turn0 = "".join(
        format_inkling_tool_call("write", {"path": p, "content": c})
        for p, c in sample_term["_gold_files"].items()
    )
    next_msgs, rew0, done0, _ = await env.step_async(t_clean, calls_turn0, 0)
    assert (not done0) and rew0 == 0.0 and next_msgs and len(next_msgs) == len(sample_term["_gold_files"])
    _, rew_c, done_c, info_c = await env.step_async(t_clean, "<|message_model|><|content_text|>All fixed.<|end_message|>", 1)
    env.cleanup("smoke_clean")
    assert done_c and info_c["is_correct"] and rew_c == 1.0 and info_c["malformed_json"] == 0, (rew_c, info_c)

    # Pass with one malformed tool call -> reward 0.92
    t_mal = {**sample_term, "_episode_id": "smoke_mal"}
    env.initial_messages(t_mal)
    bad_then_good = (
        format_inkling_tool_call("edit", {"path": "cachebox_a/cache.py", "edits": []})
        + "".join(
            format_inkling_tool_call("write", {"path": p, "content": c})
            for p, c in sample_term["_gold_files"].items()
        )
    )
    await env.step_async(t_mal, bad_then_good, 0)
    _, rew_m, done_m, info_m = await env.step_async(t_mal, "<|message_model|><|content_text|>Fixed.<|end_message|>", 1)
    env.cleanup("smoke_mal")
    assert done_m and info_m["is_correct"] and rew_m == 0.92 and info_m["malformed_json"] == 1, (rew_m, info_m)

    # 3. End-to-end PiTerminalEnv check on a real_swe task
    rswe_rows = load_real_swe_tasks(DEFAULT_SWE_DATA_DIR / "test_real_swe.jsonl")
    rswe_task = _sample_balanced_real_swe(rswe_rows, 1, "test")[0]
    rswe_task["_episode_id"] = "smoke_rswe"
    assert env.max_turns_for(rswe_task) == 14
    r_msgs = env.initial_messages(rswe_task)
    assert r_msgs[0]["role"] == "system" and "Repository:" in r_msgs[1]["content"]
    t0 = format_inkling_tool_call("ls", {}) + format_inkling_tool_call("bash", {"command": "git status --short"})
    r_next, _, r_done, r_info = await env.step_async(rswe_task, t0, 0)
    assert (not r_done) and r_next and len(r_next) == 2 and r_info["tool_calls_valid"] == 2, (r_next, r_info)
    rew_fin, info_fin = await env.finalize_async(rswe_task)
    env.cleanup("smoke_rswe")
    assert (not info_fin["is_correct"]) and rew_fin == 0.0, (rew_fin, info_fin)

    report["env_smoke"] = {
        "fail_reward": rew_f,
        "clean_pass_reward": rew_c,
        "malformed_pass_reward": rew_m,
        "real_swe_tools_valid": r_info["tool_calls_valid"],
        "real_swe_unpatched_passed": info_fin["is_correct"],
    }
    return report


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
async def _main_async(args: argparse.Namespace) -> None:
    if args.build:
        train_all, test_all = await build_and_verify_pi_datasets(
            out_dir=args.out_dir,
            swe_data_dir=args.swe_data_dir,
            max_concurrent=args.concurrency,
            verify_all=True,
        )
        from collections import Counter

        tr_arch = Counter(t["archetype"] for t in train_all)
        te_arch = Counter(t["archetype"] for t in test_all)
        print(f"[VERIFIED] Saved train={len(train_all)}, test={len(test_all)} to {args.out_dir}")
        print(f"  Train breakdown: {dict(sorted(tr_arch.items()))}")
        print(f"  Test  breakdown: {dict(sorted(te_arch.items()))}")
        print(
            f"  Overlap check: task_id=0, repo=0, scenario_key=0 "
            f"(train_repos={len({t['repo'] for t in train_all})}, test_repos={len({t['repo'] for t in test_all})})"
        )

    if args.smoke_test:
        res = await run_smoke_tests()
        print("[SMOKE TEST PASSED]", json.dumps(res, indent=2))


def main() -> None:
    p = argparse.ArgumentParser(description="Build, verify, and smoke-test the Pi CLI Terminal Agent RL environment.")
    p.add_argument("--build", action="store_true", help="Generate and 100% bwrap-verify train/test JSONLs.")
    p.add_argument("--smoke-test", action="store_true", help="Run comprehensive smoke test across all 7 pi tools & env.")
    p.add_argument("--out-dir", default=str(DEFAULT_PI_DATA_DIR))
    p.add_argument("--swe-data-dir", default=str(DEFAULT_SWE_DATA_DIR))
    p.add_argument("--concurrency", type=int, default=12)
    args = p.parse_args()
    if not args.build and not args.smoke_test:
        args.build = True
        args.smoke_test = True
    asyncio.run(_main_async(args))


if __name__ == "__main__":
    main()
