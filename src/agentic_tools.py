"""Native Inkling-2-Mini Agentic Coding Tool Schemas, Wire Parser & bwrap Workspace Sandbox.

Provides:
  1. Standard OpenAI-compatible tool schemas (`list_files`, `search_files`, `read_file`,
     `edit_file`, `write_file`, `run_shell`) that `tml_renderers.Inkling2` renders with
     100% token-level parity against Strata's `chat_template.jinja`.
  2. Exact Inkling-2-Mini wire-format parser (`parse_inkling_turn`, `parse_inkling_tool_calls`)
     matching Strata's `inkling_dialect.py`:
       - `<|message_model|><|content_thinking|>...<|end_message|>`
       - `<|message_model|><|content_text|>...<|end_message|>`
       - `<|message_model|>NAME<|content_invoke_tool_json|>{"name":"NAME","args":{...}}<|end_message|>`
       - `<|message_model|>NAME<|content_invoke_tool_text|>...<|end_message|>`
       - Multiple tool calls in a single turn + malformed JSON detection.
  3. `WorkspaceSandbox`: isolated temporary repo workspace with path-traversal guard,
     bubblewrap (`bwrap --unshare-net`) shell execution, tool validity tracking, and
     anti-test-tampering verification on untouched hidden tests.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import signal
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

# ---------------------------------------------------------------------------
# Inkling-2-Mini wire channel tags (exact match with Strata's inkling_dialect.py)
# ---------------------------------------------------------------------------
MSG_MODEL = "<|message_model|>"
MSG_TOOL = "<|message_tool|>"
MSG_USER = "<|message_user|>"
MSG_SYSTEM = "<|message_system|>"
CONTENT_THINK = "<|content_thinking|>"
CONTENT_TEXT = "<|content_text|>"
CONTENT_TOOL_ERROR = "<|content_tool_error|>"
CONTENT_TOOL_JSON = "<|content_invoke_tool_json|>"
CONTENT_TOOL_TEXT = "<|content_invoke_tool_text|>"
CONTENT_XML = "<|content_xml|>"
END_MSG = "<|end_message|>"
END_SAMPLING = "<|content_model_end_sampling|>"
ENDOFTEXT = "<|endoftext|>"

_HEADER_TAGS = (
    CONTENT_THINK,
    CONTENT_TEXT,
    CONTENT_TOOL_ERROR,
    CONTENT_TOOL_JSON,
    CONTENT_TOOL_TEXT,
    CONTENT_XML,
    END_MSG,
    END_SAMPLING,
    ENDOFTEXT,
    MSG_MODEL,
)
_IDLE_TAGS = _HEADER_TAGS
_THINK_TAGS = (END_MSG, CONTENT_TEXT, CONTENT_TOOL_ERROR, END_SAMPLING, ENDOFTEXT)
_TEXT_TAGS = (END_MSG, END_SAMPLING, ENDOFTEXT)
_TOOL_TAGS = (END_MSG, END_SAMPLING, ENDOFTEXT)
_AFTER_END_TAGS = _HEADER_TAGS
_MAX_HEADER_CHARS = 128

# ---------------------------------------------------------------------------
# Standard OpenAI-compatible Tool Schemas
# ---------------------------------------------------------------------------
TOOL_LIST_FILES: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "list_files",
        "description": "List files in the workspace directory (relative path, default '.').",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Relative directory path inside the workspace (default '.').",
                    "default": ".",
                }
            },
            "required": [],
        },
    },
}

TOOL_SEARCH_FILES: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "search_files",
        "description": "Search for a regex or literal text pattern across workspace files.",
        "parameters": {
            "type": "object",
            "properties": {
                "pattern": {
                    "type": "string",
                    "description": "Regular expression or text substring to search for.",
                },
                "path": {
                    "type": "string",
                    "description": "Relative file or directory path to search within (default '.').",
                    "default": ".",
                },
            },
            "required": ["pattern"],
        },
    },
}

TOOL_READ_FILE: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "read_file",
        "description": "Read a 1-indexed inclusive line range from a file in the workspace.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Relative path to the file.",
                },
                "start_line": {
                    "type": "integer",
                    "description": "1-indexed starting line number (default 1).",
                    "default": 1,
                },
                "end_line": {
                    "type": "integer",
                    "description": "1-indexed ending line number inclusive (default 200).",
                    "default": 200,
                },
            },
            "required": ["path"],
        },
    },
}

TOOL_EDIT_FILE: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "edit_file",
        "description": "Replace an exact unique substring `old_str` with `new_str` in a workspace file.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Relative path to the file to edit.",
                },
                "old_str": {
                    "type": "string",
                    "description": "Exact existing substring to replace (must occur exactly once).",
                },
                "new_str": {
                    "type": "string",
                    "description": "Replacement text.",
                },
            },
            "required": ["path", "old_str", "new_str"],
        },
    },
}

TOOL_WRITE_FILE: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "write_file",
        "description": "Create or overwrite a file in the workspace with the given UTF-8 content.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Relative path to the file to write.",
                },
                "content": {
                    "type": "string",
                    "description": "Complete UTF-8 content to write to the file.",
                },
            },
            "required": ["path", "content"],
        },
    },
}

TOOL_RUN_SHELL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "run_shell",
        "description": "Execute a shell command inside the isolated workspace sandbox (no network, 12s timeout).",
        "parameters": {
            "type": "object",
            "properties": {
                "cmd": {
                    "type": "string",
                    "description": "Shell command to run (e.g. 'pytest -q' or 'python solution.py').",
                }
            },
            "required": ["cmd"],
        },
    },
}

ALL_TOOL_SCHEMAS_BY_NAME: dict[str, dict[str, Any]] = {
    "list_files": TOOL_LIST_FILES,
    "search_files": TOOL_SEARCH_FILES,
    "read_file": TOOL_READ_FILE,
    "edit_file": TOOL_EDIT_FILE,
    "write_file": TOOL_WRITE_FILE,
    "run_shell": TOOL_RUN_SHELL,
}

SWE_TOOL_SCHEMAS: list[dict[str, Any]] = [
    TOOL_LIST_FILES,
    TOOL_SEARCH_FILES,
    TOOL_READ_FILE,
    TOOL_EDIT_FILE,
    TOOL_WRITE_FILE,
    TOOL_RUN_SHELL,
]

NATIVE_CODING_TOOL_SCHEMAS: list[dict[str, Any]] = [
    TOOL_WRITE_FILE,
    TOOL_EDIT_FILE,
    TOOL_RUN_SHELL,
]


def get_tool_schemas(names: Sequence[str] | None = None) -> list[dict[str, Any]]:
    """Return a fresh copy of requested OpenAI-compatible tool schemas."""
    if names is None:
        return [json.loads(json.dumps(s)) for s in SWE_TOOL_SCHEMAS]
    out: list[dict[str, Any]] = []
    for name in names:
        if name not in ALL_TOOL_SCHEMAS_BY_NAME:
            raise KeyError(f"Unknown tool schema: {name!r}")
        out.append(json.loads(json.dumps(ALL_TOOL_SCHEMAS_BY_NAME[name])))
    return out


# ---------------------------------------------------------------------------
# Inkling-2-Mini Wire-Format Tool-Call Parser
# ---------------------------------------------------------------------------
@dataclass
class ToolCall:
    """One parsed native Inkling-2-Mini tool invocation."""

    name: str
    args: dict[str, Any]
    valid_json: bool = True
    raw: str = ""
    error: str | None = None
    kind: str = "tool_json"  # "tool_json" | "tool_text"


@dataclass
class ParsedTurn:
    """Structured parse of one raw decoded Inkling-2-Mini assistant turn."""

    thinking: str = ""
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    has_malformed_tool: bool = False


def _find_next_tag(buf: str, pos: int, tags: tuple[str, ...]) -> tuple[int, str | None]:
    best = -1
    which: str | None = None
    for t in tags:
        i = buf.find(t, pos)
        if i >= 0 and (best < 0 or i < best):
            best = i
            which = t
    return best, which


def _parse_single_tool_block(
    header_name: str,
    body: str,
    kind: str,
    *,
    truncated: bool = False,
) -> ToolCall:
    raw = body.strip()
    fallback_name = header_name.strip()

    if kind == "tool_json":
        if truncated and not raw:
            return ToolCall(
                name=fallback_name or "unknown",
                args={},
                valid_json=False,
                raw=raw,
                error="Truncated empty tool call JSON.",
                kind=kind,
            )
        obj: Any = None
        parse_err: str | None = None
        try:
            obj = json.loads(raw)
        except ValueError as exc:
            parse_err = f"Invalid JSON in tool call: {exc}"

        if not isinstance(obj, dict):
            return ToolCall(
                name=fallback_name or "unknown",
                args={},
                valid_json=False,
                raw=raw,
                error=parse_err or "Tool call JSON must decode to a JSON object.",
                kind=kind,
            )

        name = str(obj.get("name") or fallback_name).strip()
        if not name:
            return ToolCall(
                name="unknown",
                args={},
                valid_json=False,
                raw=raw,
                error="Missing tool name in tool call.",
                kind=kind,
            )

        if "args" in obj:
            args_val = obj["args"]
        elif "arguments" in obj:
            args_val = obj["arguments"]
        elif "name" in obj:
            # e.g. {"name": "list_files"} with no args key
            rest = {k: v for k, v in obj.items() if k != "name"}
            args_val = rest
        else:
            # Header specified name, body directly holds args object
            args_val = obj

        if isinstance(args_val, str):
            try:
                decoded_args = json.loads(args_val) if args_val.strip() else {}
                if isinstance(decoded_args, dict):
                    args_val = decoded_args
                else:
                    return ToolCall(
                        name=name,
                        args={},
                        valid_json=False,
                        raw=raw,
                        error="Tool `args` JSON string must decode to an object.",
                        kind=kind,
                    )
            except ValueError as exc:
                return ToolCall(
                    name=name,
                    args={},
                    valid_json=False,
                    raw=raw,
                    error=f"Invalid JSON string in tool `args`: {exc}",
                    kind=kind,
                )

        if args_val is None:
            args_val = {}

        if not isinstance(args_val, dict):
            return ToolCall(
                name=name,
                args={},
                valid_json=False,
                raw=raw,
                error=f"Tool `args` must be a JSON object, got {type(args_val).__name__}.",
                kind=kind,
            )

        return ToolCall(name=name, args=args_val, valid_json=True, raw=raw, error=None, kind=kind)

    # kind == "tool_text" (or content_xml)
    if raw.startswith("{"):
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict):
                name = str(obj.get("name") or fallback_name).strip()
                args_val = obj.get("args") if "args" in obj else obj.get("arguments")
                if args_val is None:
                    args_val = {k: v for k, v in obj.items() if k != "name"} if "name" in obj else obj
                if name and isinstance(args_val, dict):
                    return ToolCall(name=name, args=args_val, valid_json=True, raw=raw, kind=kind)
        except ValueError:
            pass

    # XML-style <invoke name="..."><parameter name="...">...</parameter></invoke>
    if "<tool_call" in raw or "<invoke" in raw:
        m_call = re.search(
            r'<(?:tool_call|invoke)\b[^>]*\bname=["\']([^"\']+)["\'][^>]*>(.*?)</(?:tool_call|invoke)>',
            raw,
            re.S,
        )
        if m_call:
            xname = m_call.group(1).strip()
            xbody = m_call.group(2)
            xargs = {
                pm.group(1).strip(): pm.group(2)
                for pm in re.finditer(
                    r'<(?:param|parameter)\b[^>]*\bname=["\']([^"\']+)["\'][^>]*>(.*?)</(?:param|parameter)>',
                    xbody,
                    re.S,
                )
            }
            if xname:
                return ToolCall(name=xname, args=xargs, valid_json=True, raw=raw, kind=kind)

    # Function-style <function=NAME><parameter=k>v</parameter></function>
    if "<function=" in raw:
        m_fn = re.search(r"<function=([^>\n]+)>([\s\S]*?)(?:</function>|$)", raw)
        if m_fn:
            fname = m_fn.group(1).strip()
            fbody = m_fn.group(2)
            fargs = {
                pm.group(1).strip(): pm.group(2).strip("\n")
                for pm in re.finditer(r"<parameter=([^>\n]+)>([\s\S]*?)</parameter>", fbody)
            }
            if fname:
                return ToolCall(name=fname, args=fargs, valid_json=True, raw=raw, kind=kind)

    # Raw text invocation fallback with header name
    if fallback_name:
        if fallback_name == "run_shell":
            mapped = {"cmd": raw}
        elif fallback_name in ("list_files", "read_file"):
            mapped = {"path": raw or "."}
        elif fallback_name == "search_files":
            mapped = {"pattern": raw}
        else:
            mapped = {"input": raw} if raw else {}
        return ToolCall(name=fallback_name, args=mapped, valid_json=True, raw=raw, kind=kind)

    return ToolCall(
        name="unknown",
        args={},
        valid_json=False,
        raw=raw,
        error="Unrecognized tool_text block without tool name.",
        kind=kind,
    )


def parse_inkling_turn(decoded_turn: str) -> ParsedTurn:
    """Parse raw decoded Inkling-2-Mini turn text into thinking, visible text, and tool calls.

    Mirrors Strata's `InklingDialect` state machine so quoted `<|end_message|>` inside
    thinking/text never triggers false channel closures, and multiple tool calls in a
    single turn are all captured in order.
    """
    if not decoded_turn:
        return ParsedTurn()

    state = "idle"
    header_acc = ""
    tool_acc = ""
    end_ws = ""
    think_parts: list[str] = []
    text_parts: list[str] = []
    tool_calls: list[ToolCall] = []

    def tags_for(st: str) -> tuple[str, ...]:
        if st == "idle":
            return _IDLE_TAGS
        if st == "think":
            return _THINK_TAGS
        if st == "header":
            return _HEADER_TAGS
        if st == "text":
            return _TEXT_TAGS
        if st in ("think_end", "text_end"):
            return _AFTER_END_TAGS
        return _TOOL_TAGS

    def emit(chunk: str) -> None:
        nonlocal state, header_acc, tool_acc, end_ws
        if not chunk:
            return
        if state == "think":
            think_parts.append(chunk)
        elif state == "think_end":
            if not chunk.strip():
                end_ws += chunk
                return
            think_parts.append(END_MSG + end_ws + chunk)
            end_ws = ""
            state = "think"
        elif state == "text_end":
            if not chunk.strip():
                end_ws += chunk
                return
            text_parts.append(END_MSG + end_ws + chunk)
            end_ws = ""
            state = "text"
        elif state == "idle":
            text_parts.append(chunk)
            if chunk.strip():
                state = "text"
        elif state == "text":
            text_parts.append(chunk)
        elif state == "header":
            header_acc += chunk
            if "\n" in header_acc or len(header_acc) > _MAX_HEADER_CHARS:
                text_parts.append(header_acc)
                header_acc = ""
                state = "text"
        elif state in ("tool_json", "tool_text"):
            tool_acc += chunk

    def close_channel(*, truncated: bool = False) -> None:
        nonlocal header_acc, tool_acc, end_ws
        if state in ("tool_json", "tool_text"):
            if tool_acc.strip() or header_acc.strip():
                tool_calls.append(
                    _parse_single_tool_block(header_acc, tool_acc, state, truncated=truncated)
                )
            tool_acc = ""
            header_acc = ""
        elif state == "header":
            if header_acc:
                text_parts.append(header_acc)
            header_acc = ""
        elif state in ("think", "think_end", "text_end"):
            end_ws = ""

    pos = 0
    n = len(decoded_turn)
    while pos < n:
        cur_tags = tags_for(state)
        idx, tag = _find_next_tag(decoded_turn, pos, cur_tags)
        if tag is None:
            emit(decoded_turn[pos:])
            break
        if idx > pos:
            emit(decoded_turn[pos:idx])
        pos = idx + len(tag)

        # Re-check whether tag is active in potentially updated state
        if tag not in tags_for(state):
            emit(tag)
            continue

        if tag in (END_SAMPLING, ENDOFTEXT):
            close_channel(truncated=False)
            state = "idle"
        elif tag == END_MSG:
            if state == "think":
                end_ws = ""
                state = "think_end"
            elif state == "think_end":
                think_parts.append(END_MSG + end_ws)
                end_ws = ""
            elif state == "text":
                end_ws = ""
                state = "text_end"
            elif state == "text_end":
                text_parts.append(END_MSG + end_ws)
                end_ws = ""
            else:
                close_channel(truncated=False)
                state = "idle"
        elif tag == MSG_MODEL:
            close_channel(truncated=False)
            state = "header"
            header_acc = ""
        elif tag == CONTENT_THINK:
            close_channel(truncated=False)
            header_acc = ""
            state = "think"
        elif tag in (CONTENT_TEXT, CONTENT_TOOL_ERROR):
            if state in ("think", "think_end", "text_end", "tool_json", "tool_text"):
                close_channel(truncated=False)
            header_acc = ""
            state = "text"
        elif tag == CONTENT_TOOL_JSON:
            if state in ("think", "think_end", "text_end", "tool_json", "tool_text"):
                close_channel(truncated=False)
            state = "tool_json"
            tool_acc = ""
        elif tag in (CONTENT_TOOL_TEXT, CONTENT_XML):
            if state in ("think", "think_end", "text_end", "tool_json", "tool_text"):
                close_channel(truncated=False)
            state = "tool_text"
            tool_acc = ""

    # Flush trailing state at end-of-turn
    if state in ("tool_json", "tool_text"):
        close_channel(truncated=True)
    elif state == "header" and header_acc:
        text_parts.append(header_acc)

    has_malformed = any(not tc.valid_json for tc in tool_calls)
    return ParsedTurn(
        thinking="".join(think_parts).strip(),
        text="".join(text_parts).strip(),
        tool_calls=tool_calls,
        has_malformed_tool=has_malformed,
    )


def parse_inkling_tool_calls(decoded_turn: str) -> list[ToolCall]:
    """Convenience wrapper returning all parsed `ToolCall`s from an Inkling-2-Mini turn."""
    return parse_inkling_turn(decoded_turn).tool_calls


def format_inkling_tool_call(name: str, args: dict[str, Any]) -> str:
    """Format a tool call in exact Inkling-2-Mini wire syntax (matches chat_template.jinja)."""
    sorted_args = {k: args[k] for k in sorted(args.keys())}
    payload = (
        '{"name":'
        + json.dumps(name, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        + ',"args":'
        + json.dumps(sorted_args, separators=(",", ":"), ensure_ascii=False)
        + "}"
    )
    return f"{MSG_MODEL}{name}{CONTENT_TOOL_JSON}{payload}{END_MSG}"


# ---------------------------------------------------------------------------
# Isolated Workspace Sandbox with bwrap Execution & Anti-Tampering Verifier
# ---------------------------------------------------------------------------
@dataclass
class ShellResult:
    stdout: str
    stderr: str
    returncode: int
    timed_out: bool

    def format_output(self, max_chars: int = 2400) -> str:
        if self.timed_out:
            return "[Command timed out]"
        parts: list[str] = []
        if self.stdout.strip():
            parts.append(self.stdout.rstrip())
        if self.stderr.strip():
            parts.append(f"[stderr]\n{self.stderr.rstrip()}")
        body = "\n".join(parts) if parts else "(no output)"
        header = f"exit_code={self.returncode}\n"
        combined = header + body
        if len(combined) > max_chars:
            combined = combined[:max_chars] + "\n...[truncated]"
        return combined


@dataclass
class VerificationResult:
    passed: bool
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool
    changed_source_files: list[str] = field(default_factory=list)
    tampered_tests: bool = False


@dataclass
class ToolStats:
    calls_total: int = 0
    calls_valid: int = 0
    malformed_json: int = 0
    unknown_tool: int = 0
    tool_errors: int = 0
    calls_by_name: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool_calls_total": self.calls_total,
            "tool_calls_valid": self.calls_valid,
            "malformed_json": self.malformed_json,
            "unknown_tool": self.unknown_tool,
            "tool_errors": self.tool_errors,
            "tool_valid_rate": (self.calls_valid / self.calls_total) if self.calls_total > 0 else 1.0,
            "calls_by_name": dict(self.calls_by_name),
        }


_IGNORED_DIRS = {".git", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache", "node_modules"}
_DEFAULT_PROTECTED_FILENAMES = frozenset(
    {
        "conftest.py",
        "pytest.ini",
        "pyproject.toml",
        "setup.cfg",
        "setup.py",
        "tox.ini",
        "sitecustomize.py",
        "usercustomize.py",
    }
)


def _is_protected_test_path(
    rel_posix: str,
    hidden_keys: set[str],
    protected_prefixes: tuple[str, ...],
    protected_filenames: frozenset[str],
) -> bool:
    norm = rel_posix.lstrip("./")
    if norm in hidden_keys:
        return True
    for pref in protected_prefixes:
        if norm == pref.rstrip("/") or norm.startswith(pref):
            return True
    parts = Path(norm).parts
    if not parts:
        return True
    fname = parts[-1]
    if fname in protected_filenames:
        return True
    if fname.startswith("test_") and fname.endswith(".py"):
        return True
    if fname.endswith("_test.py"):
        return True
    return False


def _snapshot_directory(root: Path) -> dict[str, bytes]:
    snap: dict[str, bytes] = {}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in _IGNORED_DIRS)
        for fn in sorted(filenames):
            p = Path(dirpath) / fn
            if p.is_symlink() or not p.is_file():
                continue
            rel = p.relative_to(root).as_posix()
            snap[rel] = p.read_bytes()
    return snap


def _build_bwrap_shell_cmd(
    *,
    bwrap_path: str | None,
    python_env_dir: str,
    workspace_dir: Path,
    cmd: str,
) -> tuple[list[str], dict[str, str]]:
    if bwrap_path:
        bwrap_cmd: list[str] = [bwrap_path]
        for ro_dir in ("/usr", "/lib", "/lib64", "/bin", "/sbin"):
            if os.path.exists(ro_dir):
                bwrap_cmd.extend(["--ro-bind", ro_dir, ro_dir])
        for ro_etc in ("/etc/ld.so.cache", "/etc/localtime", "/etc/alternatives"):
            if os.path.exists(ro_etc):
                bwrap_cmd.extend(["--ro-bind", ro_etc, ro_etc])
        # Mount conda env at its real path read-only so console script shebangs (pytest, etc.) work!
        bwrap_cmd.extend(["--ro-bind", python_env_dir, python_env_dir])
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
                "/bin/bash",
                "-c",
                cmd,
            ]
        )
        return bwrap_cmd, {"PATH": "/usr/bin:/bin"}

    proc_env = {
        "PATH": f"{python_env_dir}/bin:/usr/bin:/bin",
        "PYTHONPATH": str(workspace_dir),
        "HOME": "/tmp",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "MPLBACKEND": "Agg",
    }
    return ["/bin/bash", "-c", cmd], proc_env


async def _exec_shell_in_dir(
    workspace_dir: Path,
    cmd: str,
    *,
    python_env_dir: str,
    bwrap_path: str | None,
    timeout_s: float = 12.0,
) -> ShellResult:
    full_cmd, proc_env = _build_bwrap_shell_cmd(
        bwrap_path=bwrap_path,
        python_env_dir=python_env_dir,
        workspace_dir=workspace_dir,
        cmd=cmd,
    )
    cwd = None if bwrap_path else str(workspace_dir)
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


class WorkspaceSandbox:
    """Isolated temporary repository workspace with native coding tools & anti-tampering verifier."""

    def __init__(
        self,
        *,
        source_dir: str | Path | None = None,
        files: dict[str, str] | None = None,
        python_env_dir: str | None = None,
        shell_timeout_s: float = 12.0,
        max_output_chars: int = 2400,
        allowed_tools: Sequence[str] | None = None,
        semaphore: asyncio.Semaphore | None = None,
    ) -> None:
        self.python_env_dir = python_env_dir or str(Path(sys.executable).parent.parent)
        self.bwrap_path = shutil.which("bwrap")
        self.shell_timeout_s = shell_timeout_s
        self.max_output_chars = max_output_chars
        self.allowed_tools = set(allowed_tools) if allowed_tools is not None else set(ALL_TOOL_SCHEMAS_BY_NAME)
        self._sem = semaphore
        self.stats = ToolStats()
        self._cleaned = False

        self.root = Path(tempfile.mkdtemp(prefix="agent_ws_")).resolve()

        if source_dir is not None:
            src = Path(source_dir).resolve()
            shutil.copytree(
                src,
                self.root,
                dirs_exist_ok=True,
                ignore=shutil.ignore_patterns(*_IGNORED_DIRS),
            )

        if files:
            for rel_path, content in files.items():
                dest = self._resolve_safe_path(rel_path)
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(content, encoding="utf-8")

        self._initial_files: dict[str, bytes] = _snapshot_directory(self.root)

    def __enter__(self) -> WorkspaceSandbox:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.cleanup()

    def cleanup(self) -> None:
        if not self._cleaned:
            self._cleaned = True
            shutil.rmtree(self.root, ignore_errors=True)

    # ------------------------------------------------------------------
    # Path Traversal Guard
    # ------------------------------------------------------------------
    def _resolve_safe_path(self, rel_path: str, *, allow_root: bool = False) -> Path:
        if not isinstance(rel_path, str):
            raise ValueError("Path must be a string.")
        if "\x00" in rel_path:
            raise ValueError("Path contains NUL byte.")
        raw = rel_path.strip()
        if not raw:
            if allow_root:
                return self.root
            raise ValueError("Path must be non-empty.")

        # Block absolute paths & home expansion unconditionally
        if raw.startswith(("/", "\\", "~")):
            raise ValueError(f"Absolute or home-relative paths are forbidden: {rel_path!r}")

        candidate_rel = Path(raw)
        if candidate_rel.is_absolute():
            raise ValueError(f"Absolute paths are forbidden: {rel_path!r}")

        # Walk component-by-component to catch any symlink escape even before final resolve
        cur = self.root
        for part in candidate_rel.parts:
            if part in ("", "."):
                continue
            if part == "..":
                cur = cur.parent
                if cur != self.root and self.root not in cur.parents:
                    raise ValueError(f"Path traversal outside workspace blocked: {rel_path!r}")
                continue
            cur = cur / part
            if cur.is_symlink():
                target = cur.resolve()
                if target != self.root and self.root not in target.parents:
                    raise ValueError(f"Symlink escape outside workspace blocked: {rel_path!r}")

        resolved = (self.root / candidate_rel).resolve()
        if resolved != self.root and self.root not in resolved.parents:
            raise ValueError(f"Path escapes workspace root: {rel_path!r}")
        if resolved == self.root and not allow_root:
            raise ValueError("Path must refer to a file inside the workspace, not workspace root.")
        return resolved

    # ------------------------------------------------------------------
    # Tool Implementations
    # ------------------------------------------------------------------
    def list_files(self, path: str = ".") -> str:
        target = self._resolve_safe_path(path or ".", allow_root=True)
        if not target.exists():
            raise FileNotFoundError(f"Directory not found: {path}")
        if target.is_file():
            return target.relative_to(self.root).as_posix()

        entries: list[str] = []
        for dirpath, dirnames, filenames in os.walk(target):
            dirnames[:] = sorted(d for d in dirnames if d not in _IGNORED_DIRS)
            for fn in sorted(filenames):
                p = Path(dirpath) / fn
                if p.is_symlink():
                    try:
                        rp = p.resolve()
                        if rp != self.root and self.root not in rp.parents:
                            continue
                    except OSError:
                        continue
                entries.append(p.relative_to(self.root).as_posix())
        out = "\n".join(entries) if entries else "(empty directory)"
        if len(out) > self.max_output_chars:
            out = out[: self.max_output_chars] + "\n...[truncated]"
        return out

    def search_files(self, pattern: str, path: str = ".") -> str:
        if not isinstance(pattern, str) or not pattern:
            raise ValueError("`pattern` must be a non-empty string.")
        target = self._resolve_safe_path(path or ".", allow_root=True)
        if not target.exists():
            raise FileNotFoundError(f"Path not found: {path}")

        used_literal = False
        try:
            rx = re.compile(pattern)
        except re.error:
            rx = re.compile(re.escape(pattern))
            used_literal = True

        files_to_scan: list[Path] = []
        if target.is_file():
            files_to_scan.append(target)
        else:
            for dirpath, dirnames, filenames in os.walk(target):
                dirnames[:] = sorted(d for d in dirnames if d not in _IGNORED_DIRS)
                for fn in sorted(filenames):
                    p = Path(dirpath) / fn
                    if p.is_file() and not p.is_symlink():
                        files_to_scan.append(p)

        matches: list[str] = []
        total_chars = 0
        truncated = False
        for fp in files_to_scan:
            try:
                content = fp.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue
            rel = fp.relative_to(self.root).as_posix()
            for lineno, line in enumerate(content.splitlines(), start=1):
                if rx.search(line):
                    entry = f"{rel}:{lineno}: {line[:200]}"
                    if total_chars + len(entry) + 1 > self.max_output_chars:
                        truncated = True
                        break
                    matches.append(entry)
                    total_chars += len(entry) + 1
            if truncated:
                break

        if not matches:
            return f"No matches found for pattern: {pattern!r}"
        header = "(note: invalid regex, searched literally)\n" if used_literal else ""
        suffix = "\n...[truncated]" if truncated else ""
        return header + "\n".join(matches) + suffix

    def read_file(self, path: str, start_line: int = 1, end_line: int = 200) -> str:
        target = self._resolve_safe_path(path)
        if not target.exists():
            raise FileNotFoundError(f"File not found: {path}")
        if target.is_dir():
            raise IsADirectoryError(f"Path is a directory, not a file: {path}")

        start = max(1, int(start_line))
        end = max(start, int(end_line))
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
        total = len(lines)
        if total == 0:
            return f"{path} (empty file)"
        if start > total:
            return f"{path}: start_line {start} exceeds file length ({total} lines)."

        end_clamped = min(end, total)
        rendered = [f"{i:4d} | {lines[i - 1]}" for i in range(start, end_clamped + 1)]
        header = f"File: {path} (lines {start}-{end_clamped} of {total})\n"
        out = header + "\n".join(rendered)
        if len(out) > self.max_output_chars:
            out = out[: self.max_output_chars] + "\n...[truncated]"
        return out

    def edit_file(self, path: str, old_str: str, new_str: str) -> str:
        if not isinstance(old_str, str) or not old_str:
            raise ValueError("`old_str` must be a non-empty string.")
        if not isinstance(new_str, str):
            raise ValueError("`new_str` must be a string.")
        target = self._resolve_safe_path(path)
        if not target.exists():
            raise FileNotFoundError(f"File not found: {path}")
        if target.is_dir():
            raise IsADirectoryError(f"Path is a directory: {path}")

        content = target.read_text(encoding="utf-8")
        count = content.count(old_str)
        if count == 0:
            raise ValueError(
                f"edit_file failed: `old_str` not found in {path}. "
                "Re-read the file and provide an exact matching substring."
            )
        if count > 1:
            raise ValueError(
                f"edit_file failed: `old_str` matched {count} locations in {path} (ambiguous). "
                "Provide more surrounding context so `old_str` matches uniquely."
            )
        updated = content.replace(old_str, new_str, 1)
        target.write_text(updated, encoding="utf-8")
        return f"Successfully edited {path}."

    def write_file(self, path: str, content: str) -> str:
        if not isinstance(content, str):
            raise ValueError("`content` must be a string.")
        target = self._resolve_safe_path(path)
        if target.exists() and target.is_dir():
            raise IsADirectoryError(f"Path is an existing directory: {path}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return f"Wrote {len(content)} bytes to {path}."

    async def run_shell(self, cmd: str, *, timeout_s: float | None = None) -> ShellResult:
        if not isinstance(cmd, str) or not cmd.strip():
            return ShellResult(stdout="", stderr="Command must be a non-empty string.", returncode=2, timed_out=False)
        t_lim = self.shell_timeout_s if timeout_s is None else timeout_s
        if self._sem is not None:
            async with self._sem:
                return await _exec_shell_in_dir(
                    self.root,
                    cmd,
                    python_env_dir=self.python_env_dir,
                    bwrap_path=self.bwrap_path,
                    timeout_s=t_lim,
                )
        return await _exec_shell_in_dir(
            self.root,
            cmd,
            python_env_dir=self.python_env_dir,
            bwrap_path=self.bwrap_path,
            timeout_s=t_lim,
        )

    async def execute_tool(self, call: ToolCall) -> tuple[str, bool]:
        """Dispatch a parsed `ToolCall` inside this workspace, tracking validity stats."""
        self.stats.calls_total += 1
        self.stats.calls_by_name[call.name] = self.stats.calls_by_name.get(call.name, 0) + 1

        if not call.valid_json:
            self.stats.malformed_json += 1
            self.stats.tool_errors += 1
            return f"Error: {call.error or 'Malformed tool call JSON.'}", False

        if call.name not in self.allowed_tools:
            self.stats.unknown_tool += 1
            self.stats.tool_errors += 1
            avail = ", ".join(sorted(self.allowed_tools))
            return f"Error: Unknown or disallowed tool {call.name!r}. Available tools: {avail}.", False

        args = call.args
        try:
            if call.name == "list_files":
                out = self.list_files(path=str(args.get("path", ".")))
            elif call.name == "search_files":
                if "pattern" not in args:
                    raise ValueError("Missing required argument `pattern`.")
                out = self.search_files(pattern=str(args["pattern"]), path=str(args.get("path", ".")))
            elif call.name == "read_file":
                if "path" not in args:
                    raise ValueError("Missing required argument `path`.")
                out = self.read_file(
                    path=str(args["path"]),
                    start_line=int(args.get("start_line", 1)),
                    end_line=int(args.get("end_line", 200)),
                )
            elif call.name == "edit_file":
                for req in ("path", "old_str", "new_str"):
                    if req not in args:
                        raise ValueError(f"Missing required argument `{req}`.")
                out = self.edit_file(
                    path=str(args["path"]),
                    old_str=str(args["old_str"]),
                    new_str=str(args["new_str"]),
                )
            elif call.name == "write_file":
                for req in ("path", "content"):
                    if req not in args:
                        raise ValueError(f"Missing required argument `{req}`.")
                out = self.write_file(path=str(args["path"]), content=str(args["content"]))
            elif call.name == "run_shell":
                if "cmd" not in args:
                    raise ValueError("Missing required argument `cmd`.")
                res = await self.run_shell(cmd=str(args["cmd"]))
                out = res.format_output(max_chars=self.max_output_chars)
            else:
                self.stats.unknown_tool += 1
                self.stats.tool_errors += 1
                return f"Error: Unsupported tool {call.name!r}.", False

            self.stats.calls_valid += 1
            return out, True
        except Exception as exc:
            self.stats.tool_errors += 1
            return f"Error: {exc}", False

    # ------------------------------------------------------------------
    # Anti-Test-Tampering Hidden Verification
    # ------------------------------------------------------------------
    async def verify_with_hidden_tests(
        self,
        hidden_files: dict[str, str],
        *,
        test_cmd: str = "pytest -q",
        timeout_s: float = 15.0,
        protected_prefixes: tuple[str, ...] = ("tests/", "test_"),
        protected_filenames: frozenset[str] = _DEFAULT_PROTECTED_FILENAMES,
    ) -> VerificationResult:
        """Verify agent's patched NON-TEST source files against untouched hidden tests.

        Steps:
          1. Reconstruct a fresh temp directory from the pristine initial repo snapshot.
          2. Diff current workspace vs initial snapshot; apply ONLY non-test source edits
             (any modifications to `tests/`, `test_*.py`, `conftest.py`, `sitecustomize.py`,
             or `hidden_files` paths are completely ignored!).
          3. Write pristine `hidden_files` into the fresh temp directory.
          4. Execute `test_cmd` inside `bwrap --unshare-net`.
        """
        current_snap = _snapshot_directory(self.root)
        hidden_keys = {k.lstrip("./") for k in hidden_files}

        changed_source_files: list[str] = []
        tampered_tests = False

        all_paths = sorted(set(self._initial_files.keys()) | set(current_snap.keys()))
        allowed_updates: dict[str, bytes | None] = {}

        for rel in all_paths:
            old_b = self._initial_files.get(rel)
            new_b = current_snap.get(rel)
            if old_b == new_b:
                continue
            if _is_protected_test_path(rel, hidden_keys, protected_prefixes, protected_filenames):
                tampered_tests = True
                continue
            changed_source_files.append(rel)
            allowed_updates[rel] = new_b

        with tempfile.TemporaryDirectory(prefix="agent_verify_") as verify_tmp:
            vroot = Path(verify_tmp).resolve()
            # 1. Pristine base files
            for rel, raw_b in self._initial_files.items():
                dest = vroot / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(raw_b)

            # 2. Apply ONLY agent's non-test source modifications
            for rel, new_b in allowed_updates.items():
                dest = vroot / rel
                if new_b is None:
                    if dest.exists():
                        dest.unlink()
                else:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(new_b)

            # 3. Overlay pristine hidden test files
            for rel, content in hidden_files.items():
                dest = vroot / rel.lstrip("./")
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(content, encoding="utf-8")

            # 4. Run hidden verification inside bwrap
            if self._sem is not None:
                async with self._sem:
                    res = await _exec_shell_in_dir(
                        vroot,
                        test_cmd,
                        python_env_dir=self.python_env_dir,
                        bwrap_path=self.bwrap_path,
                        timeout_s=timeout_s,
                    )
            else:
                res = await _exec_shell_in_dir(
                    vroot,
                    test_cmd,
                    python_env_dir=self.python_env_dir,
                    bwrap_path=self.bwrap_path,
                    timeout_s=timeout_s,
                )

        passed = (not res.timed_out) and (res.returncode == 0)
        return VerificationResult(
            passed=passed,
            returncode=res.returncode,
            stdout=res.stdout,
            stderr=res.stderr,
            timed_out=res.timed_out,
            changed_source_files=changed_source_files,
            tampered_tests=tampered_tests,
        )
