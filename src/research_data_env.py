"""Personal Research & Data-Analysis Specialist RL Environment (`ResearchDataEnv`) & Dataset Factory.

Provides:
  1. Native OpenAI-compatible tool schemas (`RESEARCH_DATA_TOOL_SCHEMAS`):
       - `list_files`, `read_file`, `run_python`, `run_sql`, `write_file`, `run_shell`
  2. `ResearchWorkspaceSandbox`: isolated workspace sandbox extending `WorkspaceSandbox`
     with `bwrap --unshare-net --unshare-pid` execution, conda `dl` + user site-packages
     read-only mounting, pre-seeded Matplotlib fontlist cache (`MPLBACKEND=Agg`), DuckDB
     + SQLite offline SQL runner, and path-traversal protection.
  3. 5 deterministic, verifiable Research & Data-Analysis task families with STRICT 0%
     train/test overlap in seeds, domain themes, table/column naming schemes, entity IDs,
     and document IDs:
       - Family 1 (`sql_analytics`): Multi-table messy SQL / DuckDB / Pandas analytics
       - Family 2 (`stats_modeling`): Statistical hypothesis testing, OLS & anomaly analysis
       - Family 3 (`etl_pipeline`): Data cleaning, ETL & strict JSON-Schema report pipeline
       - Family 4 (`viz_codegen`): Reproducible Matplotlib chart + summary script generation
       - Family 5 (`research_synthesis`): Multi-document research synthesis & fact-checking
  4. `ResearchDataEnv`: full async `AgentEnv` protocol (`tool_schemas`, `max_turns_for`,
     `initial_messages`, `step_async`, `step`, `finalize_async`, `cleanup`,
     `load_research_data_tasks`).
  5. CLI (`--build`, `--self-test`) to build 360 train + 48 test tasks and verify 100%
     reference pass rate, 100% empty/wrong fail rate, and 0% train/test overlap inside `bwrap`.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import io
import json
import math
import os
import random
import re
import shutil
import signal
import site
import sqlite3
import sys
import tempfile
import textwrap
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Sequence

import jsonschema
import matplotlib
import matplotlib.image as mpimg
import numpy as np
import pandas as pd
from scipy import stats as sp_stats
import statsmodels.api as sm

from agentic_tools import (
    TOOL_LIST_FILES,
    TOOL_READ_FILE,
    TOOL_WRITE_FILE,
    ShellResult,
    ToolCall,
    WorkspaceSandbox,
    _IGNORED_DIRS,
    _snapshot_directory,
    format_inkling_tool_call,
    parse_inkling_turn,
)

# ---------------------------------------------------------------------------
# Constants & Native Tool Schemas
# ---------------------------------------------------------------------------
DEFAULT_DATA_DIR = Path("/home/jimmy/Documents/Github/tinker-math-rl/data/research_data")
DEFAULT_TRAIN_PATH = DEFAULT_DATA_DIR / "train_research_data.jsonl"
DEFAULT_TEST_PATH = DEFAULT_DATA_DIR / "test_research_data.jsonl"

TASK_FAMILIES: tuple[str, ...] = (
    "sql_analytics",
    "stats_modeling",
    "etl_pipeline",
    "viz_codegen",
    "research_synthesis",
)

TOOL_RUN_PYTHON: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "run_python",
        "description": (
            "Execute a Python snippet inside the isolated workspace sandbox "
            "(no network, 15s timeout, MPLBACKEND=Agg). Available libraries include "
            "pandas, numpy, scipy, statsmodels, sklearn, duckdb, sqlite3, matplotlib, jsonschema."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": "Python source code to execute in the workspace directory.",
                }
            },
            "required": ["code"],
        },
    },
}

TOOL_RUN_SQL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "run_sql",
        "description": (
            "Execute a SQL query via DuckDB (can directly query .csv, .jsonl, .parquet files "
            "and auto-registered tables from workspace .sqlite/.db files) or SQLite (when "
            "db_path points to a .sqlite/.db file). No network, 12s timeout, capped at 60 rows / 2800 chars."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "SQL query to execute.",
                },
                "db_path": {
                    "type": "string",
                    "description": (
                        "Optional relative path to a .sqlite/.db or .duckdb file inside the workspace. "
                        "Leave empty to use in-memory DuckDB with auto-registered SQLite tables."
                    ),
                    "default": "",
                },
            },
            "required": ["query"],
        },
    },
}

TOOL_RUN_SHELL_RD: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "run_shell",
        "description": "Execute a shell command inside the isolated workspace sandbox (no network, 15s timeout).",
        "parameters": {
            "type": "object",
            "properties": {
                "cmd": {
                    "type": "string",
                    "description": "Shell command to run inside /workspace (e.g. 'python make_chart.py').",
                }
            },
            "required": ["cmd"],
        },
    },
}

RESEARCH_DATA_TOOL_SCHEMAS: list[dict[str, Any]] = [
    TOOL_LIST_FILES,
    TOOL_READ_FILE,
    TOOL_RUN_PYTHON,
    TOOL_RUN_SQL,
    TOOL_WRITE_FILE,
    TOOL_RUN_SHELL_RD,
]

RESEARCH_ALLOWED_TOOLS: frozenset[str] = frozenset(
    {"list_files", "read_file", "run_python", "run_sql", "write_file", "run_shell"}
)


# ---------------------------------------------------------------------------
# Embedded Offline SQL Runner (Executed inside bwrap for `run_sql`)
# ---------------------------------------------------------------------------
_SQL_RUNNER_PY = r'''
import json
import os
import sqlite3
import sys
from pathlib import Path

MAX_ROWS = 60
MAX_CHARS = 2800


def _split_sql_statements(sql: str) -> list[str]:
    stmts: list[str] = []
    buf: list[str] = []
    in_single = False
    in_double = False
    i = 0
    n = len(sql)
    while i < n:
        ch = sql[i]
        if ch == "'" and not in_double:
            in_single = not in_single
            buf.append(ch)
        elif ch == '"' and not in_single:
            in_double = not in_double
            buf.append(ch)
        elif ch == ";" and not in_single and not in_double:
            s = "".join(buf).strip()
            if s:
                stmts.append(s)
            buf = []
        else:
            buf.append(ch)
        i += 1
    tail = "".join(buf).strip()
    if tail:
        stmts.append(tail)
    return stmts


def _format_table(cols: list[str], rows: list[tuple]) -> str:
    total = len(rows)
    shown = rows[:MAX_ROWS]

    def _fmt_cell(v) -> str:
        if v is None:
            s = "NULL"
        elif isinstance(v, float):
            s = f"{v:.6g}"
        else:
            s = str(v)
        s = s.replace("\n", " ").replace("\r", " ")
        if len(s) > 80:
            s = s[:77] + "..."
        return s

    str_rows = [[_fmt_cell(c) for c in r] for r in shown]
    widths = [len(c) for c in cols]
    for r in str_rows:
        for idx, cell in enumerate(r):
            if idx < len(widths) and len(cell) > widths[idx]:
                widths[idx] = len(cell)

    def _line(vals: list[str]) -> str:
        return "| " + " | ".join(vals[i].ljust(widths[i]) for i in range(len(widths))) + " |"

    sep = "|-" + "-|-".join("-" * w for w in widths) + "-|"
    lines = [_line(cols), sep]
    for r in str_rows:
        lines.append(_line(r))
    if total > MAX_ROWS:
        lines.append(f"(showing {MAX_ROWS} of {total} rows)")
    else:
        lines.append(f"({total} row{'s' if total != 1 else ''})")
    out = "\n".join(lines)
    if len(out) > MAX_CHARS:
        out = out[:MAX_CHARS] + "\n...[truncated]"
    return out


def _is_sqlite_file(path: Path) -> bool:
    if path.suffix.lower() in (".sqlite", ".db", ".sqlite3"):
        return True
    try:
        with path.open("rb") as f:
            return f.read(16) == b"SQLite format 3\x00"
    except OSError:
        return False


def main() -> None:
    cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    query = str(cfg["query"]).strip()
    db_path_str = str(cfg.get("db_path") or "").strip()

    if not query:
        print("Error: SQL query must be non-empty.", file=sys.stderr)
        sys.exit(2)

    if db_path_str:
        p = Path(db_path_str)
        if not p.exists():
            print(f"Error: database file not found: {db_path_str}", file=sys.stderr)
            sys.exit(1)
        if _is_sqlite_file(p):
            conn = sqlite3.connect(str(p))
            try:
                stmts = _split_sql_statements(query)
                cur = conn.cursor()
                for st in stmts[:-1]:
                    cur.execute(st)
                cur.execute(stmts[-1])
                if cur.description:
                    cols = [d[0] for d in cur.description]
                    rows = cur.fetchall()
                    print(_format_table(cols, rows))
                else:
                    conn.commit()
                    print("(SQLite query executed successfully, no rows returned)")
            finally:
                conn.close()
            return

    import duckdb
    import pandas as pd

    if db_path_str and Path(db_path_str).suffix.lower() == ".duckdb":
        con = duckdb.connect(db_path_str)
    else:
        con = duckdb.connect(":memory:")

    # Auto-register tables from any workspace SQLite files so DuckDB can join them offline
    registered: set[str] = set()
    ws = Path(".")
    for root_dir, dirs, files in os.walk(ws):
        rel_depth = len(Path(root_dir).relative_to(ws).parts)
        if rel_depth > 2:
            dirs[:] = []
            continue
        dirs[:] = [d for d in sorted(dirs) if not d.startswith(".") and d != "__pycache__"]
        for fn in sorted(files):
            fp = Path(root_dir) / fn
            if fp.suffix.lower() in (".sqlite", ".db", ".sqlite3") and _is_sqlite_file(fp):
                sconn = sqlite3.connect(str(fp))
                try:
                    tbls = [
                        r[0]
                        for r in sconn.execute(
                            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
                        ).fetchall()
                    ]
                    for tname in tbls:
                        df = pd.read_sql_query(f'SELECT * FROM "{tname}"', sconn)
                        if tname not in registered:
                            con.register(tname, df)
                            registered.add(tname)
                        qualified = f"{fp.stem}__{tname}"
                        if qualified not in registered:
                            con.register(qualified, df)
                            registered.add(qualified)
                finally:
                    sconn.close()

    try:
        res = con.execute(query)
        if res.description:
            cols = [d[0] for d in res.description]
            rows = res.fetchall()
            print(_format_table(cols, rows))
        else:
            print("(DuckDB query executed successfully, no rows returned)")
    finally:
        con.close()


if __name__ == "__main__":
    main()
'''


# ---------------------------------------------------------------------------
# bwrap Execution & ResearchWorkspaceSandbox
# ---------------------------------------------------------------------------
def _detect_user_site() -> str | None:
    try:
        us = site.getusersitepackages()
        if us and os.path.isdir(us):
            return us
    except Exception:
        pass
    return None


def _detect_mpl_cache() -> str | None:
    try:
        mc = matplotlib.get_cachedir()
        if mc and os.path.isdir(mc):
            return mc
    except Exception:
        pass
    return None


_HOST_USER_SITE: str | None = _detect_user_site()
_HOST_MPL_CACHE: str | None = _detect_mpl_cache()


def _build_research_bwrap_cmd(
    *,
    bwrap_path: str | None,
    python_env_dir: str,
    workspace_dir: Path,
    cmd: str,
    extra_ro_binds: Sequence[tuple[str, str]] = (),
) -> tuple[list[str], dict[str, str]]:
    user_site = _HOST_USER_SITE
    mpl_cache = _HOST_MPL_CACHE

    if bwrap_path:
        bwrap_cmd: list[str] = [bwrap_path]
        for ro_dir in ("/usr", "/lib", "/lib64", "/bin", "/sbin"):
            if os.path.exists(ro_dir):
                bwrap_cmd.extend(["--ro-bind", ro_dir, ro_dir])
        for ro_etc in ("/etc/ld.so.cache", "/etc/localtime", "/etc/alternatives", "/etc/fonts"):
            if os.path.exists(ro_etc):
                bwrap_cmd.extend(["--ro-bind", ro_etc, ro_etc])

        bwrap_cmd.extend(["--ro-bind", python_env_dir, python_env_dir])
        pypath = "/workspace"
        if user_site and os.path.isdir(user_site):
            bwrap_cmd.extend(["--ro-bind", user_site, "/opt/user_site"])
            pypath = "/workspace:/opt/user_site"
        if mpl_cache and os.path.isdir(mpl_cache):
            bwrap_cmd.extend(["--ro-bind", mpl_cache, "/opt/mpl_cache"])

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
            ]
        )
        # Mount any extra read-only runner files AFTER --tmpfs /tmp so they overlay /tmp cleanly
        for host_src, guest_dst in extra_ro_binds:
            bwrap_cmd.extend(["--ro-bind", host_src, guest_dst])

        wrapped_cmd = (
            "mkdir -p /tmp/mpl && cp -f /opt/mpl_cache/fontlist-*.json /tmp/mpl/ 2>/dev/null || true; "
            + cmd
        )
        bwrap_cmd.extend(
            [
                "--unshare-net",
                "--unshare-pid",
                "--die-with-parent",
                "--setenv",
                "PATH",
                f"{python_env_dir}/bin:/usr/bin:/bin",
                "--setenv",
                "PYTHONPATH",
                pypath,
                "--setenv",
                "HOME",
                "/tmp",
                "--setenv",
                "MPLCONFIGDIR",
                "/tmp/mpl",
                "--setenv",
                "MPLBACKEND",
                "Agg",
                "--setenv",
                "PYTHONDONTWRITEBYTECODE",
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
                "--chdir",
                "/workspace",
                "/bin/bash",
                "-c",
                wrapped_cmd,
            ]
        )
        return bwrap_cmd, {"PATH": "/usr/bin:/bin"}

    pypath_fallback = str(workspace_dir)
    if user_site and os.path.isdir(user_site):
        pypath_fallback = f"{workspace_dir}:{user_site}"
    proc_env = {
        "PATH": f"{python_env_dir}/bin:/usr/bin:/bin",
        "PYTHONPATH": pypath_fallback,
        "HOME": "/tmp",
        "MPLBACKEND": "Agg",
        "PYTHONDONTWRITEBYTECODE": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
    }
    return ["/bin/bash", "-c", cmd], proc_env


async def _exec_research_bwrap(
    workspace_dir: Path,
    cmd: str,
    *,
    python_env_dir: str,
    bwrap_path: str | None,
    timeout_s: float = 15.0,
    extra_ro_binds: Sequence[tuple[str, str]] = (),
) -> ShellResult:
    full_cmd, proc_env = _build_research_bwrap_cmd(
        bwrap_path=bwrap_path,
        python_env_dir=python_env_dir,
        workspace_dir=workspace_dir,
        cmd=cmd,
        extra_ro_binds=extra_ro_binds,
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


class ResearchWorkspaceSandbox(WorkspaceSandbox):
    """Isolated research & data-analysis sandbox with `run_python`, `run_sql`, and SQLite hydration."""

    def __init__(
        self,
        *,
        files: dict[str, str] | None = None,
        sqlite_scripts: dict[str, str] | None = None,
        python_env_dir: str | None = None,
        shell_timeout_s: float = 15.0,
        python_timeout_s: float = 15.0,
        sql_timeout_s: float = 12.0,
        max_output_chars: int = 2800,
        semaphore: asyncio.Semaphore | None = None,
    ) -> None:
        super().__init__(
            files=files,
            python_env_dir=python_env_dir,
            shell_timeout_s=shell_timeout_s,
            max_output_chars=max_output_chars,
            allowed_tools=sorted(RESEARCH_ALLOWED_TOOLS),
            semaphore=semaphore,
        )
        self.python_timeout_s = python_timeout_s
        self.sql_timeout_s = sql_timeout_s

        if sqlite_scripts:
            for rel_path, sql_script in sqlite_scripts.items():
                dest = self._resolve_safe_path(rel_path)
                dest.parent.mkdir(parents=True, exist_ok=True)
                if dest.exists():
                    dest.unlink()
                conn = sqlite3.connect(str(dest))
                try:
                    conn.executescript(sql_script)
                    conn.commit()
                finally:
                    conn.close()
            # Re-snapshot pristine initial files INCLUDING materialized SQLite DBs
            self._initial_files = _snapshot_directory(self.root)

    async def _run_in_bwrap(
        self,
        cmd: str,
        *,
        timeout_s: float,
        extra_ro_binds: Sequence[tuple[str, str]] = (),
    ) -> ShellResult:
        if self._sem is not None:
            async with self._sem:
                return await _exec_research_bwrap(
                    self.root,
                    cmd,
                    python_env_dir=self.python_env_dir,
                    bwrap_path=self.bwrap_path,
                    timeout_s=timeout_s,
                    extra_ro_binds=extra_ro_binds,
                )
        return await _exec_research_bwrap(
            self.root,
            cmd,
            python_env_dir=self.python_env_dir,
            bwrap_path=self.bwrap_path,
            timeout_s=timeout_s,
            extra_ro_binds=extra_ro_binds,
        )

    async def run_shell(self, cmd: str, *, timeout_s: float | None = None) -> ShellResult:
        if not isinstance(cmd, str) or not cmd.strip():
            return ShellResult(stdout="", stderr="Command must be a non-empty string.", returncode=2, timed_out=False)
        t_lim = self.shell_timeout_s if timeout_s is None else timeout_s
        return await self._run_in_bwrap(cmd, timeout_s=t_lim)

    async def run_python(self, code: str, *, timeout_s: float | None = None) -> ShellResult:
        if not isinstance(code, str) or not code.strip():
            return ShellResult(stdout="", stderr="Python `code` must be a non-empty string.", returncode=2, timed_out=False)
        t_lim = self.python_timeout_s if timeout_s is None else timeout_s
        with tempfile.TemporaryDirectory(prefix="rd_py_") as tmpd:
            snippet_path = Path(tmpd) / "_snippet.py"
            snippet_path.write_text(code, encoding="utf-8")
            guest_path = "/tmp/_snippet.py" if self.bwrap_path else str(snippet_path)
            binds = [(str(snippet_path), "/tmp/_snippet.py")] if self.bwrap_path else ()
            return await self._run_in_bwrap(f"python {guest_path}", timeout_s=t_lim, extra_ro_binds=binds)

    async def run_sql(
        self,
        query: str,
        db_path: str = "",
        *,
        timeout_s: float | None = None,
    ) -> ShellResult:
        if not isinstance(query, str) or not query.strip():
            return ShellResult(stdout="", stderr="SQL `query` must be a non-empty string.", returncode=2, timed_out=False)
        rel_db = ""
        if db_path and str(db_path).strip():
            resolved = self._resolve_safe_path(str(db_path).strip())
            rel_db = resolved.relative_to(self.root).as_posix()

        t_lim = self.sql_timeout_s if timeout_s is None else timeout_s
        with tempfile.TemporaryDirectory(prefix="rd_sql_") as tmpd:
            runner_path = Path(tmpd) / "_run_sql.py"
            args_path = Path(tmpd) / "_sql_args.json"
            runner_path.write_text(_SQL_RUNNER_PY, encoding="utf-8")
            args_path.write_text(
                json.dumps({"query": query, "db_path": rel_db}, ensure_ascii=False),
                encoding="utf-8",
            )
            if self.bwrap_path:
                binds = [
                    (str(runner_path), "/tmp/_run_sql.py"),
                    (str(args_path), "/tmp/_sql_args.json"),
                ]
                cmd = "python /tmp/_run_sql.py /tmp/_sql_args.json"
            else:
                binds = ()
                cmd = f"python '{runner_path}' '{args_path}'"
            return await self._run_in_bwrap(cmd, timeout_s=t_lim, extra_ro_binds=binds)

    async def execute_tool(self, call: ToolCall) -> tuple[str, bool]:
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
            elif call.name == "read_file":
                if "path" not in args:
                    raise ValueError("Missing required argument `path`.")
                out = self.read_file(
                    path=str(args["path"]),
                    start_line=int(args.get("start_line", 1)),
                    end_line=int(args.get("end_line", 200)),
                )
            elif call.name == "write_file":
                for req in ("path", "content"):
                    if req not in args:
                        raise ValueError(f"Missing required argument `{req}`.")
                out = self.write_file(path=str(args["path"]), content=str(args["content"]))
            elif call.name == "run_python":
                code = args.get("code") if "code" in args else args.get("input")
                if code is None:
                    raise ValueError("Missing required argument `code`.")
                res = await self.run_python(code=str(code))
                out = res.format_output(max_chars=self.max_output_chars)
            elif call.name == "run_sql":
                query = args.get("query") if "query" in args else args.get("sql", args.get("input"))
                if query is None:
                    raise ValueError("Missing required argument `query`.")
                db_path = str(args.get("db_path", "") or "")
                res = await self.run_sql(query=str(query), db_path=db_path)
                out = res.format_output(max_chars=self.max_output_chars)
            elif call.name == "run_shell":
                cmd = args.get("cmd") if "cmd" in args else args.get("command")
                if cmd is None:
                    raise ValueError("Missing required argument `cmd`.")
                res = await self.run_shell(cmd=str(cmd))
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


# ---------------------------------------------------------------------------
# Strict Disjoint Domain Theme Registry (7 Train Themes vs 5 Held-Out Test Themes)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DomainTheme:
    theme_id: str
    split: str  # "train" | "test"
    display_name: str
    org_name: str
    rec_prefix: str
    ent_prefix: str
    id_range: tuple[int, int]  # disjoint numeric ID ranges
    groups: tuple[str, str, str, str]
    regions: tuple[str, str, str]
    entity_nouns: tuple[str, ...]
    currency_prefix: str  # e.g. "$" or ""
    unit_suffix: str  # e.g. "USD", "MWh", "kg", "kWh", "x"
    valid_status: str
    invalid_statuses: tuple[str, str]
    flag_target: str
    flag_other: str
    # Filenames (disjoint across all themes!)
    sql_csv: str
    sql_db: str
    sql_table: str
    sql_jsonl: str
    stats_csv: str
    etl_csv: str
    etl_jsonl: str
    viz_csv: str
    # Column names (100% disjoint across ALL train vs ALL test themes!)
    cols: dict[str, str]
    # Research synthesis domain flavour
    departments: tuple[str, ...]
    authors: tuple[str, ...]
    ops_notes: tuple[str, ...]


TRAIN_THEMES: tuple[DomainTheme, ...] = (
    DomainTheme(
        theme_id="ecommerce",
        split="train",
        display_name="E-Commerce Marketplace",
        org_name="Northstar Commerce Exchange",
        rec_prefix="ORD",
        ent_prefix="MRC",
        id_range=(1000, 1699),
        groups=("MARKETPLACE", "DIRECT_WEB", "MOBILE_APP", "WHOLESALE"),
        regions=("NA_EAST", "NA_WEST", "EU_CENTRAL"),
        entity_nouns=("ApexGear", "BorealHome", "CinderStyle", "DeltaTech", "ElmCraft", "ForgeGoods", "GroveWear", "HarborKit", "IvoryLiving", "JetPackers", "KiteSupply", "LoomWorks", "MarbleMart", "NovaOutpost", "OnyxRetail", "PeakBrands"),
        currency_prefix="$",
        unit_suffix="USD",
        valid_status="fulfilled",
        invalid_statuses=("cancelled", "refunded"),
        flag_target="express_promo",
        flag_other="standard_ship",
        sql_csv="orders_raw.csv",
        sql_db="merchants.sqlite",
        sql_table="merchant_profiles",
        sql_jsonl="order_adjustments.jsonl",
        stats_csv="checkout_ab_study.csv",
        etl_csv="marketplace_dirty_orders.csv",
        etl_jsonl="merchant_tiers.jsonl",
        viz_csv="channel_gmv_series.csv",
        cols={
            "rec_id": "order_id",
            "ent_id": "merchant_code",
            "ent_name": "merchant_title",
            "group": "channel_tier",
            "region": "shipping_zone",
            "metric": "gross_sale_usd",
            "qty": "units_sold",
            "date": "order_day",
            "updated": "order_updated_ts",
            "status": "order_state",
            "rate": "take_rate_pct",
            "active": "merchant_active",
            "adj": "rebate_adj_pct",
            "flat_adj": "promo_credit_usd",
            "flag": "fulfillment_flag",
            "ab_arm": "checkout_variant",
            "outcome": "basket_net_usd",
            "x1": "session_clicks",
            "x2": "cart_items_cnt",
            "x3": "loyalty_months",
            "bin_y": "converted_flag",
            "sensor": "checkout_latency_ms",
            "etl_cat": "merch_segment",
            "etl_metric": "order_subtotal_usd",
            "etl_score": "unit_revenue_usd",
            "viz_series": "sales_channel",
            "viz_period": "retail_month",
            "viz_val": "channel_gmv_k",
            "viz_aux": "ad_spend_k",
            "doc_period": "commerce_month",
            "doc_entity": "merchant_unit",
            "doc_group": "commerce_tier",
            "doc_metric": "net_gmv_usd",
            "doc_vol": "shipped_orders",
            "doc_rate": "return_rate_pct",
        },
        departments=("Marketplace Growth", "Fulfillment Ops", "Payments & Risk", "Seller Analytics", "Merchandising", "Logistics Planning", "Executive Strategy", "Buyer Experience"),
        authors=("Elena Vance", "Marcus Chen", "Priya Nair", "Devon Brooks", "Hannah Lind", "Victor Alvarez", "Sonia Patel", "Trevor Walsh"),
        ops_notes=(
            "Cross-border parcel handoffs experienced brief customs queuing during peak promotional weekends.",
            "Mobile checkout conversion improved after one-tap wallet caching was rolled out across tier-one storefronts.",
            "Third-party warehouse slotting audits flagged SKU barcode mismatches on oversized home-goods pallets.",
            "Dynamic freight rate-shopping shifted mid-weight parcels toward regional ground carriers with higher on-time scores.",
        ),
    ),
    DomainTheme(
        theme_id="saas_metrics",
        split="train",
        display_name="B2B SaaS Subscription Analytics",
        org_name="CloudLedger Software Corp",
        rec_prefix="SUB",
        ent_prefix="TNT",
        id_range=(1700, 2399),
        groups=("ENTERPRISE", "MID_MARKET", "GROWTH_TEAM", "STARTUP"),
        regions=("US_CORP", "EMEA_BIZ", "APAC_HUB"),
        entity_nouns=("VektorAI", "StratosOps", "QuillData", "PulseGrid", "OrbitCRM", "NexusHR", "MosaicSec", "LumenBI", "KinetixIO", "HelixCloud", "FormaFlow", "DriftDB", "CoreStack", "BeaconML", "AxiomPay", "AetherDev"),
        currency_prefix="$",
        unit_suffix="USD",
        valid_status="active_billed",
        invalid_statuses=("churned_void", "trial_expired"),
        flag_target="annual_prepay",
        flag_other="monthly_std",
        sql_csv="subscriptions_raw.csv",
        sql_db="tenants.sqlite",
        sql_table="tenant_directory",
        sql_jsonl="billing_credits.jsonl",
        stats_csv="onboarding_cohort_exp.csv",
        etl_csv="saas_billing_dirty.csv",
        etl_jsonl="tenant_plans.jsonl",
        viz_csv="arr_cohort_series.csv",
        cols={
            "rec_id": "sub_invoice_id",
            "ent_id": "tenant_key",
            "ent_name": "tenant_org_name",
            "group": "plan_bracket",
            "region": "geo_cluster",
            "metric": "mrr_amount_usd",
            "qty": "licensed_seats",
            "date": "billing_cycle_day",
            "updated": "invoice_synced_ts",
            "status": "billing_state",
            "rate": "partner_revshare",
            "active": "tenant_enabled",
            "adj": "discount_factor",
            "flat_adj": "sla_credit_usd",
            "flag": "contract_tag",
            "ab_arm": "onboarding_flow",
            "outcome": "expansion_mrr_usd",
            "x1": "weekly_api_kcalls",
            "x2": "active_seat_ratio",
            "x3": "tenure_quarters",
            "bin_y": "renewed_annual",
            "sensor": "api_p99_ms",
            "etl_cat": "account_tier",
            "etl_metric": "net_mrr_usd",
            "etl_score": "arpu_per_seat",
            "viz_series": "subscription_tier",
            "viz_period": "fiscal_month",
            "viz_val": "recurring_rev_k",
            "viz_aux": "support_tickets",
            "doc_period": "saas_month",
            "doc_entity": "tenant_cluster",
            "doc_group": "plan_family",
            "doc_metric": "recognized_mrr_usd",
            "doc_vol": "active_workspaces",
            "doc_rate": "net_churn_pct",
        },
        departments=("Revenue Operations", "Customer Success", "Cloud Engineering", "Product Analytics", "Enterprise Sales", "Billing Systems", "Security & Trust", "Finance FP&A"),
        authors=("Claire Bennett", "Rajiv Mehta", "Owen Gallagher", "Tessa Kim", "Daniel Ortiz", "Nadia Kowalski", "Graham Foster", "Leila Haddad"),
        ops_notes=(
            "Enterprise SSO migrations boosted seat activation across multi-workspace deployments during the audit window.",
            "Usage-based metering webhooks required idempotent deduplication after a brief billing gateway retry spike.",
            "Self-serve onboarding checklists reduced time-to-first-dashboard for mid-market accounts.",
            "Dedicated customer architects prioritized contract consolidations ahead of annual renewal cliffs.",
        ),
    ),
    DomainTheme(
        theme_id="clinical_trials",
        split="train",
        display_name="Multi-Center Clinical Trial Operations",
        org_name="Helios BioClinical Consortium",
        rec_prefix="VIS",
        ent_prefix="CTR",
        id_range=(2400, 3099),
        groups=("PHASE_2A", "PHASE_2B", "PHASE_3_STD", "OPEN_LABEL"),
        regions=("NORTH_MED", "WEST_CLINIC", "EURO_SITE"),
        entity_nouns=("AlderMed", "BirchClinic", "CedarHosp", "DoverInst", "EssenMed", "FremontCare", "GenevaClin", "HudsonLab", "InnsbruckH", "JunoMed", "KielClin", "LyonsCare", "MercyTrial", "NordicMed", "OxfordSite", "PennBio"),
        currency_prefix="",
        unit_suffix="mg",
        valid_status="verified_visit",
        invalid_statuses=("protocol_dev", "withdrawn"),
        flag_target="biomarker_high",
        flag_other="routine_obs",
        sql_csv="patient_visits_raw.csv",
        sql_db="trial_sites.sqlite",
        sql_table="center_roster",
        sql_jsonl="dosage_amendments.jsonl",
        stats_csv="arm_efficacy_trial.csv",
        etl_csv="clinical_visits_dirty.csv",
        etl_jsonl="site_accreditation.jsonl",
        viz_csv="cohort_biomarker_series.csv",
        cols={
            "rec_id": "visit_uid",
            "ent_id": "center_code",
            "ent_name": "center_title",
            "group": "protocol_phase",
            "region": "clinical_region",
            "metric": "cumulative_dose_mg",
            "qty": "vials_dispensed",
            "date": "visit_cal_date",
            "updated": "crf_locked_ts",
            "status": "visit_validity",
            "rate": "bioavail_loss",
            "active": "center_enrolling",
            "adj": "dose_titration_pct",
            "flat_adj": "booster_dose_mg",
            "flag": "adverse_flag",
            "ab_arm": "treatment_regimen",
            "outcome": "biomarker_delta",
            "x1": "baseline_score",
            "x2": "adherence_pct",
            "x3": "patient_age_yrs",
            "bin_y": "clinical_response",
            "sensor": "serum_conc_ngml",
            "etl_cat": "study_cohort",
            "etl_metric": "adjusted_dose_mg",
            "etl_score": "dose_per_vial_mg",
            "viz_series": "trial_arm",
            "viz_period": "study_week",
            "viz_val": "mean_response_idx",
            "viz_aux": "enrolled_subjects",
            "doc_period": "trial_month",
            "doc_entity": "clinical_site",
            "doc_group": "enrollment_stratum",
            "doc_metric": "completed_doses_mg",
            "doc_vol": "screened_patients",
            "doc_rate": "adherence_rate_pct",
        },
        departments=("Biostatistics", "Clinical Operations", "Pharmacovigilance", "Data Management", "Regulatory Affairs", "Central Lab QA", "Medical Monitoring", "Site Governance"),
        authors=("Dr. Sarah Lin", "Dr. Henrik Lindholm", "Dr. Maya Deshmukh", "Dr. Carlos Mendez", "Dr. Rachel Osei", "Dr. Nathan Cho", "Dr. Ingrid Bauer", "Dr. Omar Farooq"),
        ops_notes=(
            "Cold-chain temperature loggers confirmed continuous 2-8C stability across regional depot shipments.",
            "Electronic case report form (eCRF) source verification cleared 98% of outstanding lab-unit queries.",
            "Independent data safety monitoring board reviewed blinded adverse event incidence with no halt signals.",
            "Central assay calibration aligned dual-site ELISA plates prior to interim futility lock.",
        ),
    ),
    DomainTheme(
        theme_id="freight_logistics",
        split="train",
        display_name="Intermodal Freight & Supply Chain",
        org_name="Meridian Freight Network",
        rec_prefix="WBL",
        ent_prefix="CRR",
        id_range=(3100, 3799),
        groups=("COLD_CHAIN", "DRY_VAN", "FLATBED", "INTERMODAL"),
        regions=("MIDWEST_HUB", "PORT_SOUTH", "COAST_NORTH"),
        entity_nouns=("AtlasHaul", "BridgeLine", "CrestTrans", "DirectRail", "EagleCart", "FastLane", "GraniteLog", "HorizonFrt", "IronWheel", "JunctionCo", "KeystoneTr", "LibertyFrt", "MetroHaul", "NorthLine", "OverlandCo", "PacificRun"),
        currency_prefix="$",
        unit_suffix="USD",
        valid_status="delivered",
        invalid_statuses=("damaged_claim", "abandoned"),
        flag_target="detention_alert",
        flag_other="on_schedule",
        sql_csv="waybills_raw.csv",
        sql_db="carriers.sqlite",
        sql_table="carrier_fleet",
        sql_jsonl="surcharge_events.jsonl",
        stats_csv="route_transit_study.csv",
        etl_csv="freight_manifest_dirty.csv",
        etl_jsonl="carrier_contracts.jsonl",
        viz_csv="corridor_tonnage_series.csv",
        cols={
            "rec_id": "waybill_id",
            "ent_id": "carrier_tag",
            "ent_name": "carrier_title",
            "group": "equipment_class",
            "region": "hub_corridor",
            "metric": "freight_bill_usd",
            "qty": "pallet_count",
            "date": "dispatch_day",
            "updated": "edi_update_ts",
            "status": "delivery_state",
            "rate": "broker_margin_pct",
            "active": "carrier_approved",
            "adj": "fuel_index_adj",
            "flat_adj": "accessorial_fee_usd",
            "flag": "transit_flag",
            "ab_arm": "routing_policy",
            "outcome": "transit_hours",
            "x1": "route_miles",
            "x2": "cargo_weight_tons",
            "x3": "dock_stops_cnt",
            "bin_y": "on_time_arrival",
            "sensor": "reefer_temp_c",
            "etl_cat": "lane_category",
            "etl_metric": "linehaul_cost_usd",
            "etl_score": "cost_per_pallet",
            "viz_series": "freight_mode",
            "viz_period": "dispatch_month",
            "viz_val": "ton_miles_k",
            "viz_aux": "diesel_gal_k",
            "doc_period": "logistics_month",
            "doc_entity": "carrier_partner",
            "doc_group": "freight_tier",
            "doc_metric": "billed_freight_usd",
            "doc_vol": "dispatched_loads",
            "doc_rate": "ontime_delivery_pct",
        },
        departments=("Network Dispatch", "Carrier Procurement", "Port Operations", "Cold-Chain QA", "Fleet Telemetry", "Claims & Audit", "Warehouse Planning", "Rail Intermodal"),
        authors=("Greg Morales", "Diane Takahashi", "Kieran Doyle", "Anita Singh", "Brett Larson", "Monique Laurent", "Samir Rao", "Paula Novak"),
        ops_notes=(
            "Port drayage turn times improved after gate-appointment windows were staggered across morning shifts.",
            "EDI 214 milestone feeds showed duplicate arrival scans when trailers crossed automated yard RFID portals.",
            "Winter storm detours along northern interstate corridors temporarily elevated deadhead repositioning miles.",
            "Reefer fuel surcharges were indexed weekly against regional ultra-low-sulfur diesel benchmarks.",
        ),
    ),
    DomainTheme(
        theme_id="power_grid",
        split="train",
        display_name="Regional Power Grid Telemetry",
        org_name="Cascadia Transmission Authority",
        rec_prefix="MTR",
        ent_prefix="NOD",
        id_range=(3800, 4499),
        groups=("INDUSTRIAL", "COMMERCIAL", "RESIDENTIAL", "MUNICIPAL"),
        regions=("SECTOR_ALPHA", "SECTOR_BETA", "SECTOR_GAMMA"),
        entity_nouns=("SubCedar", "SubBasalt", "SubTimber", "SubRiver", "SubValley", "SubSummit", "SubGlacier", "SubCanyon", "SubPrairie", "SubHarbor", "SubRidge", "SubSpruce", "SubDelta", "SubQuarry", "SubMeadow", "SubBeacon"),
        currency_prefix="",
        unit_suffix="MWh",
        valid_status="validated_meter",
        invalid_statuses=("sensor_fault", "blackout_drop"),
        flag_target="peak_curtail",
        flag_other="normal_dispatch",
        sql_csv="meter_loads_raw.csv",
        sql_db="substations.sqlite",
        sql_table="grid_nodes",
        sql_jsonl="dispatch_offsets.jsonl",
        stats_csv="demand_response_exp.csv",
        etl_csv="grid_telemetry_dirty.csv",
        etl_jsonl="node_specs.jsonl",
        viz_csv="feeder_load_series.csv",
        cols={
            "rec_id": "meter_reading_id",
            "ent_id": "node_code",
            "ent_name": "substation_title",
            "group": "tariff_band",
            "region": "grid_sector",
            "metric": "delivered_mwh",
            "qty": "feeder_circuits",
            "date": "metering_day",
            "updated": "scada_sync_ts",
            "status": "telemetry_state",
            "rate": "line_loss_pct",
            "active": "node_energized",
            "adj": "reactive_corr_pct",
            "flat_adj": "storage_inject_mwh",
            "flag": "dispatch_flag",
            "ab_arm": "tariff_program",
            "outcome": "peak_kw_reduction",
            "x1": "ambient_temp_f",
            "x2": "industrial_index",
            "x3": "humidity_pct",
            "bin_y": "reserve_breach",
            "sensor": "bus_voltage_kv",
            "etl_cat": "load_class",
            "etl_metric": "gross_load_mwh",
            "etl_score": "mwh_per_circuit",
            "viz_series": "tariff_sector",
            "viz_period": "grid_month",
            "viz_val": "peak_demand_mw",
            "viz_aux": "spinning_reserve_mw",
            "doc_period": "utility_month",
            "doc_entity": "substation_unit",
            "doc_group": "voltage_class",
            "doc_metric": "net_energy_mwh",
            "doc_vol": "active_meters",
            "doc_rate": "grid_loss_pct",
        },
        departments=("Grid Control", "Transmission Planning", "SCADA Engineering", "Demand Response", "Asset Reliability", "Market Settlements", "Protection & Relay", "Regulatory Compliance"),
        authors=("Arthur Kowal", "Mei-Ling Zhou", "Patrick O'Connor", "Neha Sharma", "Lucas Meyer", "Carmen Delgado", "Eric Lindqvist", "Fatima Al-Mansoor"),
        ops_notes=(
            "Capacitor bank switching held feeder power factors above 0.96 across evening industrial ramp hours.",
            "SCADA telemetry concentrators logged duplicate interval packets during redundant microwave link failovers.",
            "Transformer dissolved-gas chromatography flagged preventative oil filtration on two legacy 115kV units.",
            "Automated demand-response dispatch shaved afternoon thermal peaks during consecutive heat-advisory days.",
        ),
    ),
    DomainTheme(
        theme_id="retail_inventory",
        split="train",
        display_name="Omnichannel Retail Store Inventory",
        org_name="Evergreen Department Stores",
        rec_prefix="LDG",
        ent_prefix="BRN",
        id_range=(4500, 5199),
        groups=("APPAREL", "HOME_GOODS", "ELECTRONICS", "GROCERY"),
        regions=("DISTRICT_ONE", "DISTRICT_TWO", "DISTRICT_THREE"),
        entity_nouns=("StoreOak", "StorePine", "StoreMaple", "StoreElm", "StoreBirch", "StoreAsh", "StoreWillow", "StorePoplar", "StoreSpruce", "StoreWalnut", "StoreCherry", "StoreRowan", "StoreAlder", "StoreHazel", "StoreLaurel", "StoreCypress"),
        currency_prefix="$",
        unit_suffix="USD",
        valid_status="posted_pos",
        invalid_statuses=("voided_scan", "shrink_writeoff"),
        flag_target="clearance_md",
        flag_other="full_price",
        sql_csv="pos_ledger_raw.csv",
        sql_db="stores.sqlite",
        sql_table="branch_roster",
        sql_jsonl="markdown_feeds.jsonl",
        stats_csv="endcap_display_test.csv",
        etl_csv="store_ledger_dirty.csv",
        etl_jsonl="branch_formats.jsonl",
        viz_csv="aisle_sales_series.csv",
        cols={
            "rec_id": "ledger_entry_id",
            "ent_id": "branch_code",
            "ent_name": "branch_title",
            "group": "aisle_dept",
            "region": "district_area",
            "metric": "pos_receipts_usd",
            "qty": "basket_units",
            "date": "register_day",
            "updated": "pos_settled_ts",
            "status": "register_state",
            "rate": "shrink_allowance",
            "active": "branch_open",
            "adj": "markdown_pct",
            "flat_adj": "coupon_offset_usd",
            "flag": "pricing_flag",
            "ab_arm": "display_layout",
            "outcome": "daily_store_sales",
            "x1": "foot_traffic_cnt",
            "x2": "promo_sku_share",
            "x3": "staff_hours_day",
            "bin_y": "loyalty_attached",
            "sensor": "inventory_turns",
            "etl_cat": "dept_division",
            "etl_metric": "gross_receipts_usd",
            "etl_score": "price_per_unit",
            "viz_series": "store_department",
            "viz_period": "retail_week",
            "viz_val": "comp_sales_k",
            "viz_aux": "stockout_skus",
            "doc_period": "store_month",
            "doc_entity": "retail_branch",
            "doc_group": "store_format",
            "doc_metric": "audited_sales_usd",
            "doc_vol": "pos_transactions",
            "doc_rate": "shrinkage_rate_pct",
        },
        departments=("Store Operations", "Merchandise Planning", "Loss Prevention", "POS Systems", "Supply Allocation", "Regional Management", "Visual Merchandising", "Pricing Analytics"),
        authors=("Rachel Greenwald", "Kenji Sato", "Amanda Torres", "Derek Holloway", "Zoe Papadopoulos", "Benny Wu", "Claire Okafor", "Martin Richter"),
        ops_notes=(
            "RFID cycle counts reconciled backroom safety stock ahead of seasonal floor-set transitions.",
            "Weekend register batch uploads occasionally replayed settlement packets when store broadband flickered.",
            "Endcap cross-merchandising tests increased basket attachment across high-margin home accessories.",
            "Automated replenishment triggers cut out-of-stock duration on fast-turning pantry staples.",
        ),
    ),
    DomainTheme(
        theme_id="mobile_gaming",
        split="train",
        display_name="Mobile Gaming LiveOps Economy",
        org_name="Starforge Interactive Studios",
        rec_prefix="IAP",
        ent_prefix="TTL",
        id_range=(5200, 5899),
        groups=("RPG_CORE", "STRATEGY", "PUZZLE_CASUAL", "ARENA_PVP"),
        regions=("SHARD_AMERICAS", "SHARD_EU", "SHARD_ASIA"),
        entity_nouns=("DragonKeep", "StarCitadel", "RuneQuest", "MechWars", "GemBlossom", "VoidRaider", "SkyEmpire", "PixelFleet", "ChronoBlade", "MythosAge", "CyberDrift", "TitanForge", "AetherSaga", "FrostRealm", "ShadowGuild", "NovaClash"),
        currency_prefix="$",
        unit_suffix="USD",
        valid_status="verified_iap",
        invalid_statuses=("chargeback", "sandbox_test"),
        flag_target="liveops_bundle",
        flag_other="store_base",
        sql_csv="iap_ledger_raw.csv",
        sql_db="studios.sqlite",
        sql_table="title_catalog",
        sql_jsonl="bundle_bonuses.jsonl",
        stats_csv="matchmaking_ab_exp.csv",
        etl_csv="gaming_iap_dirty.csv",
        etl_jsonl="title_genres.jsonl",
        viz_csv="dau_bookings_series.csv",
        cols={
            "rec_id": "iap_txn_uid",
            "ent_id": "title_code",
            "ent_name": "title_display",
            "group": "genre_bucket",
            "region": "server_shard",
            "metric": "iap_spend_usd",
            "qty": "gem_packs_cnt",
            "date": "purchase_day",
            "updated": "receipt_ack_ts",
            "status": "receipt_state",
            "rate": "store_platform_cut",
            "active": "title_live",
            "adj": "bundle_bonus_pct",
            "flat_adj": "vip_rebate_usd",
            "flag": "offer_flag",
            "ab_arm": "matchmaker_algo",
            "outcome": "session_minutes",
            "x1": "matches_played",
            "x2": "guild_members_cnt",
            "x3": "account_level",
            "bin_y": "d7_retained",
            "sensor": "frame_time_ms",
            "etl_cat": "game_genre",
            "etl_metric": "bookings_gross_usd",
            "etl_score": "usd_per_pack",
            "viz_series": "game_genre_line",
            "viz_period": "liveops_week",
            "viz_val": "weekly_bookings_k",
            "viz_aux": "dau_thousands",
            "doc_period": "liveops_month",
            "doc_entity": "game_title",
            "doc_group": "portfolio_pillar",
            "doc_metric": "net_bookings_usd",
            "doc_vol": "paying_players",
            "doc_rate": "d30_retention_pct",
        },
        departments=("LiveOps Design", "Game Economy", "Player Telemetry", "User Acquisition", "Anti-Cheat Trust", "Backend Infrastructure", "Monetization BI", "Studio Publishing"),
        authors=("Kyle Brennan", "Yuki Tanaka", "Sofia Morales", "Jordan Ellis", "Mina Park", "Liam Gallagher", "Aisha Bello", "Toby Lindstrom"),
        ops_notes=(
            "Limited-time guild raid events lifted weekend payer conversion without inflating soft-currency sinks.",
            "App-store receipt verification retries generated duplicate webhook payloads during regional patch launches.",
            "Skill-based matchmaking tuning reduced blowout match frequency for mid-tier arena brackets.",
            "Shader warm-up caching lowered 95th-percentile frame spikes on mid-range Android handsets.",
        ),
    ),
)

TEST_THEMES: tuple[DomainTheme, ...] = (
    DomainTheme(
        theme_id="genomics_lab",
        split="test",
        display_name="High-Throughput Genomics Sequencing Lab",
        org_name="Vanguard Genomics Core",
        rec_prefix="ASY",
        ent_prefix="FLC",
        id_range=(7000, 7599),
        groups=("WGS_30X", "EXOME_CAP", "RNA_TRANS", "METHYL_SEQ"),
        regions=("WING_NORTH", "WING_SOUTH", "WING_CRYO"),
        entity_nouns=("FlowAlpha", "FlowBeryl", "FlowCobalt", "FlowDune", "FlowEosin", "FlowFlint", "FlowGala", "FlowHelio", "FlowIota", "FlowJade", "FlowKappa", "FlowLumen", "FlowMica", "FlowNeon", "FlowOpal", "FlowPyro"),
        currency_prefix="",
        unit_suffix="Gb",
        valid_status="qc_passed",
        invalid_statuses=("demux_fail", "contam_abort"),
        flag_target="phix_spike",
        flag_other="std_library",
        sql_csv="assay_runs_raw.csv",
        sql_db="sequencers.sqlite",
        sql_table="flowcell_specs",
        sql_jsonl="qc_calibrations.jsonl",
        stats_csv="library_prep_bench.csv",
        etl_csv="genomics_assay_dirty.csv",
        etl_jsonl="flowcell_meta.jsonl",
        viz_csv="panel_yield_series.csv",
        cols={
            "rec_id": "assay_barcode",
            "ent_id": "flowcell_uid",
            "ent_name": "flowcell_label",
            "group": "panel_class",
            "region": "lab_wing",
            "metric": "yield_gigabases",
            "qty": "lanes_loaded",
            "date": "run_stamp",
            "updated": "lims_commit_ts",
            "status": "run_qc_state",
            "rate": "adapter_trim_loss",
            "active": "sequencer_online",
            "adj": "basecall_corr_pct",
            "flat_adj": "rescue_reads_gb",
            "flag": "qc_alert_tag",
            "ab_arm": "prep_chemistry",
            "outcome": "q30_yield_gb",
            "x1": "insert_size_bp",
            "x2": "pcr_cycles_cnt",
            "x3": "gc_content_pct",
            "bin_y": "passed_coverage",
            "sensor": "cluster_density_k",
            "etl_cat": "assay_protocol",
            "etl_metric": "raw_bases_gb",
            "etl_score": "gb_per_lane",
            "viz_series": "sequencing_panel",
            "viz_period": "lab_cycle",
            "viz_val": "output_terabases",
            "viz_aux": "sample_batches",
            "doc_period": "seq_cycle_month",
            "doc_entity": "sequencer_unit",
            "doc_group": "assay_track",
            "doc_metric": "validated_yield_gb",
            "doc_vol": "libraries_sequenced",
            "doc_rate": "q30_pass_pct",
        },
        departments=("Wet-Lab Ops", "Bioinformatics Core", "LIMS Informatics", "Sequencing QA", "Reagent Logistics", "Clinical Compliance", "Automation Robotics", "Directorate"),
        authors=("Dr. Evelyn Cross", "Dr. Junpei Mori", "Dr. Beatriz Silva", "Dr. Alistair Vance", "Dr. Kavita Iyer", "Dr. Tomasz Zielinski", "Dr. Nadia Benali", "Dr. Simon Holt"),
        ops_notes=(
            "Automated liquid handlers tightened library molarity variance across high-multiplex exome pools.",
            "LIMS barcode re-scans occasionally emitted duplicate lane summary rows after overnight basecaller restarts.",
            "Optical cluster density stayed within optimal loading bounds following reagent lot recalibration.",
            "Dual-unique indexing suppressed index-hopping artifacts below 0.08% across patterned flowcells.",
        ),
    ),
    DomainTheme(
        theme_id="aviation_telemetry",
        split="test",
        display_name="Commercial Aviation Fleet Telemetry",
        org_name="StratoWing Air Operations",
        rec_prefix="LEG",
        ent_prefix="AIR",
        id_range=(7600, 8199),
        groups=("LONG_HAUL", "REGIONAL_JET", "CARGO_FREIGHT", "CHARTER_VIP"),
        regions=("FIR_ATLANTIC", "FIR_PACIFIC", "FIR_CONTINENTAL"),
        entity_nouns=("TailN101", "TailN108", "TailN114", "TailN122", "TailN135", "TailN147", "TailN159", "TailN164", "TailN178", "TailN183", "TailN192", "TailN205", "TailN219", "TailN228", "TailN236", "TailN244"),
        currency_prefix="",
        unit_suffix="kg",
        valid_status="block_closed",
        invalid_statuses=("diverted_void", "mx_cancelled"),
        flag_target="headwind_reroute",
        flag_other="nominal_track",
        sql_csv="flight_legs_raw.csv",
        sql_db="airframes.sqlite",
        sql_table="airframe_registry",
        sql_jsonl="atc_bulletins.jsonl",
        stats_csv="climb_profile_trial.csv",
        etl_csv="flight_telemetry_dirty.csv",
        etl_jsonl="airframe_specs.jsonl",
        viz_csv="fleet_fuel_series.csv",
        cols={
            "rec_id": "leg_callsign_id",
            "ent_id": "tail_reg",
            "ent_name": "airframe_alias",
            "group": "route_class",
            "region": "airspace_fir",
            "metric": "fuel_burn_kg",
            "qty": "block_hours",
            "date": "dep_utc_date",
            "updated": "acars_recv_ts",
            "status": "leg_closure_state",
            "rate": "apu_overhead_pct",
            "active": "airframe_airworthy",
            "adj": "wind_corr_pct",
            "flat_adj": "taxi_fuel_adj_kg",
            "flag": "atc_notice_flag",
            "ab_arm": "climb_schedule",
            "outcome": "cruise_burn_kghr",
            "x1": "great_circle_nm",
            "x2": "payload_metric_t",
            "x3": "cruise_fl_hundreds",
            "bin_y": "zero_delay_dep",
            "sensor": "egt_margin_c",
            "etl_cat": "mission_profile",
            "etl_metric": "total_fuel_kg",
            "etl_score": "burn_per_block_hr",
            "viz_series": "fleet_subfleet",
            "viz_period": "flight_month",
            "viz_val": "fuel_tonnes",
            "viz_aux": "departures_cnt",
            "doc_period": "aviation_month",
            "doc_entity": "aircraft_tail",
            "doc_group": "fleet_category",
            "doc_metric": "audited_fuel_kg",
            "doc_vol": "completed_sectors",
            "doc_rate": "dispatch_reliab_pct",
        },
        departments=("Flight Dispatch", "Propulsion Engineering", "Fuel Efficiency", "Line Maintenance", "ATC Liaison", "Safety & FOQA", "Crew Scheduling", "Fleet Planning"),
        authors=("Capt. Malcolm Reid", "Dr. Astrid Lind", "Hector Navarro", "Sonia Chakraborty", "Capt. Brian McAllister", "Yael Goldstein", "Kenzo Watanabe", "Claire Beaumont"),
        ops_notes=(
            "Continuous-descent arrival clearances lowered approach thrust settings at congested hub terminals.",
            "ACARS satellite downlinks occasionally re-transmitted post-block fuel messages after VHF handoffs.",
            "Engine compressor water-wash schedules restored exhaust gas temperature margins across narrowbody tails.",
            "Jet-stream core shifts prompted oceanic track re-optimizations across North Atlantic eastbound legs.",
        ),
    ),
    DomainTheme(
        theme_id="renewable_microgrid",
        split="test",
        display_name="Distributed Renewable Microgrid Telemetry",
        org_name="Solstice Microgrid Collective",
        rec_prefix="PLS",
        ent_prefix="TRB",
        id_range=(8200, 8799),
        groups=("SOLAR_PV", "WIND_MICRO", "BESS_LIION", "HYDRO_RUN"),
        regions=("ISLAND_WEST", "VALLEY_EAST", "COASTAL_MICRO"),
        entity_nouns=("ArraySol1", "ArraySol2", "TurbineW1", "TurbineW2", "BatteryB1", "BatteryB2", "HydroH1", "HydroH2", "ArraySol3", "TurbineW3", "BatteryB3", "HydroH3", "ArraySol4", "TurbineW4", "BatteryB4", "HydroH4"),
        currency_prefix="",
        unit_suffix="kWh",
        valid_status="synced_pulse",
        invalid_statuses=("inverter_trip", "comm_dropout"),
        flag_target="grid_islanded",
        flag_other="grid_tied",
        sql_csv="inverter_pulses_raw.csv",
        sql_db="micro_assets.sqlite",
        sql_table="turbine_assets",
        sql_jsonl="curtailment_logs.jsonl",
        stats_csv="mppt_firmware_test.csv",
        etl_csv="microgrid_pulses_dirty.csv",
        etl_jsonl="asset_ratings.jsonl",
        viz_csv="generation_mix_series.csv",
        cols={
            "rec_id": "pulse_seq_id",
            "ent_id": "asset_serial",
            "ent_name": "asset_nickname",
            "group": "der_technology",
            "region": "micro_zone",
            "metric": "generated_kwh",
            "qty": "inverter_strings",
            "date": "capture_cal_day",
            "updated": "edge_flush_ts",
            "status": "inverter_state",
            "rate": "inverter_loss_pct",
            "active": "asset_commissioned",
            "adj": "irradiance_adj_pct",
            "flat_adj": "bess_discharge_kwh",
            "flag": "islanding_flag",
            "ab_arm": "mppt_firmware",
            "outcome": "capacity_factor_pct",
            "x1": "solar_ghi_wm2",
            "x2": "wind_speed_ms",
            "x3": "cell_temp_c",
            "bin_y": "curtailed_flag",
            "sensor": "dc_bus_volts",
            "etl_cat": "asset_class",
            "etl_metric": "gross_gen_kwh",
            "etl_score": "kwh_per_string",
            "viz_series": "der_resource",
            "viz_period": "micro_month",
            "viz_val": "clean_mwh_out",
            "viz_aux": "soc_avg_pct",
            "doc_period": "microgrid_month",
            "doc_entity": "der_asset",
            "doc_group": "feeder_cluster",
            "doc_metric": "net_clean_kwh",
            "doc_vol": "dispatch_intervals",
            "doc_rate": "availability_pct",
        },
        departments=("DER Control", "Battery Analytics", "Field Maintenance", "Microgrid Architecture", "Weather Forecasting", "Interconnection Ops", "Power Electronics", "Sustainability Audit"),
        authors=("Linnea Bergstrom", "Mateo Vargas", "Dr. Kwame Boateng", "Tara Fitzgerald", "Arjun Kulkarni", "Chloe Mercier", "Nikhil Verma", "Greta Hoffman"),
        ops_notes=(
            "Lithium-iron-phosphate battery racks maintained round-trip efficiency above 91% across daily arbitrage cycles.",
            "Edge gateway buffers replayed cached pulse summaries after brief cellular backhaul maintenance windows.",
            "Bifacial solar trackers adjusted stow angles dynamically during high-gust coastal weather advisories.",
            "Grid-forming inverter firmware kept frequency deviations within 0.05 Hz during planned islanding drills.",
        ),
    ),
    DomainTheme(
        theme_id="fintech_fraud",
        split="test",
        display_name="Payment Rails & Fraud Risk Intelligence",
        org_name="Aegis Clearing Technologies",
        rec_prefix="ATH",
        ent_prefix="BIN",
        id_range=(8800, 9399),
        groups=("CARD_PRESENT", "ECOM_3DS", "WIRE_INSTANT", "WALLET_NFC"),
        regions=("RAIL_SEPA", "RAIL_ACH", "RAIL_FASTER"),
        entity_nouns=("IssuerApex", "IssuerCrest", "IssuerVero", "IssuerNord", "IssuerKestrel", "IssuerTalis", "IssuerBanca", "IssuerSolv", "IssuerRialto", "IssuerCairn", "IssuerLira", "IssuerZest", "IssuerPulse", "IssuerHarbor", "IssuerQuay", "IssuerMint"),
        currency_prefix="$",
        unit_suffix="USD",
        valid_status="cleared_ok",
        invalid_statuses=("declined_rule", "timeout_rev"),
        flag_target="stepup_mfa",
        flag_other="frictionless",
        sql_csv="card_auths_raw.csv",
        sql_db="issuers.sqlite",
        sql_table="bin_directory",
        sql_jsonl="dispute_stream.jsonl",
        stats_csv="risk_model_challenger.csv",
        etl_csv="clearing_auths_dirty.csv",
        etl_jsonl="issuer_profiles.jsonl",
        viz_csv="rail_volume_series.csv",
        cols={
            "rec_id": "auth_token_id",
            "ent_id": "bin_handle",
            "ent_name": "issuer_alias",
            "group": "mcc_bucket",
            "region": "clearing_rail",
            "metric": "settled_amt_usd",
            "qty": "velocity_hops",
            "date": "auth_cal_date",
            "updated": "ledger_post_ts",
            "status": "clearing_state",
            "rate": "interchange_bps_pct",
            "active": "bin_live",
            "adj": "fx_spread_adj",
            "flat_adj": "dispute_recovery_usd",
            "flag": "challenge_flag",
            "ab_arm": "scoring_engine",
            "outcome": "risk_score_pts",
            "x1": "txn_velocity_24h",
            "x2": "device_age_days",
            "x3": "geo_distance_km",
            "bin_y": "confirmed_fraud",
            "sensor": "auth_latency_ms",
            "etl_cat": "rail_channel",
            "etl_metric": "cleared_usd",
            "etl_score": "usd_per_hop",
            "viz_series": "payment_channel",
            "viz_period": "clearing_month",
            "viz_val": "settled_vol_m",
            "viz_aux": "alert_cases_cnt",
            "doc_period": "clearing_cycle",
            "doc_entity": "issuer_bin",
            "doc_group": "rail_segment",
            "doc_metric": "audited_volume_usd",
            "doc_vol": "cleared_auths",
            "doc_rate": "fraud_bps_rate",
        },
        departments=("Fraud Science", "Clearing Operations", "Issuer Relations", "3DS Authentication", "Chargeback Ops", "Compliance & AML", "Payments Latency", "Risk Governance"),
        authors=("Dominic Vance", "Priyanka Rao", "Svenja Braun", "Marcus O'Neill", "Hana Al-Rashid", "Gabriel Costa", "Tiffany Leung", "Roman Petrov"),
        ops_notes=(
            "3-D Secure v2.2 biometric step-ups reduced false declines on high-value cross-border digital purchases.",
            "ISO 8583 clearing batches occasionally contained duplicate settlement advices following acquiring switch failovers.",
            "Device fingerprint entropy features flagged coordinated card-testing bursts within 90 seconds of onset.",
            "Instant-rail liquidity buffers absorbed month-end payroll disbursement surges with sub-second finality.",
        ),
    ),
    DomainTheme(
        theme_id="academic_publishing",
        split="test",
        display_name="Scholarly Publishing & Peer-Review Operations",
        org_name="Athenaeum Scientific Press",
        rec_prefix="MSC",
        ent_prefix="IMP",
        id_range=(9400, 9999),
        groups=("OPEN_ACCESS", "HYBRID_GOLD", "MONOGRAPH", "DATASET_NOTE"),
        regions=("DESK_STEM", "DESK_BIOMED", "DESK_ECON"),
        entity_nouns=("JournQuanta", "JournHelix", "JournPraxis", "JournChron", "JournSilica", "JournVeritas", "JournLumen", "JournOrbis", "JournNexus", "JournStrata", "JournForma", "JournClarity", "JournAegis", "JournNova", "JournKinet", "JournMerid"),
        currency_prefix="$",
        unit_suffix="USD",
        valid_status="accepted_pub",
        invalid_statuses=("desk_rejected", "withdrawn_auth"),
        flag_target="fast_track_rev",
        flag_other="standard_rev",
        sql_csv="manuscripts_raw.csv",
        sql_db="imprints.sqlite",
        sql_table="imprint_index",
        sql_jsonl="waiver_events.jsonl",
        stats_csv="peer_review_pilot.csv",
        etl_csv="manuscript_ledger_dirty.csv",
        etl_jsonl="imprint_tiers.jsonl",
        viz_csv="editorial_output_series.csv",
        cols={
            "rec_id": "ms_handle_id",
            "ent_id": "imprint_uid",
            "ent_name": "journal_title",
            "group": "pub_track",
            "region": "editorial_desk",
            "metric": "apc_fee_usd",
            "qty": "review_rounds",
            "date": "submit_cal_day",
            "updated": "editorial_sync_ts",
            "status": "decision_state",
            "rate": "waiver_pool_pct",
            "active": "imprint_accepting",
            "adj": "society_disc_pct",
            "flat_adj": "grant_subsidy_usd",
            "flag": "review_flag",
            "ab_arm": "review_protocol",
            "outcome": "turnaround_days",
            "x1": "referee_count",
            "x2": "figure_plates_cnt",
            "x3": "author_h_index",
            "bin_y": "cited_within_yr",
            "sensor": "similarity_idx_pct",
            "etl_cat": "journal_track",
            "etl_metric": "gross_apc_usd",
            "etl_score": "apc_per_round",
            "viz_series": "publishing_track",
            "viz_period": "editorial_month",
            "viz_val": "published_articles",
            "viz_aux": "citations_k",
            "doc_period": "pub_month",
            "doc_entity": "journal_imprint",
            "doc_group": "editorial_cluster",
            "doc_metric": "collected_apc_usd",
            "doc_vol": "accepted_papers",
            "doc_rate": "acceptance_rate_pct",
        },
        departments=("Editorial Office", "Peer-Review Ops", "Open Access Policy", "Production Typesetting", "Research Integrity", "Indexing & Bibliometrics", "Institutional Licensing", "Press Board"),
        authors=("Prof. Eleanor Finch", "Dr. Takeshi Aoki", "Dr. Miriam Abebe", "Dr. Lorenzo Conti", "Dr. Astrid Sorensen", "Dr. Vivek Menon", "Dr. Helena Cruz", "Dr. Colin MacLeod"),
        ops_notes=(
            "Double-anonymized reviewer matching shortened first-decision turnaround across computational tracks.",
            "Submission-portal XML exports occasionally duplicated manuscript revision rows during DOI minting retries.",
            "Automated statistical-reporting checks screened sample-size disclosures prior to external referee dispatch.",
            "Read-and-publish institutional agreements expanded gold open-access fee coverage across partner universities.",
        ),
    ),
)


# ---------------------------------------------------------------------------
# Helpers: Formatting, CSV/SQLite builders, Deterministic Verification
# ---------------------------------------------------------------------------
def _csv_from_rows(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(headers)
    writer.writerows(rows)
    return buf.getvalue()


def _sql_escape(val: Any) -> str:
    if val is None:
        return "NULL"
    if isinstance(val, bool):
        return "1" if val else "0"
    if isinstance(val, (int, float)):
        return str(val)
    return "'" + str(val).replace("'", "''") + "'"


def _build_sqlite_script(table_name: str, columns: Sequence[tuple[str, str]], rows: Sequence[Sequence[Any]]) -> str:
    col_defs = ", ".join(f'"{c}" {t}' for c, t in columns)
    lines = [f'CREATE TABLE "{table_name}" ({col_defs});']
    col_names = ", ".join(f'"{c}"' for c, _ in columns)
    for r in rows:
        vals = ", ".join(_sql_escape(v) for v in r)
        lines.append(f'INSERT INTO "{table_name}" ({col_names}) VALUES ({vals});')
    return "\n".join(lines) + "\n"


def _format_messy_number(val: float, theme: DomainTheme, rng: random.Random) -> str:
    style = rng.randrange(5)
    if style == 0 and theme.currency_prefix:
        return f"{theme.currency_prefix}{val:,.2f}"
    if style == 1:
        return f"{val:,.2f} {theme.unit_suffix}"
    if style == 2:
        return f"  {val:.2f}  "
    if style == 3 and theme.currency_prefix:
        return f"{theme.currency_prefix}{val:.2f}"
    return f"{val:.2f}"


def _format_messy_date(d: date, rng: random.Random) -> str:
    style = rng.randrange(3)
    if style == 0:
        return d.strftime("%Y-%m-%d")
    if style == 1:
        return d.strftime("%Y/%m/%d")
    return d.strftime("%m-%d-%Y")


def _values_match(pred: Any, gold: Any, *, rtol: float = 1e-3, atol: float = 1e-4) -> tuple[bool, str]:
    if isinstance(gold, bool):
        if not isinstance(pred, bool) or pred != gold:
            return False, f"Expected bool {gold!r}, got {pred!r}"
        return True, ""
    if isinstance(gold, int):
        if isinstance(pred, bool):
            return False, f"Expected int {gold!r}, got bool {pred!r}"
        if isinstance(pred, int):
            if pred == gold:
                return True, ""
            return False, f"Expected int {gold}, got {pred}"
        if isinstance(pred, float) and math.isfinite(pred) and abs(pred - gold) <= 1e-6:
            return True, ""
        return False, f"Expected int {gold}, got {pred!r}"
    if isinstance(gold, float):
        if isinstance(pred, bool) or not isinstance(pred, (int, float)):
            return False, f"Expected float {gold}, got {pred!r}"
        pf = float(pred)
        if not math.isfinite(pf):
            return False, f"Non-finite float {pred!r}"
        if math.isclose(pf, float(gold), rel_tol=rtol, abs_tol=atol):
            return True, ""
        return False, f"Float mismatch: expected {gold:.6g}, got {pf:.6g}"
    if isinstance(gold, str):
        if not isinstance(pred, str):
            return False, f"Expected str {gold!r}, got {pred!r}"
        if pred.strip() == gold.strip():
            return True, ""
        return False, f"String mismatch: expected {gold!r}, got {pred!r}"
    if isinstance(gold, list):
        if not isinstance(pred, list):
            return False, f"Expected list of len {len(gold)}, got {type(pred).__name__}"
        if len(pred) != len(gold):
            return False, f"List length mismatch: expected {len(gold)}, got {len(pred)}"
        for i, (p_item, g_item) in enumerate(zip(pred, gold)):
            ok, msg = _values_match(p_item, g_item, rtol=rtol, atol=atol)
            if not ok:
                return False, f"Index [{i}]: {msg}"
        return True, ""
    if isinstance(gold, dict):
        if not isinstance(pred, dict):
            return False, f"Expected dict, got {type(pred).__name__}"
        p_keys = set(pred.keys())
        g_keys = set(gold.keys())
        if p_keys != g_keys:
            missing = sorted(g_keys - p_keys)
            extra = sorted(p_keys - g_keys)
            return False, f"Key mismatch: missing={missing}, extra={extra}"
        for k in sorted(g_keys):
            ok, msg = _values_match(pred[k], gold[k], rtol=rtol, atol=atol)
            if not ok:
                return False, f"Key {k!r}: {msg}"
        return True, ""
    return (pred == gold), ("" if pred == gold else f"Mismatch: expected {gold!r}, got {pred!r}")


def extract_last_json_object(text: str) -> dict[str, Any] | None:
    """Extract the final valid JSON object from fenced blocks or raw text."""
    if not text or not text.strip():
        return None
    # 1. Fenced code blocks (prefer last valid dict)
    fenced = re.findall(r"```(?:json)?\s*([\s\S]*?)```", text, flags=re.IGNORECASE)
    for block in reversed(fenced):
        s = block.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                return obj
        except ValueError:
            pass

    # 2. Whole text
    stripped = text.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        try:
            obj = json.loads(stripped)
            if isinstance(obj, dict):
                return obj
        except ValueError:
            pass

    # 3. Scan for last valid JSON dict via raw_decode
    decoder = json.JSONDecoder()
    last_obj: dict[str, Any] | None = None
    pos = 0
    n = len(text)
    while pos < n:
        idx = text.find("{", pos)
        if idx < 0:
            break
        try:
            obj, end_idx = decoder.raw_decode(text, idx)
            if isinstance(obj, dict):
                last_obj = obj
            pos = max(idx + 1, end_idx)
        except ValueError:
            pos = idx + 1
    return last_obj


# ---------------------------------------------------------------------------
# Family 1 Generator: Multi-Table Messy SQL / DuckDB / Pandas Analytics
# ---------------------------------------------------------------------------
def _generate_sql_analytics_task(
    theme: DomainTheme,
    split: str,
    task_num: int,
    base_seed: int,
    variant_idx: int,
) -> dict[str, Any]:
    variants = ("dedup_join_topk", "cohort_window_growth", "segmented_ratio_ranking")
    variant = variants[variant_idx % len(variants)]
    c = theme.cols

    for attempt in range(40):
        seed = base_seed + attempt * 7919
        rng = random.Random(seed)

        # Build 12-15 dimension entities in SQLite
        n_entities = rng.randint(12, 15)
        id_lo, id_hi = theme.id_range
        ent_start = id_lo + ((task_num * 17) % max(1, (id_hi - id_lo - 40)))
        entities: list[dict[str, Any]] = []
        used_names = rng.sample(theme.entity_nouns, n_entities)
        for idx in range(n_entities):
            eid = f"{theme.ent_prefix}-{ent_start + idx:04d}"
            grp = theme.groups[idx % len(theme.groups)]
            reg = theme.regions[idx % len(theme.regions)]
            rate = round(rng.uniform(0.03, 0.14), 3)
            # Keep 2 entities inactive so filtering active==1 matters
            active = 0 if idx >= n_entities - 2 else 1
            # Distinct weight per entity so rankings stay well-separated
            scale = rng.uniform(0.65, 1.85) * (1.28 if idx == 0 else (1.12 if idx == 1 else (0.98 if idx == 2 else 0.78)))
            entities.append(
                {
                    "eid": eid,
                    "name": used_names[idx],
                    "group": grp,
                    "region": reg,
                    "rate": rate,
                    "active": active,
                    "scale": scale,
                }
            )
        ent_map = {e["eid"]: e for e in entities}

        sql_cols = [
            (c["ent_id"], "TEXT PRIMARY KEY"),
            (c["ent_name"], "TEXT"),
            (c["group"], "TEXT"),
            (c["region"], "TEXT"),
            (c["rate"], "REAL"),
            (c["active"], "INTEGER"),
        ]
        sql_rows = [[e["eid"], e["name"], e["group"], e["region"], e["rate"], e["active"]] for e in entities]
        sqlite_script = _build_sqlite_script(theme.sql_table, sql_cols, sql_rows)

        # Date span: 6 months (2024-07..2024-12 for train; 2025-01..2025-06 for test)
        base_year = 2024 if split == "train" else 2025
        start_month = 7 if split == "train" else 1
        months = [f"{base_year}-{start_month + m:02d}" for m in range(6)]
        window_start = f"{base_year}-{start_month + 1:02d}-01"
        window_end = f"{base_year}-{start_month + 4:02d}-28"

        # Generate unique base records
        n_unique = rng.randint(95, 125)
        rec_base_num = id_lo + 200 + ((task_num * 13) % 250)
        csv_rows: list[list[Any]] = []
        canonical_records: dict[str, dict[str, Any]] = {}
        jsonl_lines: list[str] = []
        adj_lookup: dict[str, dict[str, Any]] = {}

        # Slight month multipliers so best_month & best_growth_month have clear winners
        month_mults = [rng.uniform(0.82, 1.18) for _ in range(6)]
        peak_m_idx = rng.randrange(1, 6)
        month_mults[peak_m_idx] = 1.62
        month_mults[peak_m_idx - 1] = 0.72

        for i in range(n_unique):
            rid = f"{theme.rec_prefix}-{rec_base_num + i:04d}"
            ent = entities[i % n_entities] if i < n_entities * 4 else rng.choice(entities)
            m_idx = rng.randrange(6)
            m_str = months[m_idx]
            day = rng.randint(1, 28)
            d_str = f"{m_str}-{day:02d}"

            st_roll = rng.random()
            if st_roll < 0.08:
                status = rng.choice(theme.invalid_statuses)
            else:
                status = theme.valid_status

            qty = rng.randint(1, 18)
            if rng.random() < 0.04 and variant == "segmented_ratio_ranking":
                qty = 0

            val_missing = rng.random() < 0.06
            raw_val = round(rng.uniform(120.0, 1450.0) * ent["scale"] * month_mults[m_idx], 2)
            val_str = rng.choice(["N/A", "null", "-", ""]) if val_missing else _format_messy_number(raw_val, theme, rng)

            # Latest timestamp
            latest_dt = datetime(base_year, start_month + m_idx, day, rng.randint(9, 21), rng.randint(0, 59), rng.randint(0, 59))
            latest_ts = latest_dt.strftime("%Y-%m-%d %H:%M:%S")

            canonical_records[rid] = {
                "rid": rid,
                "eid": ent["eid"],
                "date": d_str,
                "month": m_str,
                "status": status,
                "qty": qty,
                "val": None if val_missing else raw_val,
                "updated": latest_ts,
            }
            csv_rows.append([rid, ent["eid"], d_str, val_str, qty, status, latest_ts])

            # Inject 1-2 stale duplicate rows with strictly earlier updated_ts & slightly perturbed numbers
            if rng.random() < 0.22:
                stale_dt = latest_dt - timedelta(hours=rng.randint(2, 48))
                stale_val = round(raw_val * rng.uniform(0.75, 1.35), 2)
                csv_rows.append(
                    [
                        rid,
                        ent["eid"],
                        d_str,
                        _format_messy_number(stale_val, theme, rng),
                        max(1, qty + rng.choice([-1, 1])),
                        theme.valid_status,
                        stale_dt.strftime("%Y-%m-%d %H:%M:%S"),
                    ]
                )

            # JSONL adjustment/flag entries (~35% of records)
            if rng.random() < 0.38:
                adj_pct = None if rng.random() < 0.15 else round(rng.uniform(-0.12, 0.18), 3)
                flat_adj = None if rng.random() < 0.15 else round(rng.uniform(-45.0, 95.0), 2)
                flag = theme.flag_target if rng.random() < 0.55 else theme.flag_other
                # Occasionally emit an older JSONL line followed by an updated one (last wins)
                if rng.random() < 0.18:
                    jsonl_lines.append(
                        json.dumps(
                            {
                                c["rec_id"]: rid,
                                c["adj"]: round(rng.uniform(-0.05, 0.05), 3),
                                c["flat_adj"]: 10.0,
                                c["flag"]: theme.flag_other,
                            }
                        )
                    )
                rec_j = {
                    c["rec_id"]: rid,
                    c["adj"]: adj_pct,
                    c["flat_adj"]: flat_adj,
                    c["flag"]: flag,
                }
                jsonl_lines.append(json.dumps(rec_j))
                adj_lookup[rid] = rec_j

        rng.shuffle(csv_rows)
        csv_headers = [c["rec_id"], c["ent_id"], c["date"], c["metric"], c["qty"], c["status"], c["updated"]]
        csv_text = _csv_from_rows(csv_headers, csv_rows)
        jsonl_text = "\n".join(jsonl_lines) + "\n"

        # Compute exact ground truth & check margins
        if variant == "dedup_join_topk":
            valid = []
            for r in canonical_records.values():
                ent = ent_map[r["eid"]]
                if r["status"] != theme.valid_status or r["val"] is None:
                    continue
                if not (window_start <= r["date"] <= window_end):
                    continue
                if ent["active"] != 1:
                    continue
                jrec = adj_lookup.get(r["rid"])
                adj_v = 0.0 if (jrec is None or jrec[c["adj"]] is None) else float(jrec[c["adj"]])
                net = float(r["val"]) * (1.0 + adj_v) * (1.0 - float(ent["rate"]))
                valid.append((r["rid"], ent["eid"], ent["group"], net))

            if len(valid) < 25:
                continue
            grp_totals: dict[str, float] = {}
            ent_totals: dict[str, float] = {}
            for _, eid, grp, net in valid:
                grp_totals[grp] = grp_totals.get(grp, 0.0) + net
                ent_totals[eid] = ent_totals.get(eid, 0.0) + net

            grp_sorted = sorted(grp_totals.items(), key=lambda kv: kv[1], reverse=True)
            ent_sorted = sorted(ent_totals.items(), key=lambda kv: kv[1], reverse=True)
            if len(grp_sorted) < 2 or len(ent_sorted) < 4:
                continue
            # Ensure clear margin so there are zero ties
            if (grp_sorted[0][1] - grp_sorted[1][1]) / max(1e-9, grp_sorted[0][1]) < 0.03:
                continue
            if any((ent_sorted[k][1] - ent_sorted[k + 1][1]) / max(1e-9, ent_sorted[k][1]) < 0.02 for k in range(3)):
                continue

            total_net = sum(x[3] for x in valid)
            ground_truth = {
                "deduped_valid_rows": len(valid),
                "total_net_value": round(total_net, 4),
                "top_group": grp_sorted[0][0],
                "top_group_net_value": round(grp_sorted[0][1], 4),
                "top_3_entities": [ent_sorted[0][0], ent_sorted[1][0], ent_sorted[2][0]],
            }
            prompt = (
                f"Domain: {theme.display_name} ({theme.org_name})\n"
                f"Task: Multi-table messy data analytics.\n\n"
                f"Workspace data files:\n"
                f"- `{theme.sql_csv}`: raw event records (contains duplicate `{c['rec_id']}` rows, formatted numeric strings in `{c['metric']}`, missing sentinels like 'N/A'/'null'/'-'/'', and invalid statuses).\n"
                f"- `{theme.sql_db}` (SQLite table `{theme.sql_table}`): dimension table keyed by `{c['ent_id']}` with `{c['group']}`, `{c['rate']}`, and `{c['active']}`.\n"
                f"- `{theme.sql_jsonl}`: JSONL adjustments keyed by `{c['rec_id']}` with `{c['adj']}` (if a `{c['rec_id']}` appears multiple times in the JSONL, keep the LAST occurrence; treat missing or null `{c['adj']}` as `0.0`).\n\n"
                f"Exact analytical rules:\n"
                f"1. Deduplicate `{theme.sql_csv}` by `{c['rec_id']}`, keeping ONLY the row with the latest `{c['updated']}` timestamp.\n"
                f"2. Filter to rows where `{c['status']}` == `{theme.valid_status!r}`, `{window_start}` <= `{c['date']}` <= `{window_end}` (inclusive), and `{c['metric']}` parses to a valid number after stripping currency symbols, commas, whitespace, and unit suffixes (`{theme.unit_suffix}`).\n"
                f"3. Inner-join with `{theme.sql_table}` on `{c['ent_id']}` keeping ONLY entities where `{c['active']}` == 1.\n"
                f"4. Left-join with deduplicated `{theme.sql_jsonl}` on `{c['rec_id']}`.\n"
                f"5. Compute `net_value = parsed_{c['metric']} * (1.0 + {c['adj']}) * (1.0 - {c['rate']})`.\n\n"
                f"Deliverable: Write `answer.json` (or include a final ```json``` block in your final response) with EXACT keys:\n"
                f"- `deduped_valid_rows` (int)\n"
                f"- `total_net_value` (float)\n"
                f"- `top_group` (str, `{c['group']}` with highest summed `net_value`)\n"
                f"- `top_group_net_value` (float)\n"
                f"- `top_3_entities` (list of 3 `{c['ent_id']}` strings ordered descending by summed `net_value`)"
            )
            ref_script = textwrap.dedent(f"""
                import json, re, sqlite3
                import pandas as pd

                df = pd.read_csv({theme.sql_csv!r})
                df = df.sort_values({c['updated']!r}).drop_duplicates(subset=[{c['rec_id']!r}], keep="last")
                df = df[df[{c['status']!r}] == {theme.valid_status!r}].copy()
                df = df[(df[{c['date']!r}] >= {window_start!r}) & (df[{c['date']!r}] <= {window_end!r})].copy()

                def parse_num(v):
                    if pd.isna(v): return None
                    s = str(v).strip()
                    if s in ("", "N/A", "null", "-", "None"): return None
                    s = re.sub(r"[^0-9.\\-]", "", s)
                    return float(s) if s else None

                df["val_num"] = df[{c['metric']!r}].map(parse_num)
                df = df[df["val_num"].notna()].copy()

                con = sqlite3.connect({theme.sql_db!r})
                dims = pd.read_sql_query('SELECT * FROM "{theme.sql_table}" WHERE "{c['active']}" = 1', con)
                con.close()

                adj_map = {{}}
                with open({theme.sql_jsonl!r}, encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            obj = json.loads(line)
                            adj_map[obj[{c['rec_id']!r}]] = 0.0 if obj.get({c['adj']!r}) is None else float(obj[{c['adj']!r}])

                m = df.merge(dims, on={c['ent_id']!r}, how="inner")
                m["adj_v"] = m[{c['rec_id']!r}].map(lambda k: adj_map.get(k, 0.0))
                m["net_value"] = m["val_num"] * (1.0 + m["adj_v"]) * (1.0 - m[{c['rate']!r}])

                grp = m.groupby({c['group']!r})["net_value"].sum().sort_values(ascending=False)
                ent = m.groupby({c['ent_id']!r})["net_value"].sum().sort_values(ascending=False)
                ans = {{
                    "deduped_valid_rows": int(len(m)),
                    "total_net_value": round(float(m["net_value"].sum()), 4),
                    "top_group": str(grp.index[0]),
                    "top_group_net_value": round(float(grp.iloc[0]), 4),
                    "top_3_entities": [str(x) for x in ent.index[:3].tolist()],
                }}
                with open("answer.json", "w", encoding="utf-8") as out:
                    json.dump(ans, out, indent=2)
                print(json.dumps(ans))
            """).strip()

        elif variant == "cohort_window_growth":
            valid = []
            for r in canonical_records.values():
                ent = ent_map[r["eid"]]
                if r["status"] != theme.valid_status or r["val"] is None or ent["active"] != 1:
                    continue
                jrec = adj_lookup.get(r["rid"])
                flat = 0.0 if (jrec is None or jrec[c["flat_adj"]] is None) else float(jrec[c["flat_adj"]])
                adj_metric = float(r["val"]) + flat
                valid.append((r["month"], ent["group"], adj_metric))

            if len(valid) < 40:
                continue
            m_totals: dict[str, float] = {m: 0.0 for m in months}
            g_totals: dict[str, float] = {}
            for m_str, grp, val in valid:
                m_totals[m_str] = m_totals.get(m_str, 0.0) + val
                g_totals[grp] = g_totals.get(grp, 0.0) + val
            if any(m_totals[m] <= 0 for m in months):
                continue

            m_sorted = sorted(m_totals.items(), key=lambda kv: kv[1], reverse=True)
            if (m_sorted[0][1] - m_sorted[1][1]) / max(1e-9, m_sorted[0][1]) < 0.04:
                continue

            mom_list: list[tuple[str, float]] = []
            for idx_m in range(1, len(months)):
                prev_v = m_totals[months[idx_m - 1]]
                cur_v = m_totals[months[idx_m]]
                pct = 100.0 * (cur_v - prev_v) / prev_v
                mom_list.append((months[idx_m], pct))
            mom_sorted = sorted(mom_list, key=lambda kv: kv[1], reverse=True)
            if (mom_sorted[0][1] - mom_sorted[1][1]) < 3.0:
                continue

            grand_total = sum(g_totals.values())
            shares = {g: round(100.0 * v / grand_total, 4) for g, v in sorted(g_totals.items())}

            ground_truth = {
                "deduped_valid_rows": len(valid),
                "best_month": m_sorted[0][0],
                "best_month_total": round(m_sorted[0][1], 4),
                "best_growth_month": mom_sorted[0][0],
                "highest_mom_growth_pct": round(mom_sorted[0][1], 4),
                "group_share_pct": shares,
            }
            prompt = (
                f"Domain: {theme.display_name} ({theme.org_name})\n"
                f"Task: Monthly cohort aggregation & month-over-month growth analysis.\n\n"
                f"Workspace data files:\n"
                f"- `{theme.sql_csv}`: raw records with duplicate `{c['rec_id']}` rows, formatted strings in `{c['metric']}`, missing sentinels, and invalid statuses.\n"
                f"- `{theme.sql_db}` (SQLite table `{theme.sql_table}`): entity dimensions keyed by `{c['ent_id']}` (`{c['group']}`, `{c['active']}`).\n"
                f"- `{theme.sql_jsonl}`: JSONL adjustments keyed by `{c['rec_id']}` containing flat offset `{c['flat_adj']}` (if duplicated, keep the LAST line for each `{c['rec_id']}`; treat missing/null as `0.0`).\n\n"
                f"Exact analytical rules:\n"
                f"1. Deduplicate `{theme.sql_csv}` by `{c['rec_id']}`, keeping the row with the latest `{c['updated']}` timestamp.\n"
                f"2. Keep only rows where `{c['status']}` == `{theme.valid_status!r}` and `{c['metric']}` parses to a valid number (strip currency symbols, commas, whitespace, and `{theme.unit_suffix}`).\n"
                f"3. Inner-join `{theme.sql_table}` on `{c['ent_id']}` keeping ONLY rows where `{c['active']}` == 1.\n"
                f"4. Left-join `{theme.sql_jsonl}` on `{c['rec_id']}` and compute `adjusted_metric = parsed_{c['metric']} + {c['flat_adj']}`.\n"
                f"5. Aggregate `adjusted_metric` by calendar month (`YYYY-MM` from `{c['date']}`) and compute chronological month-over-month percentage growth `100.0 * (cur - prev) / prev`.\n"
                f"6. Compute each `{c['group']}`'s percentage share of total `adjusted_metric` (`100.0 * group_total / grand_total`).\n\n"
                f"Deliverable: Write `answer.json` (or include a final ```json``` block) with EXACT keys:\n"
                f"- `deduped_valid_rows` (int)\n"
                f"- `best_month` (str, `YYYY-MM` with highest monthly total)\n"
                f"- `best_month_total` (float)\n"
                f"- `best_growth_month` (str, `YYYY-MM` with highest MoM growth %)\n"
                f"- `highest_mom_growth_pct` (float)\n"
                f"- `group_share_pct` (dict mapping each `{c['group']}` string to its % share float)"
            )
            ref_script = textwrap.dedent(f"""
                import json, re, sqlite3
                import pandas as pd

                df = pd.read_csv({theme.sql_csv!r})
                df = df.sort_values({c['updated']!r}).drop_duplicates(subset=[{c['rec_id']!r}], keep="last")
                df = df[df[{c['status']!r}] == {theme.valid_status!r}].copy()

                def parse_num(v):
                    if pd.isna(v): return None
                    s = str(v).strip()
                    if s in ("", "N/A", "null", "-", "None"): return None
                    s = re.sub(r"[^0-9.\\-]", "", s)
                    return float(s) if s else None

                df["val_num"] = df[{c['metric']!r}].map(parse_num)
                df = df[df["val_num"].notna()].copy()

                con = sqlite3.connect({theme.sql_db!r})
                dims = pd.read_sql_query('SELECT * FROM "{theme.sql_table}" WHERE "{c['active']}" = 1', con)
                con.close()

                flat_map = {{}}
                with open({theme.sql_jsonl!r}, encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            obj = json.loads(line)
                            flat_map[obj[{c['rec_id']!r}]] = 0.0 if obj.get({c['flat_adj']!r}) is None else float(obj[{c['flat_adj']!r}])

                m = df.merge(dims, on={c['ent_id']!r}, how="inner")
                m["adj_metric"] = m["val_num"] + m[{c['rec_id']!r}].map(lambda k: flat_map.get(k, 0.0))
                m["ym"] = m[{c['date']!r}].str.slice(0, 7)

                mt = m.groupby("ym")["adj_metric"].sum().sort_index()
                best_m = str(mt.idxmax())
                best_m_tot = float(mt.max())
                mom = 100.0 * (mt.diff() / mt.shift(1)).dropna()
                best_g_m = str(mom.idxmax())
                best_g_val = float(mom.max())

                gt = m.groupby({c['group']!r})["adj_metric"].sum()
                grand = float(gt.sum())
                shares = {{str(k): round(100.0 * float(v) / grand, 4) for k, v in sorted(gt.items())}}

                ans = {{
                    "deduped_valid_rows": int(len(m)),
                    "best_month": best_m,
                    "best_month_total": round(best_m_tot, 4),
                    "best_growth_month": best_g_m,
                    "highest_mom_growth_pct": round(best_g_val, 4),
                    "group_share_pct": shares,
                }}
                with open("answer.json", "w", encoding="utf-8") as out:
                    json.dump(ans, out, indent=2)
                print(json.dumps(ans))
            """).strip()

        else:  # segmented_ratio_ranking
            min_records = 5
            valid = []
            for r in canonical_records.values():
                ent = ent_map[r["eid"]]
                if r["status"] != theme.valid_status or r["val"] is None or r["qty"] <= 0 or ent["active"] != 1:
                    continue
                jrec = adj_lookup.get(r["rid"])
                is_flagged = bool(jrec is not None and jrec.get(c["flag"]) == theme.flag_target)
                valid.append((ent["eid"], float(r["val"]), int(r["qty"]), is_flagged))

            if len(valid) < 40:
                continue
            by_ent: dict[str, list[tuple[float, int]]] = {}
            for eid, val, qty, _ in valid:
                by_ent.setdefault(eid, []).append((val, qty))

            qualifying = {
                eid: sum(v for v, _ in lst) / sum(q for _, q in lst)
                for eid, lst in by_ent.items()
                if len(lst) >= min_records
            }
            if len(qualifying) < 4:
                continue
            q_sorted = sorted(qualifying.items(), key=lambda kv: kv[1], reverse=True)
            if (q_sorted[0][1] - q_sorted[1][1]) / max(1e-9, q_sorted[0][1]) < 0.03:
                continue

            overall_rate = sum(v for _, v, _, _ in valid) / sum(q for _, _, q, _ in valid)
            flagged_pct = 100.0 * sum(1 for _, _, _, fl in valid if fl) / len(valid)

            ground_truth = {
                "deduped_valid_rows": len(valid),
                "qualifying_entity_count": len(qualifying),
                "overall_weighted_rate": round(overall_rate, 4),
                "top_rate_entity": q_sorted[0][0],
                "top_rate_value": round(q_sorted[0][1], 4),
                "flagged_share_pct": round(flagged_pct, 4),
            }
            prompt = (
                f"Domain: {theme.display_name} ({theme.org_name})\n"
                f"Task: Weighted-rate entity ranking and event-flag audit.\n\n"
                f"Workspace data files:\n"
                f"- `{theme.sql_csv}`: raw records with duplicate `{c['rec_id']}` rows, formatted strings in `{c['metric']}`, zero/positive `{c['qty']}`, and invalid statuses.\n"
                f"- `{theme.sql_db}` (SQLite table `{theme.sql_table}`): entity dimensions keyed by `{c['ent_id']}` with `{c['active']}`.\n"
                f"- `{theme.sql_jsonl}`: JSONL flags keyed by `{c['rec_id']}` with `{c['flag']}` (if duplicated, keep the LAST occurrence per `{c['rec_id']}`).\n\n"
                f"Exact analytical rules:\n"
                f"1. Deduplicate `{theme.sql_csv}` by `{c['rec_id']}`, keeping the row with the latest `{c['updated']}` timestamp.\n"
                f"2. Keep only rows where `{c['status']}` == `{theme.valid_status!r}`, `{c['qty']}` > 0, and `{c['metric']}` parses cleanly to a float (after stripping currency symbols, commas, whitespace, and `{theme.unit_suffix}`).\n"
                f"3. Inner-join `{theme.sql_table}` on `{c['ent_id']}` keeping ONLY active entities (`{c['active']}` == 1).\n"
                f"4. Compute `overall_weighted_rate = sum(parsed_{c['metric']}) / sum({c['qty']})` across all valid deduped rows.\n"
                f"5. Restrict to entities having at least {min_records} valid deduped rows; compute each qualifying entity's weighted rate `sum(parsed_{c['metric']}) / sum({c['qty']})` and identify the top entity.\n"
                f"6. Compute `flagged_share_pct = 100.0 * count(valid deduped rows whose {c['rec_id']} has {c['flag']} == {theme.flag_target!r} in {theme.sql_jsonl}) / deduped_valid_rows`.\n\n"
                f"Deliverable: Write `answer.json` (or include a final ```json``` block) with EXACT keys:\n"
                f"- `deduped_valid_rows` (int)\n"
                f"- `qualifying_entity_count` (int)\n"
                f"- `overall_weighted_rate` (float)\n"
                f"- `top_rate_entity` (str, `{c['ent_id']}`)\n"
                f"- `top_rate_value` (float)\n"
                f"- `flagged_share_pct` (float)"
            )
            ref_script = textwrap.dedent(f"""
                import json, re, sqlite3
                import pandas as pd

                df = pd.read_csv({theme.sql_csv!r})
                df = df.sort_values({c['updated']!r}).drop_duplicates(subset=[{c['rec_id']!r}], keep="last")
                df = df[(df[{c['status']!r}] == {theme.valid_status!r}) & (df[{c['qty']!r}] > 0)].copy()

                def parse_num(v):
                    if pd.isna(v): return None
                    s = str(v).strip()
                    if s in ("", "N/A", "null", "-", "None"): return None
                    s = re.sub(r"[^0-9.\\-]", "", s)
                    return float(s) if s else None

                df["val_num"] = df[{c['metric']!r}].map(parse_num)
                df = df[df["val_num"].notna()].copy()

                con = sqlite3.connect({theme.sql_db!r})
                dims = pd.read_sql_query('SELECT * FROM "{theme.sql_table}" WHERE "{c['active']}" = 1', con)
                con.close()

                flag_map = {{}}
                with open({theme.sql_jsonl!r}, encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            obj = json.loads(line)
                            flag_map[obj[{c['rec_id']!r}]] = obj.get({c['flag']!r})

                m = df.merge(dims, on={c['ent_id']!r}, how="inner")
                grp = m.groupby({c['ent_id']!r}).agg(cnt=({c['rec_id']!r}, "count"), s_val=("val_num", "sum"), s_qty=({c['qty']!r}, "sum"))
                qual = grp[grp["cnt"] >= {min_records}].copy()
                qual["w_rate"] = qual["s_val"] / qual["s_qty"]
                qual = qual.sort_values("w_rate", ascending=False)

                flagged = m[{c['rec_id']!r}].map(lambda k: flag_map.get(k) == {theme.flag_target!r}).sum()
                ans = {{
                    "deduped_valid_rows": int(len(m)),
                    "qualifying_entity_count": int(len(qual)),
                    "overall_weighted_rate": round(float(m["val_num"].sum() / m[{c['qty']!r}].sum()), 4),
                    "top_rate_entity": str(qual.index[0]),
                    "top_rate_value": round(float(qual["w_rate"].iloc[0]), 4),
                    "flagged_share_pct": round(100.0 * float(flagged) / len(m), 4),
                }}
                with open("answer.json", "w", encoding="utf-8") as out:
                    json.dump(ans, out, indent=2)
                print(json.dumps(ans))
            """).strip()

        return {
            "task_id": f"rd_{split}_sql_analytics_{task_num:03d}",
            "domain": "research_data",
            "family": "sql_analytics",
            "variant": variant,
            "split": split,
            "seed": seed,
            "domain_theme": theme.theme_id,
            "prompt": prompt,
            "workspace_files": {
                theme.sql_csv: csv_text,
                theme.sql_jsonl: jsonl_text,
            },
            "workspace_sqlite": {
                theme.sql_db: sqlite_script,
            },
            "ground_truth": ground_truth,
            "reference_script": ref_script,
        }

    raise RuntimeError(f"Failed to generate clean sql_analytics task for {theme.theme_id}/{variant}")


# ---------------------------------------------------------------------------
# Family 2 Generator: Statistical Hypothesis Testing, Regression & Anomaly Analysis
# ---------------------------------------------------------------------------
def _generate_stats_modeling_task(
    theme: DomainTheme,
    split: str,
    task_num: int,
    base_seed: int,
    variant_idx: int,
) -> dict[str, Any]:
    variants = ("welch_ttest", "mann_whitney_u", "chi2_contingency", "ols_regression", "anomaly_detection")
    variant = variants[variant_idx % len(variants)]
    c = theme.cols
    id_lo, id_hi = theme.id_range
    rec_start = id_lo + 400 + ((task_num * 11) % 150)

    for attempt in range(40):
        seed = base_seed + attempt * 7919
        rng = np.random.default_rng(seed)
        py_rng = random.Random(seed)
        want_sig = (task_num % 2 == 0)

        if variant == "welch_ttest":
            n_total = int(rng.integers(240, 680))
            ctrl_lbl = f"{theme.groups[0]}_CTRL"
            trt_lbl = f"{theme.groups[1]}_TRT"
            hold_lbl = f"{theme.groups[2]}_HOLDOUT"

            base_mean = float(rng.uniform(45.0, 220.0))
            sd_ctrl = float(rng.uniform(8.0, 22.0))
            sd_trt = sd_ctrl * float(rng.uniform(1.15, 1.55))
            effect = (float(rng.uniform(0.45, 0.85)) * sd_ctrl * py_rng.choice([-1, 1])) if want_sig else float(rng.uniform(-0.08, 0.08) * sd_ctrl)

            rows = []
            ctrl_vals, trt_vals = [], []
            for i in range(n_total):
                rid = f"{theme.rec_prefix}-{rec_start + i:04d}"
                r = rng.random()
                if r < 0.44:
                    arm = ctrl_lbl
                    val = round(float(rng.normal(base_mean, sd_ctrl)), 4)
                elif r < 0.88:
                    arm = trt_lbl
                    val = round(float(rng.normal(base_mean + effect, sd_trt)), 4)
                else:
                    arm = hold_lbl
                    val = round(float(rng.normal(base_mean + 25.0, sd_ctrl)), 4)
                missing = rng.random() < 0.04
                rows.append([rid, arm, py_rng.choice(theme.regions), "" if missing else val])
                if not missing:
                    if arm == ctrl_lbl:
                        ctrl_vals.append(val)
                    elif arm == trt_lbl:
                        trt_vals.append(val)

            if len(ctrl_vals) < 40 or len(trt_vals) < 40:
                continue
            t_stat, p_val = sp_stats.ttest_ind(trt_vals, ctrl_vals, equal_var=False)
            t_stat, p_val = float(t_stat), float(p_val)
            if 0.03 <= p_val <= 0.08:
                continue
            if want_sig and p_val >= 0.03:
                continue
            if (not want_sig) and p_val <= 0.08:
                continue

            nt, nc = len(trt_vals), len(ctrl_vals)
            mt, mc = float(np.mean(trt_vals)), float(np.mean(ctrl_vals))
            vt, vc = float(np.var(trt_vals, ddof=1)), float(np.var(ctrl_vals, ddof=1))
            pooled_sd = math.sqrt(((nt - 1) * vt + (nc - 1) * vc) / (nt + nc - 2))
            cohens_d = (mt - mc) / pooled_sd

            csv_text = _csv_from_rows([c["rec_id"], c["ab_arm"], c["region"], c["outcome"]], rows)
            ground_truth = {
                "n_control": nc,
                "n_treatment": nt,
                "mean_control": round(mc, 5),
                "mean_treatment": round(mt, 5),
                "t_stat": round(t_stat, 5),
                "p_value": round(p_val, 6),
                "cohens_d": round(cohens_d, 5),
                "significant_at_005": bool(p_val < 0.05),
            }
            prompt = (
                f"Domain: {theme.display_name} ({theme.org_name})\n"
                f"Task: Two-sample Welch's t-test and effect-size analysis.\n\n"
                f"Dataset: `{theme.stats_csv}` (columns: `{c['rec_id']}`, `{c['ab_arm']}`, `{c['region']}`, `{c['outcome']}`).\n"
                f"Instructions:\n"
                f"1. Filter to `{c['ab_arm']}` in `{{{ctrl_lbl!r}, {trt_lbl!r}}}` (ignore `{hold_lbl!r}`) and drop rows with missing `{c['outcome']}`.\n"
                f"2. Run a two-sided Welch's t-test (`scipy.stats.ttest_ind(treatment, control, equal_var=False)`) so `t_stat` has the sign of `(mean_treatment - mean_control)`.\n"
                f"3. Compute Cohen's d = `(mean_treatment - mean_control) / pooled_sd`, where `pooled_sd = sqrt(((n_t - 1)*var_t + (n_c - 1)*var_c) / (n_t + n_c - 2))` using sample variance (`ddof=1`).\n"
                f"4. Determine whether `p_value < 0.05`.\n\n"
                f"Deliverable: Write `answer.json` (or output a final ```json``` block) with EXACT keys:\n"
                f"`n_control` (int), `n_treatment` (int), `mean_control` (float), `mean_treatment` (float), "
                f"`t_stat` (float), `p_value` (float), `cohens_d` (float), `significant_at_005` (bool)."
            )
            ref_script = textwrap.dedent(f"""
                import json, math
                import numpy as np, pandas as pd
                from scipy import stats

                df = pd.read_csv({theme.stats_csv!r})
                df = df[df[{c['outcome']!r}].notna()]
                ctrl = df[df[{c['ab_arm']!r}] == {ctrl_lbl!r}][{c['outcome']!r}].astype(float).to_numpy()
                trt = df[df[{c['ab_arm']!r}] == {trt_lbl!r}][{c['outcome']!r}].astype(float).to_numpy()
                t_stat, p_val = stats.ttest_ind(trt, ctrl, equal_var=False)
                nt, nc = len(trt), len(ctrl)
                mt, mc = float(np.mean(trt)), float(np.mean(ctrl))
                pooled = math.sqrt(((nt - 1)*float(np.var(trt, ddof=1)) + (nc - 1)*float(np.var(ctrl, ddof=1))) / (nt + nc - 2))
                ans = {{
                    "n_control": int(nc), "n_treatment": int(nt),
                    "mean_control": round(mc, 5), "mean_treatment": round(mt, 5),
                    "t_stat": round(float(t_stat), 5), "p_value": round(float(p_val), 6),
                    "cohens_d": round((mt - mc) / pooled, 5), "significant_at_005": bool(p_val < 0.05),
                }}
                with open("answer.json", "w", encoding="utf-8") as f: json.dump(ans, f, indent=2)
                print(json.dumps(ans))
            """).strip()

        elif variant == "mann_whitney_u":
            n_total = int(rng.integers(240, 620))
            grp_a = f"{theme.groups[0]}_BASE"
            grp_b = f"{theme.groups[1]}_CHAL"
            target_region = theme.regions[0]
            other_region = theme.regions[1]
            mu_a = float(rng.uniform(3.2, 4.4))
            shift = float(rng.uniform(0.28, 0.55) * py_rng.choice([-1, 1])) if want_sig else float(rng.uniform(-0.04, 0.04))

            rows = []
            a_vals, b_vals = [], []
            for i in range(n_total):
                rid = f"{theme.rec_prefix}-{rec_start + i:04d}"
                reg = target_region if rng.random() < 0.78 else other_region
                arm = grp_a if rng.random() < 0.5 else grp_b
                mu = mu_a if arm == grp_a else (mu_a + shift)
                val = round(float(np.exp(rng.normal(mu, 0.65))), 4)
                missing = rng.random() < 0.04
                rows.append([rid, arm, reg, "" if missing else val])
                if not missing and reg == target_region:
                    if arm == grp_a:
                        a_vals.append(val)
                    else:
                        b_vals.append(val)

            if len(a_vals) < 40 or len(b_vals) < 40:
                continue
            u_stat, p_val = sp_stats.mannwhitneyu(b_vals, a_vals, alternative="two-sided")
            u_stat, p_val = float(u_stat), float(p_val)
            if 0.03 <= p_val <= 0.08:
                continue
            if want_sig and p_val >= 0.03:
                continue
            if (not want_sig) and p_val <= 0.08:
                continue

            csv_text = _csv_from_rows([c["rec_id"], c["ab_arm"], c["region"], c["outcome"]], rows)
            ground_truth = {
                "n_group_a": len(a_vals),
                "n_group_b": len(b_vals),
                "median_group_a": round(float(np.median(a_vals)), 5),
                "median_group_b": round(float(np.median(b_vals)), 5),
                "u_stat": round(u_stat, 4),
                "p_value": round(p_val, 6),
                "significant_at_005": bool(p_val < 0.05),
            }
            prompt = (
                f"Domain: {theme.display_name} ({theme.org_name})\n"
                f"Task: Non-parametric Mann-Whitney U test on skewed outcome distribution.\n\n"
                f"Dataset: `{theme.stats_csv}` (columns: `{c['rec_id']}`, `{c['ab_arm']}`, `{c['region']}`, `{c['outcome']}`).\n"
                f"Instructions:\n"
                f"1. Filter to `{c['region']}` == `{target_region!r}` and drop rows with missing `{c['outcome']}`.\n"
                f"2. Let Group A be `{c['ab_arm']}` == `{grp_a!r}` and Group B be `{c['ab_arm']}` == `{grp_b!r}`.\n"
                f"3. Run `scipy.stats.mannwhitneyu(group_b, group_a, alternative='two-sided')` (note exact order: Group B first, Group A second).\n"
                f"4. Compute sample sizes, medians, `u_stat`, `p_value`, and `significant_at_005` (`p_value < 0.05`).\n\n"
                f"Deliverable: Write `answer.json` (or output a final ```json``` block) with EXACT keys:\n"
                f"`n_group_a` (int), `n_group_b` (int), `median_group_a` (float), `median_group_b` (float), "
                f"`u_stat` (float), `p_value` (float), `significant_at_005` (bool)."
            )
            ref_script = textwrap.dedent(f"""
                import json
                import numpy as np, pandas as pd
                from scipy import stats

                df = pd.read_csv({theme.stats_csv!r})
                df = df[(df[{c['region']!r}] == {target_region!r}) & df[{c['outcome']!r}].notna()]
                ga = df[df[{c['ab_arm']!r}] == {grp_a!r}][{c['outcome']!r}].astype(float).to_numpy()
                gb = df[df[{c['ab_arm']!r}] == {grp_b!r}][{c['outcome']!r}].astype(float).to_numpy()
                u_stat, p_val = stats.mannwhitneyu(gb, ga, alternative="two-sided")
                ans = {{
                    "n_group_a": int(len(ga)), "n_group_b": int(len(gb)),
                    "median_group_a": round(float(np.median(ga)), 5), "median_group_b": round(float(np.median(gb)), 5),
                    "u_stat": round(float(u_stat), 4), "p_value": round(float(p_val), 6),
                    "significant_at_005": bool(p_val < 0.05),
                }}
                with open("answer.json", "w", encoding="utf-8") as f: json.dump(ans, f, indent=2)
                print(json.dumps(ans))
            """).strip()

        elif variant == "chi2_contingency":
            n_total = int(rng.integers(300, 720))
            cats = list(theme.groups[:3])
            if want_sig:
                probs = [0.22, 0.36, 0.56]
                py_rng.shuffle(probs)
            else:
                base_p = float(rng.uniform(0.32, 0.45))
                probs = [base_p, base_p + 0.01, base_p - 0.01]

            rows = []
            counts = {g: [0, 0] for g in cats}
            for i in range(n_total):
                rid = f"{theme.rec_prefix}-{rec_start + i:04d}"
                ci = int(rng.integers(0, 3))
                g = cats[ci]
                missing = rng.random() < 0.03
                y = int(rng.random() < probs[ci])
                rows.append([rid, g, py_rng.choice(theme.regions), "" if missing else y])
                if not missing:
                    counts[g][y] += 1

            table = np.array([counts[g] for g in cats], dtype=int)
            if np.any(table < 5):
                continue
            chi2, p_val, dof, _ = sp_stats.chi2_contingency(table, correction=False)
            chi2, p_val, dof = float(chi2), float(p_val), int(dof)
            if 0.03 <= p_val <= 0.08:
                continue
            if want_sig and p_val >= 0.03:
                continue
            if (not want_sig) and p_val <= 0.08:
                continue

            rates = {g: counts[g][1] / sum(counts[g]) for g in cats}
            r_sorted = sorted(rates.items(), key=lambda kv: kv[1], reverse=True)
            if (r_sorted[0][1] - r_sorted[1][1]) < 0.025:
                continue
            total_n = int(table.sum())
            cramers_v = math.sqrt(chi2 / (total_n * (min(table.shape) - 1)))

            csv_text = _csv_from_rows([c["rec_id"], c["group"], c["region"], c["bin_y"]], rows)
            ground_truth = {
                "total_n": total_n,
                "chi2_stat": round(chi2, 5),
                "dof": dof,
                "p_value": round(p_val, 6),
                "cramers_v": round(cramers_v, 5),
                "highest_rate_group": r_sorted[0][0],
                "significant_at_005": bool(p_val < 0.05),
            }
            prompt = (
                f"Domain: {theme.display_name} ({theme.org_name})\n"
                f"Task: Pearson Chi-square contingency test of independence.\n\n"
                f"Dataset: `{theme.stats_csv}` (columns: `{c['rec_id']}`, `{c['group']}`, `{c['region']}`, `{c['bin_y']}`).\n"
                f"Instructions:\n"
                f"1. Drop rows where `{c['bin_y']}` is missing.\n"
                f"2. Build the contingency table of `{c['group']}` vs binary `{c['bin_y']}` (`0`/`1`).\n"
                f"3. Run `scipy.stats.chi2_contingency(table, correction=False)`.\n"
                f"4. Compute Cramér's V = `sqrt(chi2_stat / (total_n * (min(n_rows, n_cols) - 1)))`.\n"
                f"5. Identify `highest_rate_group`: the `{c['group']}` with the highest proportion of `{c['bin_y']} == 1`.\n\n"
                f"Deliverable: Write `answer.json` (or output a final ```json``` block) with EXACT keys:\n"
                f"`total_n` (int), `chi2_stat` (float), `dof` (int), `p_value` (float), "
                f"`cramers_v` (float), `highest_rate_group` (str), `significant_at_005` (bool)."
            )
            ref_script = textwrap.dedent(f"""
                import json, math
                import pandas as pd
                from scipy import stats

                df = pd.read_csv({theme.stats_csv!r})
                df = df[df[{c['bin_y']!r}].notna()].copy()
                df[{c['bin_y']!r}] = df[{c['bin_y']!r}].astype(int)
                ct = pd.crosstab(df[{c['group']!r}], df[{c['bin_y']!r}])
                chi2, p_val, dof, _ = stats.chi2_contingency(ct.to_numpy(), correction=False)
                tot = int(ct.to_numpy().sum())
                cv = math.sqrt(float(chi2) / (tot * (min(ct.shape) - 1)))
                rates = df.groupby({c['group']!r})[{c['bin_y']!r}].mean().sort_values(ascending=False)
                ans = {{
                    "total_n": tot, "chi2_stat": round(float(chi2), 5), "dof": int(dof),
                    "p_value": round(float(p_val), 6), "cramers_v": round(cv, 5),
                    "highest_rate_group": str(rates.index[0]), "significant_at_005": bool(p_val < 0.05),
                }}
                with open("answer.json", "w", encoding="utf-8") as f: json.dump(ans, f, indent=2)
                print(json.dumps(ans))
            """).strip()

        elif variant == "ols_regression":
            n_total = int(rng.integers(240, 640))
            b0 = float(rng.uniform(12.0, 65.0))
            b1 = float(rng.uniform(0.9, 2.6) * py_rng.choice([-1, 1])) if want_sig else float(rng.uniform(-0.04, 0.04))
            b2 = float(rng.uniform(0.6, 2.2) * py_rng.choice([-1, 1]))
            b3 = float(rng.uniform(0.2, 1.1) * py_rng.choice([-1, 1]))
            noise_sd = float(rng.uniform(5.0, 12.0))

            rows = []
            valid_x, valid_y = [], []
            for i in range(n_total):
                rid = f"{theme.rec_prefix}-{rec_start + i:04d}"
                x1 = round(float(rng.normal(20.0, 5.0)), 4)
                x2 = round(float(rng.normal(10.0, 3.0)), 4)
                x3 = round(float(rng.normal(35.0, 8.0)), 4)
                y = round(float(b0 + b1 * x1 + b2 * x2 + b3 * x3 + rng.normal(0.0, noise_sd)), 4)
                miss = rng.random()
                if miss < 0.025:
                    rows.append([rid, "", x2, x3, y])
                elif miss < 0.05:
                    rows.append([rid, x1, x2, x3, ""])
                else:
                    rows.append([rid, x1, x2, x3, y])
                    valid_x.append([x1, x2, x3])
                    valid_y.append(y)

            X = sm.add_constant(np.array(valid_x, dtype=float))
            yv = np.array(valid_y, dtype=float)
            fit = sm.OLS(yv, X).fit()
            p1 = float(fit.pvalues[1])
            if 0.02 <= p1 <= 0.10:
                continue
            if want_sig and p1 >= 0.02:
                continue
            if (not want_sig) and p1 <= 0.10:
                continue

            csv_text = _csv_from_rows([c["rec_id"], c["x1"], c["x2"], c["x3"], c["outcome"]], rows)
            ground_truth = {
                "n_obs": len(valid_y),
                "intercept": round(float(fit.params[0]), 5),
                "coef_x1": round(float(fit.params[1]), 5),
                "coef_x2": round(float(fit.params[2]), 5),
                "coef_x3": round(float(fit.params[3]), 5),
                "r_squared": round(float(fit.rsquared), 5),
                "adj_r_squared": round(float(fit.rsquared_adj), 5),
                "p_value_x1": round(p1, 6),
                "significant_x1_at_005": bool(p1 < 0.05),
            }
            prompt = (
                f"Domain: {theme.display_name} ({theme.org_name})\n"
                f"Task: Multiple Ordinary Least Squares (OLS) regression modeling.\n\n"
                f"Dataset: `{theme.stats_csv}` (columns: `{c['rec_id']}`, `{c['x1']}`, `{c['x2']}`, `{c['x3']}`, `{c['outcome']}`).\n"
                f"Instructions:\n"
                f"1. Drop any row with missing values in `{c['x1']}`, `{c['x2']}`, `{c['x3']}`, or `{c['outcome']}`.\n"
                f"2. Fit OLS linear regression with an intercept: `{c['outcome']} ~ 1 + {c['x1']} + {c['x2']} + {c['x3']}` (e.g. `statsmodels.api.OLS`).\n"
                f"3. Report coefficients (`coef_x1` for `{c['x1']}`, `coef_x2` for `{c['x2']}`, `coef_x3` for `{c['x3']}`), `r_squared`, `adj_r_squared`, two-sided t-test `p_value_x1` for `{c['x1']}`, and `significant_x1_at_005` (`p_value_x1 < 0.05`).\n\n"
                f"Deliverable: Write `answer.json` (or output a final ```json``` block) with EXACT keys:\n"
                f"`n_obs` (int), `intercept` (float), `coef_x1` (float), `coef_x2` (float), `coef_x3` (float), "
                f"`r_squared` (float), `adj_r_squared` (float), `p_value_x1` (float), `significant_x1_at_005` (bool)."
            )
            ref_script = textwrap.dedent(f"""
                import json
                import pandas as pd, statsmodels.api as sm

                df = pd.read_csv({theme.stats_csv!r}).dropna(subset=[{c['x1']!r}, {c['x2']!r}, {c['x3']!r}, {c['outcome']!r}])
                X = sm.add_constant(df[[{c['x1']!r}, {c['x2']!r}, {c['x3']!r}]].astype(float))
                y = df[{c['outcome']!r}].astype(float)
                fit = sm.OLS(y, X).fit()
                p1 = float(fit.pvalues[{c['x1']!r}])
                ans = {{
                    "n_obs": int(len(df)),
                    "intercept": round(float(fit.params["const"]), 5),
                    "coef_x1": round(float(fit.params[{c['x1']!r}]), 5),
                    "coef_x2": round(float(fit.params[{c['x2']!r}]), 5),
                    "coef_x3": round(float(fit.params[{c['x3']!r}]), 5),
                    "r_squared": round(float(fit.rsquared), 5),
                    "adj_r_squared": round(float(fit.rsquared_adj), 5),
                    "p_value_x1": round(p1, 6),
                    "significant_x1_at_005": bool(p1 < 0.05),
                }}
                with open("answer.json", "w", encoding="utf-8") as f: json.dump(ans, f, indent=2)
                print(json.dumps(ans))
            """).strip()

        else:  # anomaly_detection (alternate z-score vs IQR)
            use_zscore = (task_num % 2 == 0)
            n_norm = int(rng.integers(240, 620))
            n_anom = int(rng.integers(6, 14))
            center = float(rng.uniform(80.0, 320.0))
            spread = float(rng.uniform(6.0, 18.0))

            # Draw tightly truncated normal points (within +/- 2.1 sigma) so zero accidental borderline anomalies
            norm_pts = []
            while len(norm_pts) < n_norm:
                v = float(rng.normal(center, spread))
                if abs(v - center) <= 2.1 * spread:
                    norm_pts.append(round(v, 4))

            # Inject well-separated anomalies
            anom_pts = []
            for k in range(n_anom):
                sign = 1.0 if (k % 2 == 0) else -1.0
                mag = (4.8 + k * 0.75 + float(rng.uniform(0.05, 0.2))) * spread
                anom_pts.append(round(center + sign * mag, 4))

            all_vals = norm_pts + anom_pts
            py_rng.shuffle(all_vals)
            rows = []
            valid_pairs: list[tuple[str, float]] = []
            for i, v in enumerate(all_vals):
                rid = f"{theme.rec_prefix}-{rec_start + i:04d}"
                if rng.random() < 0.03 and abs(v - center) < 2.2 * spread:
                    rows.append([rid, py_rng.choice(theme.regions), ""])
                else:
                    rows.append([rid, py_rng.choice(theme.regions), v])
                    valid_pairs.append((rid, v))

            arr = np.array([v for _, v in valid_pairs], dtype=float)
            if use_zscore:
                mu = float(np.mean(arr))
                sd = float(np.std(arr, ddof=1))
                lo, hi = mu - 3.0 * sd, mu + 3.0 * sd
                anoms = [(rid, v, abs(v - mu) / sd) for rid, v in valid_pairs if v < lo or v > hi]
                borderline = any(abs(abs(v - mu) / sd - 3.0) < 0.25 for _, v in valid_pairs)
                method_desc = (
                    "Sample Z-score rule: compute sample mean `mu` and sample standard deviation `sd` (`ddof=1`). "
                    "`lower_bound = mu - 3.0 * sd`, `upper_bound = mu + 3.0 * sd`. A row is anomalous iff `x < lower_bound` or `x > upper_bound`. "
                    "Rank anomalies by descending `|x - mu|`."
                )
            else:
                q1, q3 = float(np.percentile(arr, 25)), float(np.percentile(arr, 75))
                iqr = q3 - q1
                lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
                med = float(np.median(arr))
                anoms = [(rid, v, abs(v - med)) for rid, v in valid_pairs if v < lo or v > hi]
                borderline = any(min(abs(v - lo), abs(v - hi)) < 0.25 * iqr for _, v in valid_pairs)
                method_desc = (
                    "Tukey IQR rule: compute `Q1 = 25th percentile`, `Q3 = 75th percentile` (standard linear interpolation, e.g. `numpy.percentile` / `pandas.Series.quantile`), "
                    "`IQR = Q3 - Q1`, `lower_bound = Q1 - 1.5 * IQR`, `upper_bound = Q3 + 1.5 * IQR`. "
                    "A row is anomalous iff `x < lower_bound` or `x > upper_bound`. "
                    "Rank anomalies by descending distance from the sample median `|x - median|`."
                )

            if borderline or len(anoms) < 4:
                continue
            anoms.sort(key=lambda t: t[2], reverse=True)
            if any((anoms[k][2] - anoms[k + 1][2]) < 0.1 for k in range(3)):
                continue

            csv_text = _csv_from_rows([c["rec_id"], c["region"], c["sensor"]], rows)
            ground_truth = {
                "total_valid_rows": len(valid_pairs),
                "lower_bound": round(lo, 4),
                "upper_bound": round(hi, 4),
                "anomaly_count": len(anoms),
                "anomaly_rate_pct": round(100.0 * len(anoms) / len(valid_pairs), 4),
                "top_3_anomaly_ids": [anoms[0][0], anoms[1][0], anoms[2][0]],
            }
            prompt = (
                f"Domain: {theme.display_name} ({theme.org_name})\n"
                f"Task: Telemetry anomaly detection.\n\n"
                f"Dataset: `{theme.stats_csv}` (columns: `{c['rec_id']}`, `{c['region']}`, `{c['sensor']}`).\n"
                f"Instructions:\n"
                f"1. Drop rows with missing `{c['sensor']}`.\n"
                f"2. Apply the following rule on `{c['sensor']}`: {method_desc}\n"
                f"3. Compute `anomaly_rate_pct = 100.0 * anomaly_count / total_valid_rows` and list the top 3 anomalous `{c['rec_id']}` values.\n\n"
                f"Deliverable: Write `answer.json` (or output a final ```json``` block) with EXACT keys:\n"
                f"`total_valid_rows` (int), `lower_bound` (float), `upper_bound` (float), "
                f"`anomaly_count` (int), `anomaly_rate_pct` (float), `top_3_anomaly_ids` (list of 3 strings)."
            )
            if use_zscore:
                ref_script = textwrap.dedent(f"""
                    import json
                    import numpy as np, pandas as pd

                    df = pd.read_csv({theme.stats_csv!r}).dropna(subset=[{c['sensor']!r}]).copy()
                    vals = df[{c['sensor']!r}].astype(float)
                    mu, sd = float(vals.mean()), float(vals.std(ddof=1))
                    lo, hi = mu - 3.0 * sd, mu + 3.0 * sd
                    anom = df[(vals < lo) | (vals > hi)].copy()
                    anom["dev"] = (anom[{c['sensor']!r}].astype(float) - mu).abs()
                    anom = anom.sort_values("dev", ascending=False)
                    ans = {{
                        "total_valid_rows": int(len(df)), "lower_bound": round(lo, 4), "upper_bound": round(hi, 4),
                        "anomaly_count": int(len(anom)), "anomaly_rate_pct": round(100.0 * len(anom) / len(df), 4),
                        "top_3_anomaly_ids": anom[{c['rec_id']!r}].head(3).astype(str).tolist(),
                    }}
                    with open("answer.json", "w", encoding="utf-8") as f: json.dump(ans, f, indent=2)
                    print(json.dumps(ans))
                """).strip()
            else:
                ref_script = textwrap.dedent(f"""
                    import json
                    import numpy as np, pandas as pd

                    df = pd.read_csv({theme.stats_csv!r}).dropna(subset=[{c['sensor']!r}]).copy()
                    vals = df[{c['sensor']!r}].astype(float)
                    q1, q3 = float(np.percentile(vals, 25)), float(np.percentile(vals, 75))
                    iqr = q3 - q1
                    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
                    med = float(np.median(vals))
                    anom = df[(vals < lo) | (vals > hi)].copy()
                    anom["dev"] = (anom[{c['sensor']!r}].astype(float) - med).abs()
                    anom = anom.sort_values("dev", ascending=False)
                    ans = {{
                        "total_valid_rows": int(len(df)), "lower_bound": round(lo, 4), "upper_bound": round(hi, 4),
                        "anomaly_count": int(len(anom)), "anomaly_rate_pct": round(100.0 * len(anom) / len(df), 4),
                        "top_3_anomaly_ids": anom[{c['rec_id']!r}].head(3).astype(str).tolist(),
                    }}
                    with open("answer.json", "w", encoding="utf-8") as f: json.dump(ans, f, indent=2)
                    print(json.dumps(ans))
                """).strip()

        return {
            "task_id": f"rd_{split}_stats_modeling_{task_num:03d}",
            "domain": "research_data",
            "family": "stats_modeling",
            "variant": variant,
            "split": split,
            "seed": seed,
            "domain_theme": theme.theme_id,
            "prompt": prompt,
            "workspace_files": {
                theme.stats_csv: csv_text,
            },
            "workspace_sqlite": {},
            "ground_truth": ground_truth,
            "reference_script": ref_script,
        }

    raise RuntimeError(f"Failed to generate clean stats_modeling task for {theme.theme_id}/{variant}")


# ---------------------------------------------------------------------------
# Family 3 Generator: Data Cleaning, ETL & Strict JSON-Schema Report Pipeline
# ---------------------------------------------------------------------------
def _generate_etl_pipeline_task(
    theme: DomainTheme,
    split: str,
    task_num: int,
    base_seed: int,
    variant_idx: int,
) -> dict[str, Any]:
    use_lookup_jsonl = (variant_idx % 2 == 1)
    variant = "csv_jsonl_etl" if use_lookup_jsonl else "dirty_csv_etl"
    c = theme.cols
    id_lo, id_hi = theme.id_range
    rec_start = id_lo + 100 + ((task_num * 13) % 180)
    rng = random.Random(base_seed)

    cats = list(theme.groups)
    cat_weights = {g: round(rng.uniform(0.85, 1.35), 2) for g in cats}
    base_year = 2024 if split == "train" else 2025
    base_date = date(base_year, 1, 15)

    # Generate ~95 valid unique base records + ~18 invalid rows + ~14 duplicate rows
    n_valid_unique = rng.randint(84, 108)
    raw_rows: list[list[Any]] = []
    valid_by_id: dict[str, dict[str, Any]] = {}

    for i in range(n_valid_unique):
        rid = f"{theme.rec_prefix}-{rec_start + i:04d}"
        cat = cats[i % len(cats)]
        messy_cat = rng.choice([cat.lower(), f"  {cat.title()} ", f" {cat} ", cat.capitalize()])
        d = base_date + timedelta(days=rng.randint(0, 150))
        d_iso = d.strftime("%Y-%m-%d")
        d_messy = _format_messy_date(d, rng)
        qty = rng.randint(2, 20)
        # Ensure first 6 items per category are non-null so per-group medians are always solid
        is_missing = (i >= len(cats) * 6) and (rng.random() < 0.14)
        metric_val = round(rng.uniform(120.0, 960.0) * (1.0 + 0.15 * cats.index(cat)), 2)
        metric_str = rng.choice(["", "N/A", "null", "-"]) if is_missing else _format_messy_number(metric_val, theme, rng)
        latest_dt = datetime(d.year, d.month, d.day, rng.randint(10, 22), rng.randint(0, 59), rng.randint(0, 59))
        latest_ts = latest_dt.strftime("%Y-%m-%d %H:%M:%S")

        valid_by_id[rid] = {
            "rid": rid,
            "date": d_iso,
            "cat": cat,
            "qty": qty,
            "metric": None if is_missing else metric_val,
            "updated": latest_ts,
        }
        raw_rows.append([rid, d_messy, messy_cat, qty, metric_str, theme.valid_status, latest_ts])

        # Stale duplicate (~16%)
        if rng.random() < 0.16:
            stale_ts = (latest_dt - timedelta(hours=rng.randint(3, 36))).strftime("%Y-%m-%d %H:%M:%S")
            raw_rows.append(
                [
                    rid,
                    d_messy,
                    messy_cat,
                    qty + 1,
                    _format_messy_number(round(metric_val * 0.8, 2), theme, rng),
                    theme.valid_status,
                    stale_ts,
                ]
            )

    # Inject strictly invalid rows (missing ID, invalid status, or qty <= 0)
    n_bad_id = rng.randint(3, 6)
    n_bad_status = rng.randint(5, 9)
    n_bad_qty = rng.randint(4, 7)
    bad_idx = n_valid_unique + 50
    for _ in range(n_bad_id):
        d = base_date + timedelta(days=rng.randint(0, 120))
        raw_rows.append(["", _format_messy_date(d, rng), cats[0], 5, "250.00", theme.valid_status, f"{base_year}-03-01 10:00:00"])
    for k in range(n_bad_status):
        rid = f"{theme.rec_prefix}-{rec_start + bad_idx + k:04d}"
        d = base_date + timedelta(days=rng.randint(0, 120))
        raw_rows.append([rid, _format_messy_date(d, rng), cats[k % len(cats)], 4, "310.00", rng.choice(theme.invalid_statuses), f"{base_year}-03-02 10:00:00"])
    for k in range(n_bad_qty):
        rid = f"{theme.rec_prefix}-{rec_start + bad_idx + 20 + k:04d}"
        d = base_date + timedelta(days=rng.randint(0, 120))
        raw_rows.append([rid, _format_messy_date(d, rng), cats[k % len(cats)], rng.choice([0, -2, -5]), "410.00", theme.valid_status, f"{base_year}-03-03 10:00:00"])

    rng.shuffle(raw_rows)
    raw_headers = [c["rec_id"], c["date"], c["etl_cat"], c["qty"], c["etl_metric"], c["status"], c["updated"]]
    raw_csv_text = _csv_from_rows(raw_headers, raw_rows)

    raw_row_count = len(raw_rows)
    dropped_invalid_count = n_bad_id + n_bad_status + n_bad_qty
    duplicates_removed_count = (raw_row_count - dropped_invalid_count) - len(valid_by_id)

    # Compute per-group medians over valid deduplicated non-null rows
    grp_nonnull: dict[str, list[float]] = {g: [] for g in cats}
    for r in valid_by_id.values():
        if r["metric"] is not None:
            grp_nonnull[r["cat"]].append(float(r["metric"]))
    grp_medians = {g: float(np.median(grp_nonnull[g])) for g in cats}

    # Build cleaned rows sorted ascending by rec_id
    cleaned_rows: list[dict[str, Any]] = []
    imputed_count = 0
    for rid in sorted(valid_by_id.keys()):
        r = valid_by_id[rid]
        if r["metric"] is None:
            m_val = grp_medians[r["cat"]]
            imputed_count += 1
        else:
            m_val = float(r["metric"])
        mult = cat_weights[r["cat"]] if use_lookup_jsonl else 1.0
        score = round((m_val * mult) / float(r["qty"]), 4)
        cleaned_rows.append(
            {
                c["rec_id"]: rid,
                c["date"]: r["date"],
                c["etl_cat"]: r["cat"],
                c["qty"]: int(r["qty"]),
                c["etl_metric"]: round(m_val, 4),
                c["etl_score"]: score,
            }
        )

    cleaned_cols = [c["rec_id"], c["date"], c["etl_cat"], c["qty"], c["etl_metric"], c["etl_score"]]

    # Rollups
    group_rollups = []
    for g in sorted(cats):
        sub = [row for row in cleaned_rows if row[c["etl_cat"]] == g]
        msum = sum(row[c["etl_metric"]] for row in sub)
        group_rollups.append(
            {
                "group": g,
                "row_count": len(sub),
                "imputed_median_used": round(grp_medians[g], 4),
                "metric_sum": round(msum, 4),
                "metric_mean": round(msum / len(sub), 4),
            }
        )

    total_metric = sum(row[c["etl_metric"]] for row in cleaned_rows)
    total_qty = sum(row[c["qty"]] for row in cleaned_rows)
    total_score = sum(row[c["etl_score"]] for row in cleaned_rows)

    report_gt = {
        "pipeline_theme": theme.theme_id,
        "audit": {
            "raw_row_count": raw_row_count,
            "dropped_invalid_count": dropped_invalid_count,
            "duplicates_removed_count": duplicates_removed_count,
            "imputed_value_count": imputed_count,
            "cleaned_row_count": len(cleaned_rows),
        },
        "summary": {
            "total_metric": round(total_metric, 4),
            "mean_metric": round(total_metric / len(cleaned_rows), 4),
            "total_qty": int(total_qty),
            "mean_score": round(total_score / len(cleaned_rows), 4),
        },
        "group_rollups": group_rollups,
    }

    report_schema: dict[str, Any] = {
        "$schema": "http://json-schema.org/draft-07/schema#",
        "type": "object",
        "additionalProperties": False,
        "required": ["pipeline_theme", "audit", "summary", "group_rollups"],
        "properties": {
            "pipeline_theme": {"type": "string", "const": theme.theme_id},
            "audit": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "raw_row_count",
                    "dropped_invalid_count",
                    "duplicates_removed_count",
                    "imputed_value_count",
                    "cleaned_row_count",
                ],
                "properties": {
                    "raw_row_count": {"type": "integer", "minimum": 1},
                    "dropped_invalid_count": {"type": "integer", "minimum": 0},
                    "duplicates_removed_count": {"type": "integer", "minimum": 0},
                    "imputed_value_count": {"type": "integer", "minimum": 0},
                    "cleaned_row_count": {"type": "integer", "minimum": 1},
                },
            },
            "summary": {
                "type": "object",
                "additionalProperties": False,
                "required": ["total_metric", "mean_metric", "total_qty", "mean_score"],
                "properties": {
                    "total_metric": {"type": "number"},
                    "mean_metric": {"type": "number"},
                    "total_qty": {"type": "integer", "minimum": 1},
                    "mean_score": {"type": "number"},
                },
            },
            "group_rollups": {
                "type": "array",
                "minItems": len(cats),
                "maxItems": len(cats),
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["group", "row_count", "imputed_median_used", "metric_sum", "metric_mean"],
                    "properties": {
                        "group": {"type": "string", "enum": sorted(cats)},
                        "row_count": {"type": "integer", "minimum": 1},
                        "imputed_median_used": {"type": "number"},
                        "metric_sum": {"type": "number"},
                        "metric_mean": {"type": "number"},
                    },
                },
            },
        },
    }
    jsonschema.validate(report_gt, report_schema)

    ids_sha256 = hashlib.sha256("\n".join(row[c["rec_id"]] for row in cleaned_rows).encode("utf-8")).hexdigest()
    dates_sha256 = hashlib.sha256("\n".join(row[c["date"]] for row in cleaned_rows).encode("utf-8")).hexdigest()
    cat_counts = {g: sum(1 for row in cleaned_rows if row[c["etl_cat"]] == g) for g in sorted(cats)}

    workspace_files: dict[str, str] = {
        theme.etl_csv: raw_csv_text,
        "schema.json": json.dumps(report_schema, indent=2) + "\n",
    }

    if use_lookup_jsonl:
        lookup_lines = [
            json.dumps({c["etl_cat"]: g, "tier_multiplier": cat_weights[g]})
            for g in sorted(cats)
        ]
        workspace_files[theme.etl_jsonl] = "\n".join(lookup_lines) + "\n"
        score_rule = (
            f"Join with `{theme.etl_jsonl}` on normalized `{c['etl_cat']}` to obtain `tier_multiplier`, "
            f"then compute `{c['etl_score']} = round((imputed_{c['etl_metric']} * tier_multiplier) / {c['qty']}, 4)`."
        )
    else:
        score_rule = f"Compute `{c['etl_score']} = round(imputed_{c['etl_metric']} / {c['qty']}, 4)`."

    etl_spec = textwrap.dedent(f"""
        # ETL & Strict Schema Pipeline Specification ({theme.display_name})

        ## Source Files
        - `{theme.etl_csv}` (dirty source CSV)
        {f'- `{theme.etl_jsonl}` (category multiplier lookup JSONL)' if use_lookup_jsonl else ''}
        - `schema.json` (JSON Schema that `report.json` MUST validate against)

        ## Exact Cleaning & Transformation Order
        1. Load `{theme.etl_csv}`. Record `raw_row_count`.
        2. Drop invalid rows where ANY of the following hold:
           - `{c['rec_id']}` is missing or blank after stripping whitespace
           - `{c['status']}` != `{theme.valid_status}`
           - `{c['qty']}` is missing, non-numeric, or `<= 0`
           Record the number of rows dropped in this step as `dropped_invalid_count`.
        3. Deduplicate remaining rows by `{c['rec_id']}`, keeping the row with the latest `{c['updated']}` timestamp.
           Record the number of duplicate rows removed as `duplicates_removed_count`.
        4. Normalize fields:
           - `{c['etl_cat']}`: strip surrounding whitespace and convert to UPPERCASE.
           - `{c['date']}`: parse mixed date formats (`YYYY-MM-DD`, `YYYY/MM/DD`, `MM-DD-YYYY`) and format as ISO `YYYY-MM-DD`.
           - `{c['etl_metric']}`: strip currency symbols, commas, whitespace, and `{theme.unit_suffix}`; treat `""`, `"N/A"`, `"null"`, `"-"` as missing (`NaN`).
        5. Impute missing `{c['etl_metric']}` values using the median of non-null `{c['etl_metric']}` within the same normalized `{c['etl_cat']}` group (computed over the valid deduplicated rows).
           Record how many missing values were imputed as `imputed_value_count`.
        6. {score_rule}
        7. Sort rows ascending by `{c['rec_id']}` and write `cleaned.csv` with exact columns:
           `{", ".join(cleaned_cols)}`
           (No nulls allowed in any column!)
        8. Write `report.json` conforming strictly to `schema.json`, with `group_rollups` sorted alphabetically by `group`.
    """).strip() + "\n"
    workspace_files["etl_spec.md"] = etl_spec

    prompt = (
        f"Domain: {theme.display_name} ({theme.org_name})\n"
        f"Task: Data Cleaning, ETL & Strict JSON-Schema Report Pipeline.\n\n"
        f"Read `etl_spec.md` and `schema.json`, inspect `{theme.etl_csv}`"
        f"{f' and `{theme.etl_jsonl}`' if use_lookup_jsonl else ''}, and build & run a Python ETL script "
        f"that produces BOTH workspace files:\n"
        f"1. `cleaned.csv` — exact required columns, zero nulls, ISO dates, normalized codes, per-group median imputation, sorted ascending by `{c['rec_id']}`.\n"
        f"2. `report.json` — strictly validates against `schema.json` with exact audit counts, overall summary, and alphabetically sorted `group_rollups`.\n\n"
        f"Verify `report.json` with `jsonschema.validate` and verify `cleaned.csv` before finishing."
    )

    ref_script = textwrap.dedent(f"""
        import json, re
        from datetime import datetime
        import jsonschema, numpy as np, pandas as pd

        df = pd.read_csv({theme.etl_csv!r}, dtype=str, keep_default_na=False)
        raw_count = len(df)

        def valid_qty(v):
            try:
                q = int(float(v.strip()))
                return q if q > 0 else None
            except Exception:
                return None

        df["_rid"] = df[{c['rec_id']!r}].str.strip()
        df["_qty"] = df[{c['qty']!r}].map(valid_qty)
        valid_mask = (df["_rid"] != "") & (df[{c['status']!r}].str.strip() == {theme.valid_status!r}) & df["_qty"].notna()
        dropped_invalid = int((~valid_mask).sum())
        df = df[valid_mask].copy()

        before_dedup = len(df)
        df = df.sort_values({c['updated']!r}).drop_duplicates(subset=["_rid"], keep="last")
        dups_removed = int(before_dedup - len(df))

        df[{c['rec_id']!r}] = df["_rid"]
        df[{c['qty']!r}] = df["_qty"].astype(int)
        df[{c['etl_cat']!r}] = df[{c['etl_cat']!r}].str.strip().str.upper()

        def norm_date(s):
            s = s.strip()
            for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%m-%d-%Y"):
                try:
                    return datetime.strptime(s, fmt).strftime("%Y-%m-%d")
                except ValueError:
                    pass
            raise ValueError(f"Bad date: {{s}}")

        def parse_metric(s):
            s = s.strip()
            if s in ("", "N/A", "null", "-", "None"): return np.nan
            s = re.sub(r"[^0-9.\\-]", "", s)
            return float(s) if s else np.nan

        df[{c['date']!r}] = df[{c['date']!r}].map(norm_date)
        df[{c['etl_metric']!r}] = df[{c['etl_metric']!r}].map(parse_metric)

        medians = df.groupby({c['etl_cat']!r})[{c['etl_metric']!r}].median().to_dict()
        missing_mask = df[{c['etl_metric']!r}].isna()
        imputed_count = int(missing_mask.sum())
        df.loc[missing_mask, {c['etl_metric']!r}] = df.loc[missing_mask, {c['etl_cat']!r}].map(medians)

        mult_map = {{}}
        if {use_lookup_jsonl!r}:
            with open({theme.etl_jsonl!r}, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        o = json.loads(line)
                        mult_map[o[{c['etl_cat']!r}]] = float(o["tier_multiplier"])

        df["_mult"] = df[{c['etl_cat']!r}].map(lambda g: mult_map.get(g, 1.0))
        df[{c['etl_score']!r}] = ((df[{c['etl_metric']!r}] * df["_mult"]) / df[{c['qty']!r}]).round(4)
        df[{c['etl_metric']!r}] = df[{c['etl_metric']!r}].round(4)

        cols = {cleaned_cols!r}
        out_df = df[cols].sort_values({c['rec_id']!r}).reset_index(drop=True)
        out_df.to_csv("cleaned.csv", index=False)

        rollups = []
        for g in sorted(out_df[{c['etl_cat']!r}].unique()):
            sub = out_df[out_df[{c['etl_cat']!r}] == g]
            rollups.append({{
                "group": str(g),
                "row_count": int(len(sub)),
                "imputed_median_used": round(float(medians[g]), 4),
                "metric_sum": round(float(sub[{c['etl_metric']!r}].sum()), 4),
                "metric_mean": round(float(sub[{c['etl_metric']!r}].mean()), 4),
            }})

        report = {{
            "pipeline_theme": {theme.theme_id!r},
            "audit": {{
                "raw_row_count": int(raw_count),
                "dropped_invalid_count": int(dropped_invalid),
                "duplicates_removed_count": int(dups_removed),
                "imputed_value_count": int(imputed_count),
                "cleaned_row_count": int(len(out_df)),
            }},
            "summary": {{
                "total_metric": round(float(out_df[{c['etl_metric']!r}].sum()), 4),
                "mean_metric": round(float(out_df[{c['etl_metric']!r}].mean()), 4),
                "total_qty": int(out_df[{c['qty']!r}].sum()),
                "mean_score": round(float(out_df[{c['etl_score']!r}].mean()), 4),
            }},
            "group_rollups": rollups,
        }}
        schema = json.loads(open("schema.json", encoding="utf-8").read())
        jsonschema.validate(report, schema)
        with open("report.json", "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print("ETL OK", len(out_df))
    """).strip()

    return {
        "task_id": f"rd_{split}_etl_pipeline_{task_num:03d}",
        "domain": "research_data",
        "family": "etl_pipeline",
        "variant": variant,
        "split": split,
        "seed": base_seed,
        "domain_theme": theme.theme_id,
        "prompt": prompt,
        "workspace_files": workspace_files,
        "workspace_sqlite": {},
        "ground_truth": {
            "report": report_gt,
            "schema": report_schema,
            "cleaned_csv": {
                "columns": cleaned_cols,
                "row_count": len(cleaned_rows),
                "ids_sha256": ids_sha256,
                "dates_sha256": dates_sha256,
                "cat_counts": cat_counts,
                "col_sums": {
                    c["qty"]: int(total_qty),
                    c["etl_metric"]: round(total_metric, 4),
                    c["etl_score"]: round(total_score, 4),
                },
                "col_means": {
                    c["qty"]: round(total_qty / len(cleaned_rows), 4),
                    c["etl_metric"]: round(total_metric / len(cleaned_rows), 4),
                    c["etl_score"]: round(total_score / len(cleaned_rows), 4),
                },
                "id_col": c["rec_id"],
                "date_col": c["date"],
                "cat_col": c["etl_cat"],
            },
        },
        "reference_script": ref_script,
    }


# ---------------------------------------------------------------------------
# Family 4 Generator: Reproducible Data Visualization (`viz_codegen`)
# ---------------------------------------------------------------------------
def _generate_viz_codegen_task(
    theme: DomainTheme,
    split: str,
    task_num: int,
    base_seed: int,
    variant_idx: int,
) -> dict[str, Any]:
    variants = ("multi_line_trend", "grouped_bar_comparison", "dual_panel_scatter_trend")
    variant = variants[variant_idx % len(variants)]
    c = theme.cols

    for attempt in range(30):
        seed = base_seed + attempt * 7919
        rng = np.random.default_rng(seed)
        py_rng = random.Random(seed)

        series_names = sorted(list(theme.groups))
        base_year = 2024 if split == "train" else 2025
        n_periods = 12 if variant != "grouped_bar_comparison" else 6
        periods = [f"{base_year}-{m:02d}" for m in range(1, n_periods + 1)]

        # Distinct baselines + clear peak
        peak_s = py_rng.choice(series_names)
        peak_p = py_rng.choice(periods[2:])
        rows = []
        series_vals: dict[str, list[float]] = {s: [] for s in series_names}
        all_points: list[tuple[str, str, float, float]] = []

        for s_idx, s in enumerate(series_names):
            base = float(rng.uniform(40.0, 140.0)) + s_idx * 18.0
            slope = float(rng.uniform(-1.5, 4.5))
            for p_idx, p in enumerate(periods):
                aux = round(float(rng.uniform(12.0, 65.0) + p_idx * 1.4), 3)
                val = base + slope * p_idx + 0.85 * aux + float(rng.normal(0.0, 6.5))
                if s == peak_s and p == peak_p:
                    val = base + slope * p_idx + 0.85 * aux + 75.0
                val = round(max(10.0, val), 3)
                rows.append([p, s, val, aux])
                series_vals[s].append(val)
                all_points.append((s, p, val, aux))

        # Check peak has clear separation (>3% over second highest point)
        sorted_pts = sorted(all_points, key=lambda t: t[2], reverse=True)
        if (sorted_pts[0][2] - sorted_pts[1][2]) / max(1e-9, sorted_pts[0][2]) < 0.03:
            continue

        top_s, top_p, top_v, _ = sorted_pts[0]
        totals = {s: round(float(sum(series_vals[s])), 4) for s in series_names}
        means = {s: round(float(np.mean(series_vals[s])), 4) for s in series_names}
        overall_mean = round(float(np.mean([pt[2] for pt in all_points])), 4)

        csv_text = _csv_from_rows([c["viz_period"], c["viz_series"], c["viz_val"], c["viz_aux"]], rows)

        summary_gt: dict[str, Any] = {
            "chart_type": variant,
            "series_labels": series_names,
            "period_count": n_periods,
            "series_totals": totals,
            "series_means": means,
            "overall_peak_series": top_s,
            "overall_peak_period": top_p,
            "overall_peak_value": round(float(top_v), 4),
            "overall_mean": overall_mean,
        }

        extra_spec = ""
        extra_calc = ""
        if variant == "dual_panel_scatter_trend":
            xs = np.array([pt[3] for pt in all_points], dtype=float)
            ys = np.array([pt[2] for pt in all_points], dtype=float)
            lr = sp_stats.linregress(xs, ys)
            summary_gt["ols_slope"] = round(float(lr.slope), 5)
            summary_gt["ols_intercept"] = round(float(lr.intercept), 5)
            summary_gt["r_squared"] = round(float(lr.rvalue ** 2), 5)
            extra_spec = (
                f"- Bottom subplot: scatter plot of `{c['viz_val']}` (y) vs `{c['viz_aux']}` (x) colored by `{c['viz_series']}`, "
                f"overlaid with the overall OLS linear regression trendline.\n"
                f"- Include additional keys in `chart_summary.json`: `ols_slope`, `ols_intercept`, `r_squared` "
                f"(OLS fit of `{c['viz_val']}` on `{c['viz_aux']}` across all rows)."
            )
            extra_calc = textwrap.dedent(f"""
                from scipy import stats as sp_stats
                lr = sp_stats.linregress(df[{c['viz_aux']!r}].astype(float), df[{c['viz_val']!r}].astype(float))
                summary["ols_slope"] = round(float(lr.slope), 5)
                summary["ols_intercept"] = round(float(lr.intercept), 5)
                summary["r_squared"] = round(float(lr.rvalue ** 2), 5)
            """).strip()

        chart_desc = {
            "multi_line_trend": f"Multi-series line chart of `{c['viz_val']}` across `{c['viz_period']}` (one line with markers per `{c['viz_series']}`) plus a horizontal dashed line for `overall_mean`.",
            "grouped_bar_comparison": f"Grouped bar chart of `{c['viz_val']}` across `{c['viz_period']}` grouped by `{c['viz_series']}` with legend, grid, and clear axis labels.",
            "dual_panel_scatter_trend": f"Two-panel vertical figure: top panel shows multi-series lines of `{c['viz_val']}` across `{c['viz_period']}`; bottom panel shows scatter of `{c['viz_val']}` vs `{c['viz_aux']}` with OLS regression line.",
        }[variant]

        spec_md = textwrap.dedent(f"""
            # Reproducible Chart Specification ({theme.display_name})

            ## Input Data
            - `{theme.viz_csv}` with columns `{c['viz_period']}`, `{c['viz_series']}`, `{c['viz_val']}`, `{c['viz_aux']}`.

            ## Required Script: `make_chart.py`
            When executed fresh via `python make_chart.py` with `MPLBACKEND=Agg`, `make_chart.py` MUST:
            1. Generate `chart.png` (at least `figsize=(9, 5)`, `dpi=120`, titled, labeled axes, legend):
               - {chart_desc}
               {extra_spec}
            2. Generate `chart_summary.json` with EXACT keys:
               - `chart_type`: `"{variant}"`
               - `series_labels`: sorted list of unique `{c['viz_series']}` strings
               - `period_count`: integer number of unique `{c['viz_period']}` values
               - `series_totals`: dict mapping each `{c['viz_series']}` to summed `{c['viz_val']}`
               - `series_means`: dict mapping each `{c['viz_series']}` to mean `{c['viz_val']}`
               - `overall_peak_series`: `{c['viz_series']}` of the single highest `{c['viz_val']}` row
               - `overall_peak_period`: `{c['viz_period']}` of the single highest `{c['viz_val']}` row
               - `overall_peak_value`: float maximum `{c['viz_val']}`
               - `overall_mean`: float mean of `{c['viz_val']}` across all rows
               {"- `ols_slope`, `ols_intercept`, `r_squared` (floats)" if variant == "dual_panel_scatter_trend" else ""}
        """).strip() + "\n"

        prompt = (
            f"Domain: {theme.display_name} ({theme.org_name})\n"
            f"Task: Reproducible Matplotlib Visualization & Chart Summary.\n\n"
            f"Read `chart_spec.md` and inspect `{theme.viz_csv}`.\n"
            f"Write a clean, self-contained script `make_chart.py` that produces BOTH `chart.png` (via `matplotlib` `Agg`) "
            f"and `chart_summary.json`, then execute `python make_chart.py` via `run_shell` to verify it runs cleanly.\n"
            f"Note: Final grading deletes `chart.png` and `chart_summary.json` and re-runs `python make_chart.py` fresh in an isolated sandbox!"
        )

        if variant == "multi_line_trend":
            plot_block = textwrap.dedent(f"""
                fig, ax = plt.subplots(figsize=(9, 5), dpi=120)
                for s in series_labels:
                    sub = df[df[{c['viz_series']!r}] == s].sort_values({c['viz_period']!r})
                    ax.plot(sub[{c['viz_period']!r}], sub[{c['viz_val']!r}], marker="o", linewidth=2, label=s)
                ax.axhline(overall_mean, linestyle="--", color="gray", label=f"Mean ({{overall_mean:.1f}})")
                ax.set_title("{theme.display_name} — {c['viz_val']} Trend")
                ax.set_xlabel({c['viz_period']!r})
                ax.set_ylabel({c['viz_val']!r})
                ax.tick_params(axis="x", rotation=45)
                ax.grid(True, alpha=0.3)
                ax.legend()
                fig.tight_layout()
                fig.savefig("chart.png", dpi=120)
                plt.close(fig)
            """).strip()
        elif variant == "grouped_bar_comparison":
            plot_block = textwrap.dedent(f"""
                piv = df.pivot(index={c['viz_period']!r}, columns={c['viz_series']!r}, values={c['viz_val']!r}).sort_index()
                x = np.arange(len(piv.index))
                w = 0.8 / max(1, len(series_labels))
                fig, ax = plt.subplots(figsize=(9, 5), dpi=120)
                for i, s in enumerate(series_labels):
                    ax.bar(x + (i - (len(series_labels) - 1) / 2) * w, piv[s].to_numpy(), width=w, label=s)
                ax.set_xticks(x)
                ax.set_xticklabels(piv.index.tolist(), rotation=30)
                ax.set_title("{theme.display_name} — Grouped {c['viz_val']}")
                ax.set_xlabel({c['viz_period']!r})
                ax.set_ylabel({c['viz_val']!r})
                ax.grid(True, axis="y", alpha=0.3)
                ax.legend()
                fig.tight_layout()
                fig.savefig("chart.png", dpi=120)
                plt.close(fig)
            """).strip()
        else:
            plot_block = textwrap.dedent(f"""
                fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 7.5), dpi=120)
                for s in series_labels:
                    sub = df[df[{c['viz_series']!r}] == s].sort_values({c['viz_period']!r})
                    ax1.plot(sub[{c['viz_period']!r}], sub[{c['viz_val']!r}], marker="o", label=s)
                    ax2.scatter(sub[{c['viz_aux']!r}], sub[{c['viz_val']!r}], alpha=0.8, label=s)
                xs = np.linspace(df[{c['viz_aux']!r}].min(), df[{c['viz_aux']!r}].max(), 50)
                ax2.plot(xs, summary["ols_slope"] * xs + summary["ols_intercept"], color="black", linestyle="--", linewidth=2, label="OLS Fit")
                ax1.set_title("{theme.display_name} — Multi-Series Trend & Regression")
                ax1.set_ylabel({c['viz_val']!r})
                ax1.tick_params(axis="x", rotation=45)
                ax1.grid(True, alpha=0.3)
                ax1.legend()
                ax2.set_xlabel({c['viz_aux']!r})
                ax2.set_ylabel({c['viz_val']!r})
                ax2.grid(True, alpha=0.3)
                ax2.legend()
                fig.tight_layout()
                fig.savefig("chart.png", dpi=120)
                plt.close(fig)
            """).strip()

        ref_make_chart = textwrap.dedent(f"""
            import json
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            import numpy as np
            import pandas as pd

            df = pd.read_csv({theme.viz_csv!r})
            df[{c['viz_val']!r}] = df[{c['viz_val']!r}].astype(float)
            df[{c['viz_aux']!r}] = df[{c['viz_aux']!r}].astype(float)
            series_labels = sorted(df[{c['viz_series']!r}].unique().tolist())
            period_count = int(df[{c['viz_period']!r}].nunique())
            totals = {{s: round(float(df[df[{c['viz_series']!r}] == s][{c['viz_val']!r}].sum()), 4) for s in series_labels}}
            means = {{s: round(float(df[df[{c['viz_series']!r}] == s][{c['viz_val']!r}].mean()), 4) for s in series_labels}}
            peak_row = df.loc[df[{c['viz_val']!r}].idxmax()]
            overall_mean = round(float(df[{c['viz_val']!r}].mean()), 4)

            summary = {{
                "chart_type": {variant!r},
                "series_labels": series_labels,
                "period_count": period_count,
                "series_totals": totals,
                "series_means": means,
                "overall_peak_series": str(peak_row[{c['viz_series']!r}]),
                "overall_peak_period": str(peak_row[{c['viz_period']!r}]),
                "overall_peak_value": round(float(peak_row[{c['viz_val']!r}]), 4),
                "overall_mean": overall_mean,
            }}
        """).strip()
        if extra_calc:
            ref_make_chart += "\n" + extra_calc
        ref_make_chart += "\n" + plot_block + "\n" + textwrap.dedent("""
            with open("chart_summary.json", "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2)
            print("CHART OK")
        """).strip()

        return {
            "task_id": f"rd_{split}_viz_codegen_{task_num:03d}",
            "domain": "research_data",
            "family": "viz_codegen",
            "variant": variant,
            "split": split,
            "seed": seed,
            "domain_theme": theme.theme_id,
            "prompt": prompt,
            "workspace_files": {
                theme.viz_csv: csv_text,
                "chart_spec.md": spec_md,
            },
            "workspace_sqlite": {},
            "ground_truth": summary_gt,
            "reference_script": ref_make_chart,
        }

    raise RuntimeError(f"Failed to generate clean viz_codegen task for {theme.theme_id}/{variant}")


# ---------------------------------------------------------------------------
# Family 5 Generator: Multi-Document Research Synthesis & Fact-Checking
# ---------------------------------------------------------------------------
def _make_rich_memo(
    *,
    doc_id: str,
    title: str,
    memo_date: str,
    author: str,
    dept: str,
    theme: DomainTheme,
    c: dict[str, str],
    section_headings: tuple[str, str, str, str],
    narrative_blocks: list[str],
    claim_block: str,
    table_rows: list[tuple[str, str]],
) -> str:
    table_md = "| Indicator | Reported Figure |\n|---|---|\n" + "\n".join(
        f"| {k} | {v} |" for k, v in table_rows
    )
    parts = [
        f"# [{doc_id}] {title}",
        "",
        f"- **Document ID**: `{doc_id}`",
        f"- **Organization**: {theme.org_name}",
        f"- **Department**: {dept}",
        f"- **Author**: {author}",
        f"- **Date**: {memo_date}",
        "",
        f"## 1. {section_headings[0]}",
        narrative_blocks[0],
        "",
        narrative_blocks[1],
        "",
        f"## 2. {section_headings[1]}",
        narrative_blocks[2],
        "",
        "### Reported Quantitative Findings",
        claim_block,
        "",
        table_md,
        "",
        f"## 3. {section_headings[2]}",
        narrative_blocks[3],
        "",
        f"## 4. {section_headings[3]}",
        narrative_blocks[4],
        "",
    ]
    return "\n".join(parts)


def _generate_research_synthesis_task(
    theme: DomainTheme,
    split: str,
    task_num: int,
    base_seed: int,
    variant_idx: int,
) -> dict[str, Any]:
    variant = "csv_contradiction" if (variant_idx % 2 == 0) else "superseded_addendum_and_csv"
    c = theme.cols
    id_lo, id_hi = theme.id_range

    # Strictly disjoint DOC-NNN numbering across ALL train tasks (101..829) and ALL test tasks (901..999)
    n_docs = 6 + (task_num % 4)  # 6, 7, 8, or 9 memos per task
    if split == "train":
        doc_base = 100 + (task_num - 1) * 10
    else:
        doc_base = 900 + (task_num - 1) * 10
    doc_ids = [f"DOC-{doc_base + i + 1:03d}" for i in range(n_docs)]

    for attempt in range(30):
        seed = base_seed + attempt * 7919
        rng = random.Random(seed)
        np_rng = np.random.default_rng(seed)

        # Build authoritative data/metrics.csv (8 entities x 10 months = 80 rows)
        n_ents = 8
        ent_start = id_lo + 20 + ((task_num * 19) % 120)
        ent_names = rng.sample(theme.entity_nouns, n_ents)
        ent_ids = [f"{theme.ent_prefix}-{ent_start + i:04d}" for i in range(n_ents)]
        base_year = 2024 if split == "train" else 2025
        months = [f"{base_year}-{m:02d}" for m in range(1, 11)]

        # Controlled scales so entity totals are well-separated
        ent_scales = [1.55, 1.32, 1.16, 1.02, 0.91, 0.79, 0.68, 0.56]
        rng.shuffle(ent_scales)

        csv_rows = []
        ent_totals: dict[str, float] = {e: 0.0 for e in ent_ids}
        ent_rates: dict[str, list[float]] = {e: [] for e in ent_ids}
        ent_vols: dict[str, int] = {e: 0 for e in ent_ids}
        all_rates: list[float] = []
        month_totals: dict[str, float] = {m: 0.0 for m in months}

        for e_idx, eid in enumerate(ent_ids):
            grp = theme.groups[e_idx % len(theme.groups)]
            for m in months:
                val = round(float(np_rng.uniform(420.0, 920.0) * ent_scales[e_idx]), 2)
                vol = int(np_rng.integers(25, 140))
                rate = round(float(np_rng.uniform(3.0, 18.0) * (0.85 + 0.08 * e_idx)), 2)
                csv_rows.append([m, eid, grp, val, vol, rate])
                ent_totals[eid] += val
                ent_rates[eid].append(rate)
                ent_vols[eid] += vol
                all_rates.append(rate)
                month_totals[m] += val

        ent_sorted = sorted(ent_totals.items(), key=lambda kv: kv[1], reverse=True)
        if (ent_sorted[0][1] - ent_sorted[1][1]) / max(1e-9, ent_sorted[0][1]) < 0.05:
            continue

        true_overall_total = round(sum(ent_totals.values()), 2)
        true_top_entity = ent_sorted[0][0]
        true_top_entity_total = round(ent_sorted[0][1], 2)
        true_mean_rate = round(float(np.mean(all_rates)), 4)
        csv_text = _csv_from_rows(
            [c["doc_period"], c["doc_entity"], c["doc_group"], c["doc_metric"], c["doc_vol"], c["doc_rate"]],
            csv_rows,
        )

        # Build rich narrative sections (~750-850 real BPE tokens per memo -> 6-9 memos = ~4.8K-7.6K tokens!)
        def _build_narratives(doc_idx: int, focus_ent: str, focus_name: str) -> list[str]:
            note_a = theme.ops_notes[doc_idx % len(theme.ops_notes)]
            note_b = theme.ops_notes[(doc_idx + 1) % len(theme.ops_notes)]
            note_c = theme.ops_notes[(doc_idx + 2) % len(theme.ops_notes)]
            note_d = theme.ops_notes[(doc_idx + 3) % len(theme.ops_notes)]
            dept = theme.departments[doc_idx % len(theme.departments)]
            peer_dept = theme.departments[(doc_idx + 3) % len(theme.departments)]
            reg = theme.regions[doc_idx % len(theme.regions)]
            peer_reg = theme.regions[(doc_idx + 1) % len(theme.regions)]
            grp = theme.groups[doc_idx % len(theme.groups)]
            peer_grp = theme.groups[(doc_idx + 2) % len(theme.groups)]
            peer_ent = ent_ids[(doc_idx + 3) % n_ents]
            peer_name = ent_names[(doc_idx + 3) % n_ents]

            p1 = (
                f"During the {base_year} review cycle, the {dept} team at {theme.org_name} conducted a comprehensive "
                f"assessment covering {reg} operations and the `{grp}` segment, with particular focus on unit `{focus_ent}` "
                f"({focus_name}) alongside peer benchmarks from `{peer_ent}` ({peer_name}). {note_a} Field coordinators "
                f"compiled weekly operational logs together with cross-functional audit checklists to verify end-to-end "
                f"data lineage prior to leadership sign-off. Stakeholders emphasized reconciling automated ingestion feeds "
                f"against manual shift-handover ledgers so quarterly variance attributions remain auditable across every "
                f"participating unit, operational desk, and reporting period."
            )
            p2 = (
                f"Cross-regional coordination between {dept} and {peer_dept} focused on harmonizing intake calendars "
                f"across {reg} and {peer_reg}. {note_d} Working sessions reviewed upstream timestamp normalization, "
                f"deduplication cutoffs, and exception-handling queues to prevent stale drafts from leaking into board "
                f"packets. Analysts documented each intermediate transformation step in version-controlled runbooks, "
                f"noting that unverified slide decks circulated ahead of final monthly close have historically introduced "
                f"avoidable discrepancies when compared against authoritative warehouse tables."
            )
            p3 = (
                f"Operational telemetry reviewed by {dept} highlighted steady baseline execution despite seasonal workload "
                f"shifts across `{theme.groups[(doc_idx + 1) % len(theme.groups)]}` and `{peer_grp}`. "
                f"{note_b} Engineering leads verified schema consistency for `{c['doc_metric']}`, `{c['doc_vol']}`, and "
                f"`{c['doc_rate']}` inside the central warehouse export (`data/metrics.csv`). However, preliminary regional "
                f"decks circulated prior to final reconciliation occasionally relied on unadjusted mid-quarter snapshots, "
                f"underscoring the standing governance mandate to cross-check every published memo figure directly against "
                f"`data/metrics.csv` before accepting any summary claim as final."
            )
            p4 = (
                f"Regional walkthroughs in {reg} and {peer_reg} examined staffing coverage, escalation latency, and "
                f"downstream handoff reliability for `{grp}` workflows. Reviewers observed that `{focus_ent}` maintained "
                f"consistent operational documentation throughout {months[0]}–{months[-1]}, while `{peer_ent}` piloted "
                f"automated exception alerts designed to flag anomalous spikes in `{c['doc_rate']}` within twenty-four "
                f"hours of batch ingestion. Internal auditors noted that qualitative field narratives must remain "
                f"clearly separated from audited quantitative figures so downstream analysts can trace every metric back "
                f"to its exact raw records without ambiguity."
            )
            p5 = (
                f"Looking into the next two quarters, {dept} and {peer_dept} recommend formalizing automated validation "
                f"gates prior to publishing summary memos for {theme.org_name}. {note_c} Risk officers and analytics leads "
                f"scheduled joint calibration reviews for `{focus_ent}`, `{peer_ent}`, and peer units across {reg} to "
                f"tighten turnaround SLAs, retire manual spreadsheet copy-paste steps, enforce immutable document versioning "
                f"whenever policy addenda supersede earlier guidelines, and preserve complete audit traceability across "
                f"all archived internal research briefs."
            )
            return [p1, p2, p3, p4, p5]

        titles = [
            "Executive Annual Performance Briefing",
            "Regional Operations & Capacity Audit",
            "KPI Methodology & Governance Standard",
            "Finance & Unit-Economics Variance Review",
            "Quality Assurance & Reconciliation Post-Mortem",
            "Unit Leaderboard & Partner Performance Digest",
            "Policy Threshold Addendum & Revised Target",
            "External Benchmark & Advisory Compendium",
            "Cross-Regional Readiness & Control Review",
        ]
        headings = (
            "Operational Scope & Context",
            "Audit Findings & Warehouse Reconciliation",
            "Regional & Segment Walkthrough",
            "Forward Recommendations & Governance",
        )

        workspace_files: dict[str, str] = {"data/metrics.csv": csv_text}

        if variant == "csv_contradiction":
            # Pick 2 discrepant docs and 2 accurate audited docs (remaining docs are qualitative context)
            perm = list(range(n_docs))
            rng.shuffle(perm)
            disc_1_i, disc_2_i, acc_1_i, acc_2_i = perm[0], perm[1], perm[2], perm[3]
            disc_1_id, disc_2_id = doc_ids[disc_1_i], doc_ids[disc_2_i]
            acc_1_id, acc_2_id = doc_ids[acc_1_i], doc_ids[acc_2_i]

            # Ensure disc_1 and disc_2 have clearly distinct percentage errors (>10% gap!)
            err1_pct = rng.choice([0.16, -0.15])  # ~15-16% error
            err2_pct = rng.choice([0.34, -0.32])  # ~32-34% error (clearly larger!)
            if rng.random() < 0.5:
                err1_pct, err2_pct = err2_pct, err1_pct
            largest_disc_doc = f"[{disc_1_id}]" if abs(err1_pct) > abs(err2_pct) else f"[{disc_2_id}]"

            ent_a = ent_sorted[1][0]
            ent_a_true = round(ent_sorted[1][1], 2)
            ent_b = ent_sorted[2][0]
            ent_b_true = round(ent_sorted[2][1], 2)
            ent_c = ent_sorted[3][0]
            ent_c_true = round(ent_sorted[3][1], 2)

            wrong_val_1 = round(ent_a_true * (1.0 + err1_pct), 2)
            wrong_val_2 = round(true_mean_rate * (1.0 + err2_pct), 4)

            for i, did in enumerate(doc_ids):
                m_date = f"{base_year}-11-{5 + i * 3:02d}"
                f_ent = ent_ids[i % n_ents]
                f_name = ent_names[i % n_ents]
                narrs = _build_narratives(i, f_ent, f_name)

                if i == disc_1_i:
                    claim = (
                        f"AUDITED METRIC CLAIM: Across all 10 periods in `data/metrics.csv`, cumulative `{c['doc_metric']}` "
                        f"for entity `{ent_a}` totaled **{wrong_val_1:.2f} {theme.unit_suffix}**."
                    )
                    tbl = [
                        (f"Cumulative `{c['doc_metric']}` ({ent_a})", f"{wrong_val_1:.2f} {theme.unit_suffix}"),
                        ("Audit Scope", f"All 10 periods ({months[0]} to {months[-1]})"),
                    ]
                elif i == disc_2_i:
                    claim = (
                        f"AUDITED METRIC CLAIM: Across all rows in `data/metrics.csv`, the overall arithmetic mean of "
                        f"`{c['doc_rate']}` was **{wrong_val_2:.4f}**."
                    )
                    tbl = [
                        (f"Overall Mean `{c['doc_rate']}`", f"{wrong_val_2:.4f}"),
                        ("Row Coverage", f"{len(csv_rows)} records"),
                    ]
                elif i == acc_1_i:
                    claim = (
                        f"AUDITED METRIC CLAIM: Across all 10 periods in `data/metrics.csv`, entity `{ent_b}` achieved a "
                        f"cumulative `{c['doc_metric']}` of **{ent_b_true:.2f} {theme.unit_suffix}**, while overall "
                        f"portfolio `{c['doc_metric']}` summed to **{true_overall_total:.2f} {theme.unit_suffix}**."
                    )
                    tbl = [
                        (f"Cumulative `{c['doc_metric']}` ({ent_b})", f"{ent_b_true:.2f} {theme.unit_suffix}"),
                        (f"Portfolio Total `{c['doc_metric']}`", f"{true_overall_total:.2f} {theme.unit_suffix}"),
                    ]
                elif i == acc_2_i:
                    claim = (
                        f"AUDITED METRIC CLAIM: Across all 10 periods in `data/metrics.csv`, the #1 leading entity by "
                        f"cumulative `{c['doc_metric']}` was **`{true_top_entity}`** with **{true_top_entity_total:.2f} {theme.unit_suffix}**, "
                        f"and entity `{ent_c}` recorded **{ent_c_true:.2f} {theme.unit_suffix}**."
                    )
                    tbl = [
                        (f"Top Entity (`{c['doc_entity']}`)", true_top_entity),
                        (f"Top Entity Total `{c['doc_metric']}`", f"{true_top_entity_total:.2f} {theme.unit_suffix}"),
                        (f"Cumulative `{c['doc_metric']}` ({ent_c})", f"{ent_c_true:.2f} {theme.unit_suffix}"),
                    ]
                else:
                    claim = (
                        f"Qualitative governance update only (no `AUDITED METRIC CLAIM` in this memo). "
                        f"Refer to reconciled warehouse records in `data/metrics.csv` for official entity totals."
                    )
                    tbl = [
                        ("Memo Type", "Qualitative Operational Brief"),
                        ("Target Segment", theme.groups[i % len(theme.groups)]),
                    ]

                workspace_files[f"docs/{did}.md"] = _make_rich_memo(
                    doc_id=did,
                    title=titles[i % len(titles)],
                    memo_date=m_date,
                    author=theme.authors[i % len(theme.authors)],
                    dept=theme.departments[i % len(theme.departments)],
                    theme=theme,
                    c=c,
                    section_headings=headings,
                    narrative_blocks=narrs,
                    claim_block=claim,
                    table_rows=tbl,
                )

            ground_truth = {
                "discrepant_docs": sorted([f"[{disc_1_id}]", f"[{disc_2_id}]"]),
                "accurate_metric_docs": sorted([f"[{acc_1_id}]", f"[{acc_2_id}]"]),
                "largest_discrepancy_doc": largest_disc_doc,
                "true_overall_total": true_overall_total,
                "true_top_entity": true_top_entity,
                "true_top_entity_total": true_top_entity_total,
                "true_mean_rate": true_mean_rate,
            }
            prompt = (
                f"Domain: {theme.display_name} ({theme.org_name})\n"
                f"Task: Multi-document research synthesis and quantitative fact-checking.\n\n"
                f"Workspace contains {n_docs} research memos under `docs/` (`{doc_ids[0]}.md`..`{doc_ids[-1]}.md`) "
                f"PLUS the authoritative raw dataset `data/metrics.csv`.\n\n"
                f"Instructions:\n"
                f"1. Read ALL memos in `docs/` and inspect `data/metrics.csv` using `run_python` or `run_sql`.\n"
                f"2. Identify all memos containing an `AUDITED METRIC CLAIM` and verify EVERY claimed number against `data/metrics.csv`.\n"
                f"3. Exactly 2 memos contain numerical claims that contradict `data/metrics.csv` (`discrepant_docs`), and 2 memos report accurate claims matching `data/metrics.csv` (`accurate_metric_docs`).\n"
                f"4. Determine `largest_discrepancy_doc`: which of the 2 discrepant memos has the larger relative percentage error `|reported - true| / |true|`.\n"
                f"5. Compute the verified ground-truth metrics from `data/metrics.csv`.\n\n"
                f"Deliverable: Write `answer.json` (or include a final ```json``` block) using exact `[DOC-NNN]` citations with EXACT keys:\n"
                f"- `discrepant_docs` (sorted list of 2 strings like `[\"[DOC-101]\", \"[DOC-104]\"]`)\n"
                f"- `accurate_metric_docs` (sorted list of 2 strings like `[\"[DOC-102]\", \"[DOC-105]\"]`)\n"
                f"- `largest_discrepancy_doc` (str, e.g. `\"[DOC-104]\"`)\n"
                f"- `true_overall_total` (float, total sum of `{c['doc_metric']}` in `data/metrics.csv`)\n"
                f"- `true_top_entity` (str, `{c['doc_entity']}` with highest summed `{c['doc_metric']}`)\n"
                f"- `true_top_entity_total` (float)\n"
                f"- `true_mean_rate` (float, arithmetic mean of `{c['doc_rate']}` across all rows in `data/metrics.csv`)"
            )
            ref_script = textwrap.dedent(f"""
                import glob, json, re
                import pandas as pd

                df = pd.read_csv("data/metrics.csv")
                ent_tot = df.groupby({c['doc_entity']!r})[{c['doc_metric']!r}].sum()
                overall_tot = float(df[{c['doc_metric']!r}].sum())
                top_ent = str(ent_tot.idxmax())
                top_ent_tot = float(ent_tot.max())
                mean_rate = float(df[{c['doc_rate']!r}].mean())

                discrepant = []
                accurate = []
                rel_errs = {{}}

                for path in sorted(glob.glob("docs/DOC-*.md")):
                    txt = open(path, encoding="utf-8").read()
                    did = re.search(r"DOC-\\d+", path).group(0)
                    cite = f"[{{did}}]"
                    if "AUDITED METRIC CLAIM:" not in txt:
                        continue
                    line = [ln for ln in txt.splitlines() if "AUDITED METRIC CLAIM:" in ln][0]
                    # Check entity total claim
                    m_ent = re.search(r"entity `([^`]+)` totaled \\*\\*([0-9.]+)", line)
                    m_rate = re.search(r"overall arithmetic mean of `[^`]+` was \\*\\*([0-9.]+)", line)
                    if m_ent:
                        e_id, rep = m_ent.group(1), float(m_ent.group(2))
                        truth = float(ent_tot[e_id])
                        err = abs(rep - truth) / abs(truth)
                        if err > 0.01:
                            discrepant.append(cite)
                            rel_errs[cite] = err
                        else:
                            accurate.append(cite)
                    elif m_rate:
                        rep = float(m_rate.group(1))
                        err = abs(rep - mean_rate) / abs(mean_rate)
                        if err > 0.01:
                            discrepant.append(cite)
                            rel_errs[cite] = err
                        else:
                            accurate.append(cite)
                    else:
                        accurate.append(cite)

                largest = max(rel_errs.items(), key=lambda kv: kv[1])[0]
                ans = {{
                    "discrepant_docs": sorted(discrepant),
                    "accurate_metric_docs": sorted(accurate),
                    "largest_discrepancy_doc": largest,
                    "true_overall_total": round(overall_tot, 2),
                    "true_top_entity": top_ent,
                    "true_top_entity_total": round(top_ent_tot, 2),
                    "true_mean_rate": round(mean_rate, 4),
                }}
                with open("answer.json", "w", encoding="utf-8") as f: json.dump(ans, f, indent=2)
                print(json.dumps(ans))
            """).strip()

        else:  # superseded_addendum_and_csv
            # Pick 3 distinct memos: old policy doc A, newer superseding addendum B, and discrepant metric doc C
            perm = list(range(n_docs))
            rng.shuffle(perm)
            old_i, add_i, disc_i, acc_i = perm[0], perm[1], perm[2], perm[3]
            old_id, add_id, disc_id, acc_id = doc_ids[old_i], doc_ids[add_i], doc_ids[disc_i], doc_ids[acc_i]

            # Choose old threshold vs active threshold so they yield DIFFERENT qualifying_entity_count!
            sorted_vals = [v for _, v in ent_sorted]  # length 8 descending
            old_thresh = round((sorted_vals[4] + sorted_vals[5]) / 2.0, 2)  # 5 entities qualify under old
            active_thresh = round((sorted_vals[2] + sorted_vals[3]) / 2.0, 2)  # 3 entities qualify under active!
            if abs(old_thresh - active_thresh) < 100.0:
                continue
            qual_active = sum(1 for _, v in ent_sorted if v >= active_thresh)
            qual_old = sum(1 for _, v in ent_sorted if v >= old_thresh)
            if qual_active == qual_old:
                continue

            disc_ent = ent_sorted[1][0]
            true_disc_val = round(ent_sorted[1][1], 2)
            wrong_mult = rng.choice([1.22, 1.28, 0.74, 0.79])
            reported_wrong = round(true_disc_val * wrong_mult, 2)
            disc_delta = round(reported_wrong - true_disc_val, 2)

            acc_ent = ent_sorted[0][0]
            acc_val = round(ent_sorted[0][1], 2)

            for i, did in enumerate(doc_ids):
                if i == old_i:
                    m_date = f"{base_year}-11-04"
                elif i == add_i:
                    m_date = f"{base_year}-12-09"
                else:
                    m_date = f"{base_year}-11-{10 + i * 2:02d}"

                f_ent = ent_ids[i % n_ents]
                f_name = ent_names[i % n_ents]
                narrs = _build_narratives(i, f_ent, f_name)

                if i == old_i:
                    claim = (
                        f"POLICY THRESHOLD NOTICE (INITIAL): Under the initial {base_year} qualification policy, "
                        f"an entity (`{c['doc_entity']}`) qualifies for Tier-1 status if its cumulative `{c['doc_metric']}` "
                        f"across all periods in `data/metrics.csv` is at least **{old_thresh:.2f} {theme.unit_suffix}**."
                    )
                    tbl = [
                        ("Policy Status", "Initial Release (Subject to Addendum)"),
                        (f"Minimum Cumulative `{c['doc_metric']}` Threshold", f"{old_thresh:.2f} {theme.unit_suffix}"),
                    ]
                elif i == add_i:
                    claim = (
                        f"SUPERSEDING POLICY ADDENDUM: Effective {m_date}, this addendum explicitly supersedes **[{old_id}]** "
                        f"and revises the active Tier-1 qualification threshold to at least **{active_thresh:.2f} {theme.unit_suffix}** "
                        f"in cumulative `{c['doc_metric']}` across all periods in `data/metrics.csv`."
                    )
                    tbl = [
                        ("Supersedes", f"[{old_id}]"),
                        (f"Active Minimum `{c['doc_metric']}` Threshold", f"{active_thresh:.2f} {theme.unit_suffix}"),
                    ]
                elif i == disc_i:
                    claim = (
                        f"AUDITED METRIC CLAIM: Across all 10 periods in `data/metrics.csv`, cumulative `{c['doc_metric']}` "
                        f"for entity `{disc_ent}` totaled **{reported_wrong:.2f} {theme.unit_suffix}**."
                    )
                    tbl = [
                        (f"Cumulative `{c['doc_metric']}` ({disc_ent})", f"{reported_wrong:.2f} {theme.unit_suffix}"),
                        ("Audit Scope", f"All 10 periods ({months[0]} to {months[-1]})"),
                    ]
                elif i == acc_i:
                    claim = (
                        f"AUDITED METRIC CLAIM: Across all 10 periods in `data/metrics.csv`, top entity `{acc_ent}` "
                        f"recorded cumulative `{c['doc_metric']}` of **{acc_val:.2f} {theme.unit_suffix}**."
                    )
                    tbl = [
                        (f"Cumulative `{c['doc_metric']}` ({acc_ent})", f"{acc_val:.2f} {theme.unit_suffix}"),
                        (f"Portfolio Total `{c['doc_metric']}`", f"{true_overall_total:.2f} {theme.unit_suffix}"),
                    ]
                else:
                    claim = (
                        f"Qualitative operational review (no policy threshold change and no `AUDITED METRIC CLAIM`). "
                        f"Always verify quantitative summaries against `data/metrics.csv`."
                    )
                    tbl = [
                        ("Memo Type", "Qualitative Operational Brief"),
                        ("Focus Region", theme.regions[i % len(theme.regions)]),
                    ]

                workspace_files[f"docs/{did}.md"] = _make_rich_memo(
                    doc_id=did,
                    title=titles[i % len(titles)],
                    memo_date=m_date,
                    author=theme.authors[i % len(theme.authors)],
                    dept=theme.departments[i % len(theme.departments)],
                    theme=theme,
                    c=c,
                    section_headings=headings,
                    narrative_blocks=narrs,
                    claim_block=claim,
                    table_rows=tbl,
                )

            ground_truth = {
                "superseded_doc": f"[{old_id}]",
                "authoritative_addendum_doc": f"[{add_id}]",
                "discrepant_doc": f"[{disc_id}]",
                "active_threshold": active_thresh,
                "qualifying_entity_count": int(qual_active),
                "true_discrepant_metric_value": true_disc_val,
                "reported_wrong_value": reported_wrong,
                "discrepancy_delta": disc_delta,
            }
            prompt = (
                f"Domain: {theme.display_name} ({theme.org_name})\n"
                f"Task: Multi-document policy reconciliation & quantitative fact-checking.\n\n"
                f"Workspace contains {n_docs} research memos under `docs/` (`{doc_ids[0]}.md`..`{doc_ids[-1]}.md`) "
                f"PLUS the authoritative dataset `data/metrics.csv`.\n\n"
                f"Instructions:\n"
                f"1. Read ALL memos in `docs/` and inspect `data/metrics.csv` via `run_python` or `run_sql`.\n"
                f"2. Identify which earlier policy memo (`superseded_doc`) was explicitly superseded by a later addendum (`authoritative_addendum_doc`), and extract the ACTIVE cumulative `{c['doc_metric']}` qualification threshold (`active_threshold`).\n"
                f"3. Using `data/metrics.csv`, count how many `{c['doc_entity']}` units have cumulative `{c['doc_metric']} >= active_threshold` (`qualifying_entity_count`).\n"
                f"4. Audit every memo containing an `AUDITED METRIC CLAIM` against `data/metrics.csv` to pinpoint the single memo (`discrepant_doc`) whose numerical claim contradicts `data/metrics.csv`.\n"
                f"5. Compute `true_discrepant_metric_value`, `reported_wrong_value`, and `discrepancy_delta = reported_wrong_value - true_discrepant_metric_value`.\n\n"
                f"Deliverable: Write `answer.json` (or include a final ```json``` block) using exact `[DOC-NNN]` citations with EXACT keys:\n"
                f"- `superseded_doc` (str, e.g. `\"[DOC-102]\"`)\n"
                f"- `authoritative_addendum_doc` (str)\n"
                f"- `discrepant_doc` (str)\n"
                f"- `active_threshold` (float)\n"
                f"- `qualifying_entity_count` (int)\n"
                f"- `true_discrepant_metric_value` (float)\n"
                f"- `reported_wrong_value` (float)\n"
                f"- `discrepancy_delta` (float)"
            )
            ref_script = textwrap.dedent(f"""
                import glob, json, re
                import pandas as pd

                df = pd.read_csv("data/metrics.csv")
                ent_tot = df.groupby({c['doc_entity']!r})[{c['doc_metric']!r}].sum()

                superseded_doc = None
                addendum_doc = None
                active_thresh = None
                disc_doc = None
                true_disc_val = None
                reported_wrong = None

                for path in sorted(glob.glob("docs/DOC-*.md")):
                    txt = open(path, encoding="utf-8").read()
                    did = re.search(r"DOC-\\d+", path).group(0)
                    cite = f"[{{did}}]"
                    if "SUPERSEDING POLICY ADDENDUM:" in txt:
                        addendum_doc = cite
                        m_sup = re.search(r"supersedes \\*\\*(\\[DOC-\\d+\\])\\*\\*", txt)
                        superseded_doc = m_sup.group(1)
                        m_th = re.search(r"at least \\*\\*([0-9.]+)", txt)
                        active_thresh = float(m_th.group(1))
                    if "AUDITED METRIC CLAIM:" in txt:
                        line = [ln for ln in txt.splitlines() if "AUDITED METRIC CLAIM:" in ln][0]
                        m_ent = re.search(r"entity `([^`]+)` (?:totaled|recorded cumulative `[^`]+` of) \\*\\*([0-9.]+)", line)
                        if m_ent:
                            e_id, rep = m_ent.group(1), float(m_ent.group(2))
                            truth = float(ent_tot[e_id])
                            if abs(rep - truth) / abs(truth) > 0.01:
                                disc_doc = cite
                                true_disc_val = round(truth, 2)
                                reported_wrong = round(rep, 2)

                qual_cnt = int((ent_tot >= active_thresh).sum())
                ans = {{
                    "superseded_doc": superseded_doc,
                    "authoritative_addendum_doc": addendum_doc,
                    "discrepant_doc": disc_doc,
                    "active_threshold": round(active_thresh, 2),
                    "qualifying_entity_count": qual_cnt,
                    "true_discrepant_metric_value": true_disc_val,
                    "reported_wrong_value": reported_wrong,
                    "discrepancy_delta": round(reported_wrong - true_disc_val, 2),
                }}
                with open("answer.json", "w", encoding="utf-8") as f: json.dump(ans, f, indent=2)
                print(json.dumps(ans))
            """).strip()

        return {
            "task_id": f"rd_{split}_research_synthesis_{task_num:03d}",
            "domain": "research_data",
            "family": "research_synthesis",
            "variant": variant,
            "split": split,
            "seed": seed,
            "domain_theme": theme.theme_id,
            "doc_ids": doc_ids,
            "prompt": prompt,
            "workspace_files": workspace_files,
            "workspace_sqlite": {},
            "ground_truth": ground_truth,
            "reference_script": ref_script,
        }

    raise RuntimeError(f"Failed to generate clean research_synthesis task for {theme.theme_id}/{variant}")


# ---------------------------------------------------------------------------
# Dataset Builder & Strict Zero-Overlap Auditor
# ---------------------------------------------------------------------------
def _extract_task_identifiers(task: dict[str, Any]) -> dict[str, set[str]]:
    """Extract all seeds, themes, table/file/col names, entity IDs, and doc IDs from a task."""
    seeds = {str(task["seed"])}
    themes = {str(task["domain_theme"])}
    doc_ids: set[str] = set()
    entity_ids: set[str] = set()
    table_names: set[str] = set()
    col_names: set[str] = set()
    data_files: set[str] = set()

    for rel_path, content in (task.get("workspace_files") or {}).items():
        if rel_path.startswith("docs/DOC-") and rel_path.endswith(".md"):
            doc_ids.add(Path(rel_path).stem)
            continue
        if rel_path.endswith(".csv"):
            if rel_path != "data/metrics.csv":
                data_files.add(rel_path)
            reader = csv.reader(io.StringIO(content))
            header = next(reader, None)
            if header:
                col_names.update(h.strip() for h in header if h.strip())
            for row in reader:
                for cell in row[:2]:
                    if re.fullmatch(r"[A-Z]{3}-\d{4}", cell.strip()):
                        entity_ids.add(cell.strip())
        elif rel_path.endswith(".jsonl"):
            data_files.add(rel_path)
            for line in content.splitlines()[:5]:
                if line.strip():
                    obj = json.loads(line)
                    if isinstance(obj, dict):
                        for k in obj.keys():
                            if k != "tier_multiplier":
                                col_names.add(str(k))

    for rel_db, script in (task.get("workspace_sqlite") or {}).items():
        data_files.add(rel_db)
        for m in re.finditer(r'CREATE TABLE "([^"]+)" \(([^)]+)\)', script):
            table_names.add(m.group(1))
            for col_def in m.group(2).split(","):
                cm = re.search(r'"([^"]+)"', col_def)
                if cm:
                    col_names.add(cm.group(1))
        for m in re.finditer(r"'([A-Z]{3}-\d{4})'", script):
            entity_ids.add(m.group(1))

    return {
        "seeds": seeds,
        "themes": themes,
        "doc_ids": doc_ids,
        "entity_ids": entity_ids,
        "table_names": table_names,
        "col_names": col_names,
        "data_files": data_files,
    }


def check_zero_overlap(train_tasks: Sequence[dict[str, Any]], test_tasks: Sequence[dict[str, Any]]) -> dict[str, int]:
    """Assert STRICT 0% train/test overlap across seeds, themes, tables, columns, files, entity IDs, and doc IDs."""
    keys = ("seeds", "themes", "doc_ids", "entity_ids", "table_names", "col_names", "data_files")
    tr_sets: dict[str, set[str]] = {k: set() for k in keys}
    te_sets: dict[str, set[str]] = {k: set() for k in keys}

    for t in train_tasks:
        ids = _extract_task_identifiers(t)
        for k in keys:
            tr_sets[k].update(ids[k])
    for t in test_tasks:
        ids = _extract_task_identifiers(t)
        for k in keys:
            te_sets[k].update(ids[k])

    overlaps: dict[str, int] = {}
    for k in keys:
        inter = tr_sets[k] & te_sets[k]
        overlaps[k] = len(inter)
        if inter:
            sample = sorted(inter)[:10]
            raise AssertionError(f"STRICT 0% OVERLAP VIOLATION in {k}: {len(inter)} overlapping items, e.g. {sample}")
    return overlaps


def generate_split_tasks(
    split: str,
    counts_by_family: dict[str, int],
) -> list[dict[str, Any]]:
    themes = TRAIN_THEMES if split == "train" else TEST_THEMES
    seed_offset = 10_000 if split == "train" else 90_000

    generators = {
        "sql_analytics": _generate_sql_analytics_task,
        "stats_modeling": _generate_stats_modeling_task,
        "etl_pipeline": _generate_etl_pipeline_task,
        "viz_codegen": _generate_viz_codegen_task,
        "research_synthesis": _generate_research_synthesis_task,
    }

    tasks: list[dict[str, Any]] = []
    for f_idx, family in enumerate(TASK_FAMILIES):
        n_tasks = counts_by_family[family]
        gen_fn = generators[family]
        for i in range(n_tasks):
            theme = themes[(i + f_idx) % len(themes)]
            base_seed = seed_offset + f_idx * 1000 + (i + 1)
            task = gen_fn(theme, split, i + 1, base_seed, i)
            tasks.append(task)
    return tasks


def load_research_data_tasks(path: str | Path) -> list[dict[str, Any]]:
    p = Path(path)
    tasks: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                tasks.append(json.loads(s))
    return tasks


# ---------------------------------------------------------------------------
# Verifiers for All 5 Task Families
# ---------------------------------------------------------------------------
def _verify_json_answer_task(
    task: dict[str, Any],
    ws: ResearchWorkspaceSandbox,
    final_text: str,
) -> tuple[bool, str]:
    """Verify `sql_analytics`, `stats_modeling`, or `research_synthesis` via `answer.json` or final JSON block."""
    gt = task["ground_truth"]
    candidates: list[tuple[str, dict[str, Any]]] = []

    # 1. Check workspace answer.json (or report.json fallback)
    for fname in ("answer.json", "report.json"):
        fp = ws.root / fname
        if fp.is_file():
            try:
                obj = json.loads(fp.read_text(encoding="utf-8"))
                if isinstance(obj, dict):
                    candidates.append((fname, obj))
            except Exception as exc:
                candidates.append((f"{fname} (parse error: {exc})", {}))

    # 2. Check last JSON block extracted from final assistant text
    text_obj = extract_last_json_object(final_text)
    if text_obj is not None:
        candidates.append(("final_message_json", text_obj))

    if not candidates:
        return False, "No valid answer.json or JSON block found in final message."

    errors: list[str] = []
    for src_name, pred in candidates:
        ok, msg = _values_match(pred, gt, rtol=1e-3, atol=1e-4)
        if ok:
            return True, f"Verified via {src_name}"
        errors.append(f"{src_name}: {msg}")
    return False, "; ".join(errors[:2])


def _verify_etl_pipeline_task(
    task: dict[str, Any],
    ws: ResearchWorkspaceSandbox,
) -> tuple[bool, str]:
    """Verify actual workspace `report.json` (jsonschema + values) and `cleaned.csv`."""
    gt = task["ground_truth"]
    report_path = ws.root / "report.json"
    cleaned_path = ws.root / "cleaned.csv"

    if not report_path.is_file():
        return False, "Missing required workspace file: report.json"
    if not cleaned_path.is_file():
        return False, "Missing required workspace file: cleaned.csv"

    # 1. Validate report.json against pristine schema & ground-truth values
    try:
        report_obj = json.loads(report_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, f"Invalid JSON in report.json: {exc}"

    try:
        jsonschema.validate(report_obj, gt["schema"])
    except jsonschema.ValidationError as exc:
        return False, f"report.json failed jsonschema validation: {exc.message}"

    ok_rep, msg_rep = _values_match(report_obj, gt["report"], rtol=1e-3, atol=1e-4)
    if not ok_rep:
        return False, f"report.json value mismatch: {msg_rep}"

    # 2. Validate cleaned.csv exact columns, row count, zero nulls, checksums, sums & means
    csv_gt = gt["cleaned_csv"]
    try:
        df = pd.read_csv(cleaned_path, keep_default_na=True)
    except Exception as exc:
        return False, f"Failed to read cleaned.csv: {exc}"

    expected_cols = csv_gt["columns"]
    if list(df.columns) != expected_cols:
        return False, f"cleaned.csv columns mismatch: expected {expected_cols}, got {list(df.columns)}"

    if len(df) != csv_gt["row_count"]:
        return False, f"cleaned.csv row count mismatch: expected {csv_gt['row_count']}, got {len(df)}"

    null_counts = df.isna().sum()
    if int(null_counts.sum()) > 0:
        bad_cols = {k: int(v) for k, v in null_counts.items() if v > 0}
        return False, f"cleaned.csv contains nulls in required columns: {bad_cols}"

    id_col = csv_gt["id_col"]
    date_col = csv_gt["date_col"]
    cat_col = csv_gt["cat_col"]

    actual_ids_sha = hashlib.sha256("\n".join(df[id_col].astype(str).tolist()).encode("utf-8")).hexdigest()
    if actual_ids_sha != csv_gt["ids_sha256"]:
        return False, "cleaned.csv ID sequence/sort order does not match expected cleaned IDs."

    actual_dates_sha = hashlib.sha256("\n".join(df[date_col].astype(str).tolist()).encode("utf-8")).hexdigest()
    if actual_dates_sha != csv_gt["dates_sha256"]:
        return False, "cleaned.csv normalized ISO dates do not match expected values."

    actual_cat_counts = {str(k): int(v) for k, v in sorted(df[cat_col].astype(str).value_counts().to_dict().items())}
    if actual_cat_counts != csv_gt["cat_counts"]:
        return False, f"cleaned.csv normalized category counts mismatch: expected {csv_gt['cat_counts']}, got {actual_cat_counts}"

    for col_name, exp_sum in csv_gt["col_sums"].items():
        actual_sum = float(df[col_name].astype(float).sum())
        ok_s, msg_s = _values_match(actual_sum, float(exp_sum), rtol=1e-3, atol=1e-4)
        if not ok_s:
            return False, f"cleaned.csv sum({col_name}): {msg_s}"

    for col_name, exp_mean in csv_gt["col_means"].items():
        actual_mean = float(df[col_name].astype(float).mean())
        ok_m, msg_m = _values_match(actual_mean, float(exp_mean), rtol=1e-3, atol=1e-4)
        if not ok_m:
            return False, f"cleaned.csv mean({col_name}): {msg_m}"

    return True, "Verified report.json (jsonschema + values) and cleaned.csv (schema, checksums, zero nulls, aggregates)"


async def _verify_viz_codegen_task(
    task: dict[str, Any],
    ws: ResearchWorkspaceSandbox,
    *,
    timeout_s: float = 15.0,
) -> tuple[bool, str]:
    """Delete chart.png & chart_summary.json, re-run `python make_chart.py` fresh in bwrap, and verify both."""
    script_path = ws.root / "make_chart.py"
    if not script_path.is_file():
        return False, "Missing required workspace file: make_chart.py"

    with tempfile.TemporaryDirectory(prefix="rd_viz_verify_") as vtmp:
        vroot = Path(vtmp).resolve()
        # 1. Restore pristine initial source data files (prevents tampering with CSV!)
        for rel, raw_b in ws._initial_files.items():
            dest = vroot / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(raw_b)

        # 2. Copy agent's Python scripts (make_chart.py + any helper .py), NEVER copying chart.png or chart_summary.json
        current_snap = _snapshot_directory(ws.root)
        for rel, raw_b in current_snap.items():
            if rel in ws._initial_files:
                continue
            if rel in ("chart.png", "chart_summary.json"):
                continue
            if rel.endswith(".py"):
                dest = vroot / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(raw_b)

        # Explicitly guarantee chart.png & chart_summary.json do not exist before execution
        for artifact in ("chart.png", "chart_summary.json"):
            ap = vroot / artifact
            if ap.exists():
                ap.unlink()

        # 3. Execute `python make_chart.py` fresh inside bwrap (MPLBACKEND=Agg)
        if ws._sem is not None:
            async with ws._sem:
                res = await _exec_research_bwrap(
                    vroot,
                    "python make_chart.py",
                    python_env_dir=ws.python_env_dir,
                    bwrap_path=ws.bwrap_path,
                    timeout_s=timeout_s,
                )
        else:
            res = await _exec_research_bwrap(
                vroot,
                "python make_chart.py",
                python_env_dir=ws.python_env_dir,
                bwrap_path=ws.bwrap_path,
                timeout_s=timeout_s,
            )

        if res.timed_out:
            return False, "make_chart.py timed out during fresh bwrap verification."
        if res.returncode != 0:
            err_snip = (res.stderr or res.stdout).strip()[:300]
            return False, f"make_chart.py exited with rc={res.returncode}: {err_snip}"

        # 4. Verify chart.png magic, size, readability & non-constant pixel variance
        png_path = vroot / "chart.png"
        if not png_path.is_file():
            return False, "make_chart.py did not generate chart.png"
        png_bytes = png_path.read_bytes()
        if len(png_bytes) <= 4000:
            return False, f"chart.png too small ({len(png_bytes)} bytes <= 4000)"
        if png_bytes[:8] != b"\x89PNG\r\n\x1a\n":
            return False, "chart.png does not have valid PNG magic header"
        try:
            arr = mpimg.imread(str(png_path))
        except Exception as exc:
            return False, f"matplotlib.image.imread failed on chart.png: {exc}"
        if arr.ndim < 2 or arr.shape[0] < 200 or arr.shape[1] < 300:
            return False, f"chart.png dimensions too small: shape={arr.shape}"
        rgb = arr[..., :3] if arr.ndim == 3 else arr
        pix_std = float(np.std(rgb))
        if pix_std <= 0.02:
            return False, f"chart.png appears blank or constant (pixel std={pix_std:.5f} <= 0.02)"

        # 5. Verify chart_summary.json against exact ground truth
        sum_path = vroot / "chart_summary.json"
        if not sum_path.is_file():
            return False, "make_chart.py did not generate chart_summary.json"
        try:
            pred_summary = json.loads(sum_path.read_text(encoding="utf-8"))
        except Exception as exc:
            return False, f"Invalid JSON in chart_summary.json: {exc}"

        ok, msg = _values_match(pred_summary, task["ground_truth"], rtol=1e-3, atol=1e-4)
        if not ok:
            return False, f"chart_summary.json mismatch: {msg}"

        return True, f"Verified fresh chart.png ({len(png_bytes)}B, shape={tuple(arr.shape)}, std={pix_std:.4f}) & chart_summary.json"


# ---------------------------------------------------------------------------
# ResearchDataEnv (Full Async AgentEnv Protocol)
# ---------------------------------------------------------------------------
class ResearchDataEnv:
    """Multi-turn Personal Research & Data-Analysis Specialist AgentEnv.

    Native tools (`RESEARCH_DATA_TOOL_SCHEMAS`):
      `list_files`, `read_file`, `run_python`, `run_sql`, `write_file`, `run_shell`

    Reward:
      - `1.0` if passed & zero malformed JSON / unknown tool calls
      - `0.92` if passed with >= 1 malformed JSON / unknown tool call
      - `0.0` if failed
    """

    def __init__(
        self,
        *,
        max_turns: int = 10,
        shell_timeout_s: float = 15.0,
        python_timeout_s: float = 15.0,
        sql_timeout_s: float = 12.0,
        verify_timeout_s: float = 15.0,
        max_output_chars: int = 2800,
        max_concurrent: int = 12,
    ) -> None:
        self.max_turns = max_turns
        self.shell_timeout_s = shell_timeout_s
        self.python_timeout_s = python_timeout_s
        self.sql_timeout_s = sql_timeout_s
        self.verify_timeout_s = verify_timeout_s
        self.max_output_chars = max_output_chars
        self._sem = asyncio.Semaphore(max_concurrent)
        self._workspaces: dict[str, ResearchWorkspaceSandbox] = {}
        self._last_texts: dict[str, str] = {}

    def tool_schemas(self, task: dict[str, Any]) -> list[dict[str, Any]]:
        return [json.loads(json.dumps(s)) for s in RESEARCH_DATA_TOOL_SCHEMAS]

    def max_turns_for(self, task: dict[str, Any]) -> int:
        return self.max_turns

    def _ep_key(self, task: dict[str, Any]) -> str:
        return str(task.get("_episode_id") or task.get("task_id") or "default")

    def _get_or_create_workspace(self, task: dict[str, Any]) -> ResearchWorkspaceSandbox:
        key = self._ep_key(task)
        ws = self._workspaces.get(key)
        if ws is None:
            ws = ResearchWorkspaceSandbox(
                files=task.get("workspace_files") or {},
                sqlite_scripts=task.get("workspace_sqlite") or {},
                shell_timeout_s=self.shell_timeout_s,
                python_timeout_s=self.python_timeout_s,
                sql_timeout_s=self.sql_timeout_s,
                max_output_chars=self.max_output_chars,
                semaphore=self._sem,
            )
            self._workspaces[key] = ws
        return ws

    def cleanup(self, task_id: str) -> None:
        self._last_texts.pop(task_id, None)
        ws = self._workspaces.pop(task_id, None)
        if ws is not None:
            ws.cleanup()

    def initial_messages(self, task: dict[str, Any]) -> list[dict[str, str]]:
        ws = self._get_or_create_workspace(task)
        file_list = ws.list_files(".")
        task_prompt = str(task.get("prompt") or "")

        content = (
            "You are a Personal Research & Data-Analysis Specialist working inside an isolated workspace.\n"
            "Available tools: `list_files`, `read_file`, `run_python`, `run_sql`, `write_file`, `run_shell`.\n"
            "Python packages pre-installed: pandas, numpy, scipy, statsmodels, scikit-learn, duckdb, sqlite3, matplotlib, jsonschema.\n\n"
            f"Workspace files:\n{file_list}\n\n"
            f"{task_prompt}\n\n"
            "Workflow guidelines:\n"
            "1. Inspect the workspace files and schemas before computing results.\n"
            "2. Use `run_python` and/or `run_sql` for exact quantitative calculations — never estimate or eyeball numbers.\n"
            "3. Verify all required output files and JSON keys before completing.\n"
            "4. When done, stop calling tools and present your concise final summary (including the final JSON block if applicable)."
        )
        return [{"role": "user", "content": content}]

    async def _verify_episode(
        self,
        task: dict[str, Any],
        ws: ResearchWorkspaceSandbox,
        final_text: str,
    ) -> tuple[float, dict[str, Any]]:
        family = str(task.get("family") or "")
        if family in ("sql_analytics", "stats_modeling", "research_synthesis"):
            passed, details = _verify_json_answer_task(task, ws, final_text)
        elif family == "etl_pipeline":
            passed, details = _verify_etl_pipeline_task(task, ws)
        elif family == "viz_codegen":
            passed, details = await _verify_viz_codegen_task(task, ws, timeout_s=self.verify_timeout_s)
        else:
            passed, details = False, f"Unknown task family: {family!r}"

        bad_tool_calls = ws.stats.malformed_json + ws.stats.unknown_tool
        if passed:
            reward = 1.0 if bad_tool_calls == 0 else 0.92
        else:
            reward = 0.0

        info: dict[str, Any] = {
            "is_correct": passed,
            "reward": reward,
            "family": family,
            "variant": task.get("variant"),
            "domain_theme": task.get("domain_theme"),
            "verify_details": details,
            **ws.stats.to_dict(),
        }
        return reward, info

    async def finalize_async(self, task: dict[str, Any]) -> tuple[float, dict[str, Any]]:
        key = self._ep_key(task)
        ws = self._get_or_create_workspace(task)
        last_text = self._last_texts.get(key, "")
        return await self._verify_episode(task, ws, last_text)

    async def step_async(
        self, task: dict[str, Any], decoded_turn: str, turn_idx: int
    ) -> tuple[list[dict[str, str]] | None, float, bool, dict[str, Any]]:
        key = self._ep_key(task)
        ws = self._get_or_create_workspace(task)
        parsed = parse_inkling_turn(decoded_turn)
        if parsed.text:
            self._last_texts[key] = parsed.text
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

        reward, info = await self._verify_episode(task, ws, parsed.text or self._last_texts.get(key, ""))
        info["turn_idx"] = turn_idx
        return None, reward, True, info

    def step(
        self, task: dict[str, Any], decoded_turn: str, turn_idx: int
    ) -> tuple[list[dict[str, str]] | None, float, bool, dict[str, Any]]:
        return asyncio.run(self.step_async(task, decoded_turn, turn_idx))


# ---------------------------------------------------------------------------
# End-to-End Verification & Self-Test Harness inside bwrap
# ---------------------------------------------------------------------------
async def verify_single_task_in_bwrap(
    env: ResearchDataEnv,
    task: dict[str, Any],
    *,
    check_negative: bool = True,
) -> tuple[bool, bool, str]:
    """Verify inside `bwrap` that the task's reference script PASSES (reward=1.0)
    and an empty/wrong submission FAILS (reward=0.0).
    """
    tid = task["task_id"]
    family = task["family"]

    # 1. Positive test: run reference script inside bwrap via ResearchDataEnv native tools!
    ep_pos = {**task, "_episode_id": f"{tid}__pos"}
    try:
        env.initial_messages(ep_pos)
        if family == "viz_codegen":
            call1 = format_inkling_tool_call("write_file", {"path": "make_chart.py", "content": task["reference_script"]})
            _, _, done1, _ = await env.step_async(ep_pos, call1, 0)
            assert not done1
            call2 = format_inkling_tool_call("run_shell", {"cmd": "python make_chart.py"})
            _, _, done2, _ = await env.step_async(ep_pos, call2, 1)
            assert not done2
            _, rew_pos, done_pos, info_pos = await env.step_async(ep_pos, "Generated chart.png and chart_summary.json.", 2)
        else:
            call1 = format_inkling_tool_call("run_python", {"code": task["reference_script"]})
            _, _, done1, _ = await env.step_async(ep_pos, call1, 0)
            assert not done1
            _, rew_pos, done_pos, info_pos = await env.step_async(ep_pos, "Completed analysis and wrote outputs.", 1)

        pos_ok = bool(done_pos and info_pos.get("is_correct") and abs(rew_pos - 1.0) < 1e-9)
        pos_detail = str(info_pos.get("verify_details", ""))
    finally:
        env.cleanup(ep_pos["_episode_id"])

    if not pos_ok:
        return False, False, f"[{tid}] POS FAILED (rew={rew_pos}): {pos_detail}"

    if not check_negative:
        return True, True, pos_detail

    # 2. Negative tests: empty response AND wrong submission must FAIL with reward == 0.0
    ep_empty = {**task, "_episode_id": f"{tid}__empty"}
    try:
        env.initial_messages(ep_empty)
        _, rew_e, done_e, info_e = await env.step_async(ep_empty, "I cannot solve this.", 0)
        empty_failed = bool(done_e and (not info_e.get("is_correct")) and rew_e == 0.0)
    finally:
        env.cleanup(ep_empty["_episode_id"])

    if not empty_failed:
        return True, False, f"[{tid}] EMPTY UNEXPECTEDLY PASSED!"

    # Corrupted/wrong submission check
    ep_wrong = {**task, "_episode_id": f"{tid}__wrong"}
    try:
        env.initial_messages(ep_wrong)
        if family == "viz_codegen":
            # Blank white PNG + corrupted summary -> MUST fail!
            blank_script = textwrap.dedent("""
                import json, matplotlib
                matplotlib.use("Agg")
                import matplotlib.pyplot as plt
                fig = plt.figure(figsize=(8, 5), dpi=120)
                fig.savefig("chart.png", dpi=120)
                plt.close(fig)
                with open("chart_summary.json", "w") as f:
                    json.dump({"chart_type": "wrong"}, f)
            """).strip()
            call_w = format_inkling_tool_call("write_file", {"path": "make_chart.py", "content": blank_script})
            await env.step_async(ep_wrong, call_w, 0)
            _, rew_w, done_w, info_w = await env.step_async(ep_wrong, "Done.", 1)
        elif family == "etl_pipeline":
            # Invalid report schema + missing cleaned.csv -> MUST fail!
            call_w = format_inkling_tool_call("write_file", {"path": "report.json", "content": '{"bad": true}'})
            await env.step_async(ep_wrong, call_w, 0)
            _, rew_w, done_w, info_w = await env.step_async(ep_wrong, "Done.", 1)
        else:
            # Perturbed numeric/string JSON answer -> MUST fail!
            wrong_gt = json.loads(json.dumps(task["ground_truth"]))
            for k, v in wrong_gt.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    wrong_gt[k] = v + 99999.5
                    break
            _, rew_w, done_w, info_w = await env.step_async(
                ep_wrong,
                f"```json\n{json.dumps(wrong_gt)}\n```",
                0,
            )
        wrong_failed = bool(done_w and (not info_w.get("is_correct")) and rew_w == 0.0)
    finally:
        env.cleanup(ep_wrong["_episode_id"])

    if not wrong_failed:
        return True, False, f"[{tid}] WRONG SUBMISSION UNEXPECTEDLY PASSED!"

    return True, True, pos_detail


async def run_comprehensive_self_test(
    train_tasks: Sequence[dict[str, Any]],
    test_tasks: Sequence[dict[str, Any]],
    *,
    concurrency: int = 8,
    verify_all_tasks: bool = False,
) -> dict[str, Any]:
    """Run thorough bwrap self-tests across all 5 families, tool checks, malformed JSON shaping, and overlap checks."""
    overlaps = check_zero_overlap(train_tasks, test_tasks)
    env = ResearchDataEnv(max_concurrent=concurrency)

    # Select tasks to verify: either ALL 408 tasks, or all 48 test tasks + 25 train tasks (5 per family)
    if verify_all_tasks:
        selected = list(train_tasks) + list(test_tasks)
    else:
        selected = list(test_tasks)
        for fam in TASK_FAMILIES:
            fam_tr = [t for t in train_tasks if t["family"] == fam]
            selected.extend(fam_tr[:5])

    sem_outer = asyncio.Semaphore(concurrency)

    async def _run_one(t: dict[str, Any]) -> tuple[str, str, str, bool, bool, str]:
        async with sem_outer:
            pos_ok, neg_ok, det = await verify_single_task_in_bwrap(env, t, check_negative=True)
            return t["task_id"], t["split"], t["family"], pos_ok, neg_ok, det

    results = await asyncio.gather(*[_run_one(t) for t in selected])
    by_family: dict[str, dict[str, int]] = {f: {"tested": 0, "pos_pass": 0, "neg_fail": 0} for f in TASK_FAMILIES}
    failures: list[str] = []
    for tid, split, fam, pos_ok, neg_ok, det in results:
        by_family[fam]["tested"] += 1
        if pos_ok:
            by_family[fam]["pos_pass"] += 1
        if neg_ok:
            by_family[fam]["neg_fail"] += 1
        if not (pos_ok and neg_ok):
            failures.append(f"{tid} ({split}/{fam}): pos={pos_ok} neg={neg_ok} | {det}")

    # Extra protocol checks:
    # A) Test `run_sql` tool (both DuckDB CSV+SQLite join and direct sqlite3 db_path)
    sql_sample = next(t for t in test_tasks if t["family"] == "sql_analytics")
    ep_sql = {**sql_sample, "_episode_id": "selftest_run_sql"}
    try:
        env.initial_messages(ep_sql)
        db_name = next(iter(sql_sample["workspace_sqlite"].keys()))
        csv_name = next(k for k in sql_sample["workspace_files"].keys() if k.endswith(".csv"))
        c1 = format_inkling_tool_call("run_sql", {"query": "SELECT name FROM sqlite_master WHERE type='table'", "db_path": db_name})
        msgs1, _, done1, _ = await env.step_async(ep_sql, c1, 0)
        assert not done1 and msgs1 and "exit_code=0" in msgs1[0]["content"], f"run_sql sqlite failed: {msgs1}"

        c2 = format_inkling_tool_call("run_sql", {"query": f"SELECT COUNT(*) AS n FROM read_csv_auto('{csv_name}')"})
        msgs2, _, done2, _ = await env.step_async(ep_sql, c2, 1)
        assert not done2 and msgs2 and "exit_code=0" in msgs2[0]["content"], f"run_sql duckdb failed: {msgs2}"

        # B) Test malformed JSON tool call penalty (reward == 0.92 when later answered via final text JSON block!)
        malformed_turn = "<|message_model|>run_python<|content_invoke_tool_json|>{bad json<|end_message|>"
        msgs3, _, done3, _ = await env.step_async(ep_sql, malformed_turn, 2)
        assert not done3 and msgs3 and "Error:" in msgs3[0]["content"]

        # C) Test answering via final assistant message JSON block (without writing answer.json)
        final_text = f"Here is the verified result:\n```json\n{json.dumps(sql_sample['ground_truth'])}\n```"
        _, rew_mal, done_mal, info_mal = await env.step_async(ep_sql, final_text, 3)
        assert done_mal and info_mal["is_correct"] and abs(rew_mal - 0.92) < 1e-9, (
            f"Expected reward=0.92 after malformed tool call, got rew={rew_mal}, info={info_mal}"
        )
    finally:
        env.cleanup(ep_sql["_episode_id"])

    # D) Test `finalize_async` (e.g. budget exhaustion after writing answer.json)
    stats_sample = next(t for t in test_tasks if t["family"] == "stats_modeling")
    ep_fin = {**stats_sample, "_episode_id": "selftest_finalize"}
    try:
        env.initial_messages(ep_fin)
        c1 = format_inkling_tool_call("run_python", {"code": stats_sample["reference_script"]})
        await env.step_async(ep_fin, c1, 0)
        rew_f, info_f = await env.finalize_async(ep_fin)
        assert info_f["is_correct"] and abs(rew_f - 1.0) < 1e-9, f"finalize_async failed: {rew_f}, {info_f}"
    finally:
        env.cleanup(ep_fin["_episode_id"])

    # E) Test viz_codegen anti-tampering (pre-existing chart.png & chart_summary.json deleted before fresh re-run!)
    viz_sample = next(t for t in test_tasks if t["family"] == "viz_codegen")
    ep_viz_cheat = {**viz_sample, "_episode_id": "selftest_viz_anticheat"}
    try:
        env.initial_messages(ep_viz_cheat)
        # Write gold chart_summary.json directly WITHOUT valid make_chart.py -> MUST fail!
        c1 = format_inkling_tool_call("write_file", {"path": "chart_summary.json", "content": json.dumps(viz_sample["ground_truth"])})
        await env.step_async(ep_viz_cheat, c1, 0)
        c2 = format_inkling_tool_call("write_file", {"path": "make_chart.py", "content": "print('noop')\n"})
        await env.step_async(ep_viz_cheat, c2, 1)
        _, rew_c, done_c, info_c = await env.step_async(ep_viz_cheat, "Done.", 2)
        assert done_c and (not info_c["is_correct"]) and rew_c == 0.0, f"viz anti-cheat failed: {rew_c}, {info_c}"
    finally:
        env.cleanup(ep_viz_cheat["_episode_id"])

    if failures:
        raise RuntimeError(f"{len(failures)} self-test task failures:\n" + "\n".join(failures[:15]))

    return {
        "overlaps": overlaps,
        "by_family": by_family,
        "total_tested": len(selected),
        "protocol_checks": "ALL_PASSED (run_sql sqlite+duckdb, malformed=0.92, final_json_block, finalize_async, viz_anticheat)",
    }


async def build_research_data_datasets(
    out_dir: str | Path = DEFAULT_DATA_DIR,
    *,
    concurrency: int = 8,
    verify_all: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Build 360 train (72/family) and 48 test (10,10,10,9,9) tasks, verify in bwrap, and write JSONLs."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    train_counts = {f: 72 for f in TASK_FAMILIES}
    test_counts = {
        "sql_analytics": 10,
        "stats_modeling": 10,
        "etl_pipeline": 10,
        "viz_codegen": 9,
        "research_synthesis": 9,
    }

    t0 = time.time()
    train_tasks = generate_split_tasks("train", train_counts)
    test_tasks = generate_split_tasks("test", test_counts)
    gen_sec = time.time() - t0

    # Strict 0% overlap verification BEFORE writing
    overlaps = check_zero_overlap(train_tasks, test_tasks)

    # Check Family 5 token lengths (4K-14K real BPE tokens across docs/)
    doc_tok_stats: list[int] = []
    try:
        import tiktoken
        _enc = tiktoken.get_encoding("cl100k_base")
    except Exception:
        _enc = None
    for t in train_tasks + test_tasks:
        if t["family"] == "research_synthesis":
            all_docs_text = "\n".join(v for k, v in sorted(t["workspace_files"].items()) if k.startswith("docs/"))
            tok_cnt = len(_enc.encode(all_docs_text)) if _enc is not None else int(len(all_docs_text.split()) * 1.35)
            doc_tok_stats.append(tok_cnt)
            if not (4000 <= tok_cnt <= 14000):
                raise AssertionError(
                    f"{t['task_id']}: research_synthesis docs tokens={tok_cnt} outside [4000, 14000]"
                )

    # Write JSONLs
    train_path = out / "train_research_data.jsonl"
    test_path = out / "test_research_data.jsonl"
    with train_path.open("w", encoding="utf-8") as f:
        for t in train_tasks:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    with test_path.open("w", encoding="utf-8") as f:
        for t in test_tasks:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")

    # Reload timing check
    t_load0 = time.time()
    tr_reloaded = load_research_data_tasks(train_path)
    te_reloaded = load_research_data_tasks(test_path)
    load_sec = time.time() - t_load0

    report = await run_comprehensive_self_test(
        tr_reloaded,
        te_reloaded,
        concurrency=concurrency,
        verify_all_tasks=verify_all,
    )
    report["gen_sec"] = round(gen_sec, 2)
    report["reload_sec"] = round(load_sec, 3)
    report["train_count"] = len(tr_reloaded)
    report["test_count"] = len(te_reloaded)
    report["train_size_mb"] = round(train_path.stat().st_size / (1024 * 1024), 3)
    report["test_size_mb"] = round(test_path.stat().st_size / (1024 * 1024), 3)
    report["total_size_mb"] = round((train_path.stat().st_size + test_path.stat().st_size) / (1024 * 1024), 3)
    report["doc_est_tokens_min_max"] = (min(doc_tok_stats), max(doc_tok_stats))
    report["overlaps"] = overlaps
    return tr_reloaded, te_reloaded, report


def main() -> None:
    p = argparse.ArgumentParser(description="Build and self-test the Personal Research & Data-Analysis RL environment.")
    p.add_argument("--build", action="store_true", help="Generate train (360) & test (48) JSONLs and verify inside bwrap.")
    p.add_argument("--self-test", action="store_true", help="Run bwrap self-test suite on existing JSONLs.")
    p.add_argument("--verify-all", action="store_true", help="Verify ALL 408 tasks inside bwrap (default during --build).")
    p.add_argument("--out-dir", default=str(DEFAULT_DATA_DIR))
    p.add_argument("--concurrency", type=int, default=8)
    args = p.parse_args()

    if not args.build and not args.self_test:
        args.build = True

    if args.build:
        _, _, report = asyncio.run(
            build_research_data_datasets(
                out_dir=args.out_dir,
                concurrency=args.concurrency,
                verify_all=True,
            )
        )
        print(json.dumps(report, indent=2))
    elif args.self_test:
        out = Path(args.out_dir)
        tr = load_research_data_tasks(out / "train_research_data.jsonl")
        te = load_research_data_tasks(out / "test_research_data.jsonl")
        report = asyncio.run(
            run_comprehensive_self_test(
                tr,
                te,
                concurrency=args.concurrency,
                verify_all_tasks=args.verify_all,
            )
        )
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
