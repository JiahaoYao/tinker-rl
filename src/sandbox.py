"""Lightweight bubblewrap (bwrap) Python sandbox for agentic tool-use RL.

Runs untrusted LLM-generated Python snippets with:
  - Read-only filesystem bindings (/usr, /lib, /lib64, conda env)
  - Isolated ephemeral /tmp (tmpfs)
  - Network disabled (--unshare-net)
  - Strict wall-clock timeout and memory/CPU rlimits
  - Output truncation to protect context budgets
"""

from __future__ import annotations

import asyncio
import os
import shutil
import signal
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path


@dataclass
class SandboxResult:
    stdout: str
    stderr: str
    returncode: int
    timed_out: bool

    def format_observation(self, max_chars: int = 1200) -> str:
        if self.timed_out:
            return "[Python execution timed out]"
        parts = []
        if self.stdout.strip():
            parts.append(self.stdout.strip())
        if self.stderr.strip():
            parts.append(f"[stderr]\n{self.stderr.strip()}")
        out = "\n".join(parts) if parts else "(no output)"
        if len(out) > max_chars:
            out = out[:max_chars] + "\n...[truncated]"
        return out


class PythonSandbox:
    """Async bubblewrap-isolated Python code executor (~50ms startup)."""

    def __init__(
        self,
        python_env_dir: str | None = None,
        timeout_s: float = 5.0,
        max_memory_mb: int = 512,
        max_concurrent: int = 16,
    ) -> None:
        self.python_env_dir = python_env_dir or str(Path(sys.executable).parent.parent)
        self.timeout_s = timeout_s
        self.max_memory_mb = max_memory_mb
        self.bwrap_path = shutil.which("bwrap")
        self._sem = asyncio.Semaphore(max_concurrent)

    async def execute(
        self,
        code: str,
        stdin_data: str | None = None,
        *,
        use_pytest: bool = False,
    ) -> SandboxResult:
        async with self._sem:
            return await self._run_code(code, stdin_data=stdin_data, use_pytest=use_pytest)

    async def _run_code(
        self,
        code: str,
        stdin_data: str | None = None,
        *,
        use_pytest: bool = False,
    ) -> SandboxResult:
        # Set soft rlimits in a tiny launcher process before executing user code so that
        # `from __future__ import ...` and exact line numbers in user code always work.
        mem_bytes = self.max_memory_mb * 1024 * 1024
        cpu_secs = max(1, int(self.timeout_s) + 1)

        script_name = "test_run.py" if use_pytest else "run.py"
        stdin_bytes = stdin_data.encode("utf-8") if stdin_data is not None else None

        # Write script into an isolated read-only temp directory instead of `-c`
        # so large test harnesses (e.g. HumanEval+ >128KB) never hit Linux ARG_MAX.
        with tempfile.TemporaryDirectory(prefix="bwrap_py_") as tmpdir:
            script_path = Path(tmpdir) / script_name
            script_path.write_text(code, encoding="utf-8")

            work_target = f"/work/{script_name}" if self.bwrap_path else str(script_path)
            cache_dir = "/tmp/pytest_cache" if self.bwrap_path else f"{tmpdir}/pytest_cache"
            if use_pytest:
                launcher_code = (
                    "import resource, sys, pytest\n"
                    f"resource.setrlimit(resource.RLIMIT_CPU, ({cpu_secs}, {cpu_secs}))\n"
                    f"resource.setrlimit(resource.RLIMIT_AS, ({mem_bytes}, {mem_bytes}))\n"
                    f"sys.exit(pytest.main(['-q', '--tb=short', '--maxfail=1', '-o', 'cache_dir={cache_dir}', {work_target!r}]))\n"
                )
            else:
                launcher_code = (
                    "import resource, runpy\n"
                    f"resource.setrlimit(resource.RLIMIT_CPU, ({cpu_secs}, {cpu_secs}))\n"
                    f"resource.setrlimit(resource.RLIMIT_AS, ({mem_bytes}, {mem_bytes}))\n"
                    f"runpy.run_path({work_target!r}, run_name='__main__')\n"
                )
            launcher_path = Path(tmpdir) / "_launcher.py"
            launcher_path.write_text(launcher_code, encoding="utf-8")

            if self.bwrap_path:
                cmd = [
                    self.bwrap_path,
                    "--ro-bind", "/usr", "/usr",
                    "--ro-bind", "/lib", "/lib",
                    "--ro-bind", "/lib64", "/lib64",
                    "--ro-bind", self.python_env_dir, "/env",
                    "--ro-bind", tmpdir, "/work",
                    "--proc", "/proc",
                    "--dev", "/dev",
                    "--tmpfs", "/tmp",
                    "--unshare-net",
                    "--die-with-parent",
                    "--setenv", "PYTHONDONTWRITEBYTECODE", "1",
                    "--setenv", "OPENBLAS_NUM_THREADS", "1",
                    "--setenv", "OMP_NUM_THREADS", "1",
                    "--setenv", "MKL_NUM_THREADS", "1",
                    "--setenv", "NUMEXPR_NUM_THREADS", "1",
                    "--setenv", "HOME", "/tmp",
                    "--chdir", "/tmp",
                    "/env/bin/python3",
                    "-I",
                    "/work/_launcher.py",
                ]
                proc_env = {"PATH": "/usr/bin:/bin"}
            else:
                cmd = [sys.executable, "-I", str(launcher_path)]
                proc_env = {
                    "PATH": "/usr/bin:/bin",
                    "PYTHONDONTWRITEBYTECODE": "1",
                    "OPENBLAS_NUM_THREADS": "1",
                    "OMP_NUM_THREADS": "1",
                    "MKL_NUM_THREADS": "1",
                    "NUMEXPR_NUM_THREADS": "1",
                }

            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdin=asyncio.subprocess.PIPE if stdin_bytes is not None else asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=proc_env,
                start_new_session=True,
            )
            try:
                stdout_b, stderr_b = await asyncio.wait_for(
                    proc.communicate(input=stdin_bytes), timeout=self.timeout_s
                )
                return SandboxResult(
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
                return SandboxResult(stdout="", stderr="", returncode=-9, timed_out=True)
