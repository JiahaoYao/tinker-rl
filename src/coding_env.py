"""Coding RL Environments & Sandboxed Code Grader using bubblewrap (bwrap).

Provides:
  - `extract_python_code(text)`: strips Inkling2 / `<think>` thinking blocks and extracts
    the final ```python ... ``` (or fallback ``` ... ```) code block without stripping
    meaningful leading indentation.
  - `check_python_syntax(code)`: AST syntax & indentation checker (tracks syntax and
    indentation/tab error rates directly).
  - `grade_code_solution(code, task, sandbox, ...)`: async sandboxed grader supporting:
      * Function-based unit tests (HumanEval+ / MBPP / LeetCode `Solution` + helpers)
      * Pytest-style `def test_*` suites (KodCode — fast built-in runner or sandboxed pytest)
      * Stdin/stdout competitive programming tests (Codeforces / LiveCodeBench / TACO / APPS)
      * Optional partial credit or strict binary verifiable reward (`1.0` if all pass else `0.0`)
  - `CodingSingleTurnEnv` (`--env coding`): single-turn code synthesis with verifiable bwrap reward
  - `CodingMultiTurnEnv` (`--env agentic_coding`): multi-turn write -> run tests -> see exact
    Traceback / AssertionError / Failed IO diff -> fix -> re-test loop
  - `load_code_tasks(data_dir, datasets)`: loads coding datasets from `data/code/{train,test}/`
    and injects missing function-signature stubs (never implementations!) when required by tests.
"""

from __future__ import annotations

import ast
import asyncio
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agentic_tools import (
    NATIVE_CODING_TOOL_SCHEMAS,
    WorkspaceSandbox,
    parse_inkling_turn,
)
from math_grader import strip_thinking
from sandbox import PythonSandbox

_PYTHON_FENCE_RE = re.compile(r"```(?:python|py)\s*\r?\n(.*?)```", re.DOTALL | re.IGNORECASE)
_ANY_FENCE_RE = re.compile(r"```([A-Za-z0-9_+-]*)[ \t]*\r?\n(.*?)```", re.DOTALL)
_NON_PYTHON_LANGS = {
    "bash",
    "sh",
    "shell",
    "zsh",
    "json",
    "yaml",
    "yml",
    "xml",
    "html",
    "css",
    "sql",
    "cpp",
    "c++",
    "c",
    "java",
    "javascript",
    "js",
    "ts",
    "typescript",
    "rust",
    "go",
    "text",
    "txt",
    "plaintext",
    "output",
    "console",
    "diff",
    "markdown",
    "md",
}

# Common stdlib & typing imports expected by HumanEval+, LeetCode, and KodCode harnesses.
CODE_BASE_IMPORTS = """from __future__ import annotations
import bisect
import collections
import copy
import datetime
import functools
import heapq
import io
import itertools
import math
import operator
import os
import random
import re
import string
import sys
from bisect import bisect, bisect_left, bisect_right, insort
from collections import Counter, OrderedDict, defaultdict, deque
from copy import deepcopy
from functools import cache, cmp_to_key, lru_cache, partial, reduce
from heapq import heapify, heappop, heappush, heapreplace, merge, nlargest, nsmallest
from itertools import (
    accumulate,
    chain,
    combinations,
    count,
    cycle,
    groupby,
    islice,
    pairwise,
    permutations,
    product,
    repeat,
    zip_longest,
)
from math import atan2, ceil, comb, factorial, floor, gcd, inf, isqrt, log, log2, log10, pi, prod, sqrt
from operator import itemgetter, or_, sub, xor
from string import ascii_lowercase, ascii_uppercase
from typing import Any, Callable, Deque, Dict, Generator, Iterable, Iterator, List, Optional, Set, Tuple, Union
"""

# Standard LeetCode linked-list & binary-tree structures and test helpers.
LEETCODE_HELPERS = """
class ListNode:
    def __init__(self, val=0, next=None):
        self.val = val
        self.next = next


def is_same_list(l1: Optional[ListNode], l2: Optional[ListNode]) -> bool:
    while l1 and l2:
        if l1.val != l2.val:
            return False
        l1 = l1.next
        l2 = l2.next
    return l1 is None and l2 is None


def list_node(values: List[Any]) -> Optional[ListNode]:
    dummy = ListNode(0)
    current = dummy
    for value in values:
        current.next = ListNode(value)
        current = current.next
    return dummy.next


class TreeNode:
    def __init__(self, val=0, left=None, right=None):
        self.val = val
        self.left = left
        self.right = right


def tree_node(values: List[Any]) -> Optional[TreeNode]:
    if not values:
        return None
    root = TreeNode(values[0])
    queue = deque([root])
    i = 1
    while queue and i < len(values):
        node = queue.popleft()
        if values[i] is not None:
            node.left = TreeNode(values[i])
            queue.append(node.left)
        i += 1
        if i < len(values) and values[i] is not None:
            node.right = TreeNode(values[i])
            queue.append(node.right)
        i += 1
    return root


def is_same_tree(p: Optional[TreeNode], q: Optional[TreeNode]) -> bool:
    if not p and not q:
        return True
    if not p or not q:
        return False
    return p.val == q.val and is_same_tree(p.left, q.left) and is_same_tree(p.right, q.right)
"""

# Fast in-process runner for pytest-free `def test_*()` test suites (avoids ~400ms pytest startup).
_SIMPLE_TEST_FUNC_RUNNER = """
import inspect as _inspect
import sys as _sys
import traceback as _traceback

def _run_discovered_tests():
    _g = globals()
    _test_fns = [
        (_name, _obj)
        for _name, _obj in list(_g.items())
        if _name.startswith("test_") and callable(_obj)
    ]
    if not _test_fns:
        raise RuntimeError("No test_* functions found in test harness")
    for _name, _fn in _test_fns:
        try:
            _sig = _inspect.signature(_fn)
            if len(_sig.parameters) == 0:
                _fn()
        except Exception:
            print(f"FAILED {_name}:", file=_sys.stderr)
            _traceback.print_exc()
            _sys.exit(1)

_run_discovered_tests()
"""

# Runner for unittest.TestCase suites (e.g. BigCodeBench / BigCodeBench-Hard).
_UNITTEST_SUITE_RUNNER = """
import sys as _sys
import unittest as _unittest

def _run_discovered_unittest_cases():
    _loader = _unittest.TestLoader()
    _suite = _unittest.TestSuite()
    _g = globals()
    for _name, _obj in list(_g.items()):
        if isinstance(_obj, type) and issubclass(_obj, _unittest.TestCase) and _obj is not _unittest.TestCase:
            _suite.addTests(_loader.loadTestsFromTestCase(_obj))
    if _suite.countTestCases() == 0:
        raise RuntimeError("No unittest.TestCase methods discovered in test harness")
    _runner = _unittest.TextTestRunner(stream=_sys.stderr, verbosity=2)
    _res = _runner.run(_suite)
    if not _res.wasSuccessful() or _res.testsRun == 0:
        _sys.exit(1)

_run_discovered_unittest_cases()
"""


@dataclass
class CodeGradeResult:
    """Structured result from grading a generated Python solution in bubblewrap."""

    passed: bool
    reward: float
    passed_tests: int
    total_tests: int
    test_kind: str  # "unit_test" | "pytest" | "stdin_stdout" | "no_code" | "syntax_error" | "empty_tests"
    syntax_error: bool = False
    indentation_error: bool = False
    timed_out: bool = False
    feedback: str = ""
    extracted_code: str | None = None

    def to_info(self) -> dict[str, Any]:
        return {
            "is_correct": self.passed,
            "reward": self.reward,
            "passed_tests": self.passed_tests,
            "total_tests": self.total_tests,
            "test_kind": self.test_kind,
            "syntax_error": self.syntax_error,
            "indentation_error": self.indentation_error,
            "timed_out": self.timed_out,
            "no_code": self.extracted_code is None,
            "feedback": self.feedback,
            "pred": self.extracted_code,
        }


def _trim_outer_newlines(code: str) -> str:
    """Strip leading/trailing blank newlines while preserving line-1 indentation."""
    lines = code.splitlines()
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    return "\n".join(lines)


def _extract_from_text(text: str) -> str | None:
    py_blocks = _PYTHON_FENCE_RE.findall(text)
    if py_blocks:
        cleaned = _trim_outer_newlines(py_blocks[-1])
        return cleaned if cleaned else None

    generic_blocks: list[str] = []
    for lang, body in _ANY_FENCE_RE.findall(text):
        lang_norm = lang.strip().lower()
        if lang_norm in ("", "python", "py", "python3"):
            generic_blocks.append(body)
        elif lang_norm not in _NON_PYTHON_LANGS:
            generic_blocks.append(body)
    if generic_blocks:
        cleaned = _trim_outer_newlines(generic_blocks[-1])
        return cleaned if cleaned else None

    return None


def extract_python_code(text: str) -> str | None:
    """Extract the final Python code block after stripping Inkling2 / `<think>` thinking traces.

    Preference order:
      1. Final ```python ... ``` (or ```py ... ```) block in visible non-thinking text
      2. Final generic ``` ... ``` block in visible non-thinking text
      3. If visible text had no code fence and was empty / missing `<|content_text|>` (e.g.
         truncated mid-response), check fenced blocks in full text
      4. If visible text itself looks like raw unfenced Python code (`def `, `class `, `import `,
         `from `), return it directly.
    """
    if not text or not str(text).strip():
        return None

    visible = strip_thinking(text)
    extracted = _extract_from_text(visible)
    if extracted is not None:
        return extracted

    # Only fall back to full raw text if the model never produced a separate final text section
    # (e.g. truncated before closing thinking) or visible text was empty.
    has_explicit_final_text = ("<|content_text|>" in text) or ("</think>" in text)
    if not visible.strip() or not has_explicit_final_text:
        extracted = _extract_from_text(text)
        if extracted is not None:
            return extracted

    # Raw unfenced Python fallback when the visible reply is pure code
    vis_trimmed = _trim_outer_newlines(visible)
    if vis_trimmed:
        first_line = vis_trimmed.splitlines()[0].lstrip()
        if first_line.startswith(("def ", "class ", "import ", "from ", "async def ")):
            return vis_trimmed

    return None


def check_python_syntax(code: str | None) -> tuple[bool, str | None, bool]:
    """Check Python syntax via `ast.parse`.

    Returns:
        `(is_valid, error_message, is_indentation_error)`
    """
    if code is None or not code.strip():
        return False, "Empty or missing Python code.", False
    try:
        ast.parse(code)
        return True, None, False
    except IndentationError as exc:  # includes TabError
        lineno = f" (line {exc.lineno})" if exc.lineno else ""
        return False, f"{type(exc).__name__}: {exc.msg}{lineno}", True
    except SyntaxError as exc:
        lineno = f" (line {exc.lineno})" if exc.lineno else ""
        return False, f"{type(exc).__name__}: {exc.msg}{lineno}", False


def clean_main_block(code: str) -> str:
    """Remove top-level `if __name__ == "__main__":` guards when running function unit tests."""
    lines = code.splitlines()
    out: list[str] = []
    skip = False
    for line in lines:
        stripped = line.strip()
        if stripped.startswith('if __name__ == "__main__"') or stripped.startswith("if __name__ == '__main__'"):
            skip = True
            continue
        if skip:
            if stripped and not line.startswith((" ", "\t")):
                skip = False
            else:
                continue
        out.append(line)
    return "\n".join(out)


def _normalize_io_lines(text: str) -> list[str]:
    """Normalize stdout/expected output lines for competitive programming comparison."""
    lines = [ln.rstrip() for ln in str(text).replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    while lines and not lines[-1]:
        lines.pop()
    while lines and not lines[0]:
        lines.pop(0)
    return lines


def _outputs_match(actual: str, expected: str, float_tol: float = 1e-5) -> bool:
    """Compare competitive programming stdout against expected output."""
    act_lines = _normalize_io_lines(actual)
    exp_lines = _normalize_io_lines(expected)
    if act_lines == exp_lines:
        return True
    if len(act_lines) != len(exp_lines):
        return False
    for a_ln, e_ln in zip(act_lines, exp_lines, strict=True):
        if a_ln == e_ln:
            continue
        a_toks = a_ln.split()
        e_toks = e_ln.split()
        if len(a_toks) != len(e_toks):
            return False
        for at, et in zip(a_toks, e_toks, strict=True):
            if at == et:
                continue
            try:
                af, ef = float(at), float(et)
                if not (math.isfinite(af) and math.isfinite(ef)):
                    return False
                if abs(af - ef) > float_tol * max(1.0, abs(ef)):
                    return False
            except ValueError:
                return False
    return True


def _infer_entry_point_from_problem(problem: str) -> str | None:
    """Extract the last top-level `def name(` from a HumanEval-style problem stub."""
    matches = re.findall(r"^def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", problem, flags=re.MULTILINE)
    return matches[-1] if matches else None


def _is_io_task(task: dict[str, Any]) -> bool:
    """Return True if the task uses stdin/stdout competitive programming test cases."""
    tests = task.get("tests") if "tests" in task else task.get("test_cases")
    if isinstance(tests, str):
        # Could be JSON-encoded list/dict of IO pairs
        s = tests.strip()
        if s.startswith(("[", "{")):
            try:
                tests = json.loads(s)
            except Exception:
                return False
        else:
            return False
    if isinstance(tests, list) and tests and isinstance(tests[0], dict):
        if tests[0].get("testtype") == "functional" or tests[0].get("fn_name"):
            return False
        return "input" in tests[0] and "output" in tests[0]
    if isinstance(tests, dict):
        if "functional" in tests:
            return False
        if "inputs" in tests and "outputs" in tests and not tests.get("fn_name"):
            return True
    return False


def _parse_io_cases(tests: Any) -> list[tuple[str, str]]:
    """Normalize list-of-dicts or dict-of-lists IO test cases into `(stdin, expected_stdout)` pairs."""
    if isinstance(tests, str):
        tests = json.loads(tests)
    cases: list[tuple[str, str]] = []
    if isinstance(tests, list):
        for item in tests:
            if not isinstance(item, dict):
                continue
            inp = item.get("input", "")
            out = item.get("output", "")
            if isinstance(out, list):
                out = out[0] if out else ""
            cases.append((str(inp), str(out)))
    elif isinstance(tests, dict):
        inputs = tests.get("inputs", [])
        outputs = tests.get("outputs", [])
        for inp, out in zip(inputs, outputs, strict=False):
            if isinstance(out, list):
                out = out[0] if out else ""
            cases.append((str(inp), str(out)))
    return cases


def _truncate_text(s: str, max_chars: int = 1200) -> str:
    s = str(s).strip()
    if len(s) <= max_chars:
        return s
    return s[:max_chars] + "\n...[truncated]"


def _hoist_future_imports(script: str) -> str:
    """Move all `from __future__ import ...` lines to the top of the concatenated script."""
    future_lines: list[str] = []
    seen: set[str] = set()
    body_lines: list[str] = []
    for line in script.splitlines():
        stripped = line.strip()
        if stripped.startswith("from __future__ import ") and not line.startswith((" ", "\t")):
            if stripped not in seen:
                seen.add(stripped)
                future_lines.append(stripped)
        else:
            body_lines.append(line)
    if not future_lines:
        return script
    return "\n".join(future_lines) + "\n" + "\n".join(body_lines) + "\n"


def _maybe_complete_stub(raw_code: str, task: dict[str, Any]) -> str:
    """If the model emitted only an indented HumanEval function body, prepend the problem stub."""
    problem = str(task.get("problem") or "")
    entry_point = task.get("entry_point") or _infer_entry_point_from_problem(problem)
    if not entry_point or "def " not in problem:
        return raw_code
    if re.search(rf"\bdef\s+{re.escape(entry_point)}\s*\(", raw_code):
        return raw_code
    # Only combine if raw_code looks like a body (starts with indentation or has no def/class)
    first_line = raw_code.splitlines()[0] if raw_code.splitlines() else ""
    if first_line.startswith((" ", "\t")) or ("def " not in raw_code and "class " not in raw_code):
        indented = (
            raw_code
            if first_line.startswith((" ", "\t"))
            else "\n".join("    " + ln if ln.strip() else ln for ln in raw_code.splitlines())
        )
        candidate = f"{problem.rstrip()}\n{indented}\n"
        try:
            ast.parse(candidate)
            return candidate
        except SyntaxError:
            pass
    return raw_code


def _extract_required_signatures(problem: str, solutions: str, tests: Any) -> list[str]:
    """Extract missing top-level function/class signatures referenced by unit tests (for KodCode)."""
    if not isinstance(solutions, str) or not solutions.strip() or not isinstance(tests, str):
        return []
    try:
        tree = ast.parse(solutions)
    except SyntaxError:
        return []

    sigs: list[str] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            name = node.name
            if name.startswith("_"):
                continue
            # Only inject if tests actually call this symbol and the problem doesn't already mention it
            if re.search(rf"\b{re.escape(name)}\b", tests) and not re.search(rf"\b{re.escape(name)}\b", problem):
                args_src = ast.unparse(node.args)
                ret_src = f" -> {ast.unparse(node.returns)}" if node.returns is not None else ""
                prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
                sigs.append(f"{prefix} {name}({args_src}){ret_src}:")
        elif isinstance(node, ast.ClassDef):
            name = node.name
            if re.search(rf"\b{re.escape(name)}\b", tests) and not re.search(rf"\b{re.escape(name)}\b", problem):
                sigs.append(f"class {name}:")
    return sigs


async def grade_code_solution(
    code: str | None,
    task: dict[str, Any],
    sandbox: PythonSandbox,
    *,
    partial_credit: bool = False,
    max_io_tests: int = 15,
    max_feedback_chars: int = 1200,
) -> CodeGradeResult:
    """Grade extracted Python code against unit tests or stdin/stdout tests inside `bwrap`."""
    if code is None or not code.strip():
        return CodeGradeResult(
            passed=False,
            reward=0.0,
            passed_tests=0,
            total_tests=1,
            test_kind="no_code",
            feedback="No ```python ... ``` code block found in your response. Please provide a complete Python solution inside a ```python ... ``` code block.",
            extracted_code=None,
        )

    # Check raw syntax first so indentation/syntax metrics reflect the exact model output!
    syntax_ok, syntax_msg, is_indent_err = check_python_syntax(code)
    exec_code = code
    if not syntax_ok and not _is_io_task(task):
        # Handle rare classic HumanEval body-only completions (indented body without `def` header)
        completed = _maybe_complete_stub(code, task)
        if completed != code:
            exec_code = completed
            syntax_ok = True
            is_indent_err = False
            syntax_msg = None

    if not syntax_ok:
        return CodeGradeResult(
            passed=False,
            reward=0.0,
            passed_tests=0,
            total_tests=1,
            test_kind="syntax_error",
            syntax_error=True,
            indentation_error=is_indent_err,
            feedback=f"Python syntax error before running tests:\n{syntax_msg}",
            extracted_code=code,
        )

    raw_tests = task.get("tests") if "tests" in task else task.get("test_cases")
    if raw_tests is None:
        raw_tests = task.get("test")
    if raw_tests is None:
        return CodeGradeResult(
            passed=False,
            reward=0.0,
            passed_tests=0,
            total_tests=0,
            test_kind="empty_tests",
            feedback="No tests configured for this task.",
            extracted_code=code,
        )

    # ------------------------------------------------------------------
    # Mode A: Stdin/Stdout Competitive Programming Tests (Codeforces/LCB/TACO)
    # ------------------------------------------------------------------
    if _is_io_task(task):
        cases = _parse_io_cases(raw_tests)
        if not cases:
            return CodeGradeResult(
                passed=False,
                reward=0.0,
                passed_tests=0,
                total_tests=0,
                test_kind="empty_tests",
                feedback="No stdin/stdout test cases available.",
                extracted_code=code,
            )

        if len(cases) > max_io_tests:
            # Keep longest/hardest inputs deterministically (matches LiveCodeBench/axon)
            top_idx = sorted(range(len(cases)), key=lambda i: len(cases[i][0]), reverse=True)[:max_io_tests]
            cases = [cases[i] for i in top_idx]

        passed_count = 0
        first_failure: str = ""
        any_timeout = False

        for idx, (inp, exp) in enumerate(cases, start=1):
            res = await sandbox.execute(exec_code, stdin_data=inp)
            if res.timed_out:
                any_timeout = True
                if not first_failure:
                    first_failure = (
                        f"Test case {idx}/{len(cases)} timed out after {sandbox.timeout_s:.1f}s.\n"
                        f"Input:\n{_truncate_text(inp, 300)}"
                    )
                if not partial_credit:
                    break
                continue

            if res.returncode != 0:
                if not first_failure:
                    err_txt = _truncate_text(res.stderr or res.stdout or f"Exit code {res.returncode}", 700)
                    first_failure = (
                        f"Test case {idx}/{len(cases)} crashed (exit code {res.returncode}).\n"
                        f"Input:\n{_truncate_text(inp, 250)}\n"
                        f"Error:\n{err_txt}"
                    )
                if not partial_credit:
                    break
                continue

            if _outputs_match(res.stdout, exp):
                passed_count += 1
            else:
                if not first_failure:
                    first_failure = (
                        f"Test case {idx}/{len(cases)} failed (wrong answer).\n"
                        f"Input:\n{_truncate_text(inp, 250)}\n"
                        f"Expected output:\n{_truncate_text(exp, 300)}\n"
                        f"Actual output:\n{_truncate_text(res.stdout, 300)}"
                    )
                if not partial_credit:
                    break

        all_ok = passed_count == len(cases)
        reward = 1.0 if all_ok else (passed_count / len(cases) if partial_credit else 0.0)
        return CodeGradeResult(
            passed=all_ok,
            reward=float(reward),
            passed_tests=passed_count,
            total_tests=len(cases),
            test_kind="stdin_stdout",
            timed_out=any_timeout,
            feedback="" if all_ok else _truncate_text(first_failure, max_feedback_chars),
            extracted_code=code,
        )

    # ------------------------------------------------------------------
    # Mode B: Function / Assert / LeetCode / KodCode Unit Tests
    # ------------------------------------------------------------------
    exec_code = clean_main_block(_maybe_complete_stub(exec_code, task))
    preamble = CODE_BASE_IMPORTS

    if isinstance(raw_tests, dict) and "functional" in raw_tests:
        # LeetCode functional format: prepend ListNode / TreeNode helpers
        test_code = str(raw_tests["functional"])
        preamble = CODE_BASE_IMPORTS + "\n" + LEETCODE_HELPERS
        use_pytest = False
        test_kind = "unit_test"
    else:
        test_code = str(raw_tests)
        # If HumanEval/MBPP style gives separate `entry_point` without `check(entry_point)` at bottom
        entry_point = task.get("entry_point")
        if (
            entry_point
            and "def check(" in test_code
            and f"check({entry_point})" not in test_code
        ):
            test_code = f"{test_code}\n\ncheck({entry_point})\n"

        has_unittest_case = bool(
            re.search(r"^\s*class\s+\w+\s*\([^)]*TestCase[^)]*\)\s*:", test_code, flags=re.MULTILINE)
        )
        has_def_tests = bool(re.search(r"^\s*def\s+test_", test_code, flags=re.MULTILINE))
        uses_pytest = "pytest" in test_code
        if has_unittest_case:
            # Strip trailing `if __name__ == "__main__": unittest.main()` if present so our
            # deterministic runner verifies testsRun > 0 and exits non-zero on failure.
            test_code = clean_main_block(test_code)
            use_pytest = False
            test_kind = "unittest"
            preamble = "import os\nos.environ.setdefault('MPLBACKEND', 'Agg')\n" + preamble
            test_code = f"{test_code}\n{_UNITTEST_SUITE_RUNNER}"
        elif has_def_tests and uses_pytest:
            use_pytest = True
            test_kind = "pytest"
        elif has_def_tests:
            use_pytest = False
            test_kind = "unit_test"
            test_code = f"{test_code}\n{_SIMPLE_TEST_FUNC_RUNNER}"
        else:
            use_pytest = False
            test_kind = "unit_test"

    if use_pytest:
        full_script = _hoist_future_imports(f"{preamble}\nimport pytest\n\n{exec_code}\n\n{test_code}\n")
    else:
        full_script = _hoist_future_imports(f"{preamble}\n\n{exec_code}\n\n{test_code}\n")

    res = await sandbox.execute(full_script, use_pytest=use_pytest)
    if res.timed_out:
        return CodeGradeResult(
            passed=False,
            reward=0.0,
            passed_tests=0,
            total_tests=1,
            test_kind=test_kind,
            timed_out=True,
            feedback=f"Unit test execution timed out after {sandbox.timeout_s:.1f}s (possible infinite loop or slow algorithm).",
            extracted_code=code,
        )

    if res.returncode == 0:
        return CodeGradeResult(
            passed=True,
            reward=1.0,
            passed_tests=1,
            total_tests=1,
            test_kind=test_kind,
            feedback="",
            extracted_code=code,
        )

    obs = res.format_observation(max_chars=max_feedback_chars)
    return CodeGradeResult(
        passed=False,
        reward=0.0,
        passed_tests=0,
        total_tests=1,
        test_kind=test_kind,
        feedback=obs,
        extracted_code=code,
    )


def build_coding_prompt(task: dict[str, Any], *, multi_turn: bool = False) -> str:
    """Format a coding problem prompt tailored to unit-test vs stdin/stdout tasks."""
    problem = str(task["problem"]).strip()
    is_io = _is_io_task(task)

    if is_io:
        instruction = (
            "Write a complete, self-contained Python 3 program that reads from standard input (stdin) "
            "and writes the answer to standard output (stdout).\n"
            "Put your final Python solution inside a single ```python ... ``` code block."
        )
    elif problem.lower().startswith("please solve the programming task"):
        instruction = (
            "Provide a complete, self-contained Python 3 solution inside a single ```python ... ``` code block."
        )
    else:
        instruction = (
            "Complete the Python 3 implementation cleanly and accurately. "
            "Include all necessary imports and the full function/class definition inside a single ```python ... ``` code block."
        )

    if multi_turn:
        instruction += (
            "\nYour code will be executed against unit tests in a sandbox. "
            "If any test fails, you will receive the exact error or test diff so you can debug and submit a fixed ```python ... ``` solution."
        )

    return f"{problem}\n\n{instruction}"


class CodingSingleTurnEnv:
    """Single-turn verifiable coding environment (`--env coding`) using bubblewrap."""

    def __init__(
        self,
        sandbox: PythonSandbox | None = None,
        *,
        timeout_s: float = 5.0,
        max_memory_mb: int = 512,
        max_concurrent: int = 12,
        partial_credit: bool = False,
        max_io_tests: int = 15,
    ) -> None:
        self.sandbox = sandbox or PythonSandbox(
            timeout_s=timeout_s,
            max_memory_mb=max_memory_mb,
            max_concurrent=max_concurrent,
        )
        self.partial_credit = partial_credit
        self.max_io_tests = max_io_tests

    def initial_messages(self, task: dict[str, Any]) -> list[dict[str, str]]:
        return [{"role": "user", "content": build_coding_prompt(task, multi_turn=False)}]

    async def step_async(
        self, task: dict[str, Any], decoded_turn: str, turn_idx: int
    ) -> tuple[list[dict[str, str]] | None, float, bool, dict[str, Any]]:
        code = extract_python_code(decoded_turn)
        grade = await grade_code_solution(
            code,
            task,
            self.sandbox,
            partial_credit=self.partial_credit,
            max_io_tests=self.max_io_tests,
        )
        return None, grade.reward, True, grade.to_info()

    def step(
        self, task: dict[str, Any], decoded_turn: str, turn_idx: int
    ) -> tuple[list[dict[str, str]] | None, float, bool, dict[str, Any]]:
        return asyncio.run(self.step_async(task, decoded_turn, turn_idx))


class CodingMultiTurnEnv:
    """Multi-turn agentic coding environment (`--env agentic_coding`) with bwrap test feedback.

    Each turn:
      1. Extracts the model's ```python ... ``` solution
      2. Runs unit or stdin/stdout tests in bubblewrap (`bwrap`)
      3. If all tests pass -> terminates immediately with reward `1.0`
      4. Otherwise -> feeds back the exact AssertionError / Traceback / Failed IO diff so
         the model can debug & fix across up to `max_turns` turns.
    """

    def __init__(
        self,
        sandbox: PythonSandbox | None = None,
        *,
        max_turns: int = 3,
        timeout_s: float = 5.0,
        max_memory_mb: int = 512,
        max_concurrent: int = 12,
        partial_credit: bool = False,
        max_io_tests: int = 15,
    ) -> None:
        self.sandbox = sandbox or PythonSandbox(
            timeout_s=timeout_s,
            max_memory_mb=max_memory_mb,
            max_concurrent=max_concurrent,
        )
        self.max_turns = max_turns
        self.partial_credit = partial_credit
        self.max_io_tests = max_io_tests

    def initial_messages(self, task: dict[str, Any]) -> list[dict[str, str]]:
        return [{"role": "user", "content": build_coding_prompt(task, multi_turn=True)}]

    async def step_async(
        self, task: dict[str, Any], decoded_turn: str, turn_idx: int
    ) -> tuple[list[dict[str, str]] | None, float, bool, dict[str, Any]]:
        code = extract_python_code(decoded_turn)
        grade = await grade_code_solution(
            code,
            task,
            self.sandbox,
            partial_credit=self.partial_credit,
            max_io_tests=self.max_io_tests,
        )
        info = grade.to_info()
        info["turn_idx"] = turn_idx

        if grade.passed:
            return None, 1.0, True, info

        if turn_idx + 1 >= self.max_turns:
            return None, grade.reward, True, info

        next_msgs = [
            {
                "role": "user",
                "content": (
                    f"Test execution failed:\n```\n{grade.feedback}\n```\n"
                    "Analyze the error and provide a complete, corrected Python 3 solution "
                    "inside a single ```python ... ``` code block."
                ),
            }
        ]
        return next_msgs, 0.0, False, info


class NativeToolCodingEnv:
    """Multi-turn native Inkling tool-calling coding environment (`write_file`, `edit_file`, `run_shell`).

    Supports Codeforces, LeetCode, HumanEval+, and BigCodeBench-Hard across up to 4–5 turns:
      - Agent writes/edits `solution.py` in an isolated temp workspace and may test its own
        examples via `run_shell` (inside `bwrap --unshare-net`).
      - Hidden tests are NEVER placed inside the agent workspace; grading runs strictly on
        the agent's `solution.py` (or final fenced Python fallback) against untouched hidden tests.
    """

    def __init__(
        self,
        sandbox: PythonSandbox | None = None,
        *,
        max_turns: int = 5,
        timeout_s: float = 10.0,
        max_memory_mb: int = 2048,
        max_concurrent: int = 12,
        shell_timeout_s: float = 12.0,
        partial_credit: bool = False,
        max_io_tests: int = 15,
    ) -> None:
        self.sandbox = sandbox or PythonSandbox(
            timeout_s=timeout_s,
            max_memory_mb=max_memory_mb,
            max_concurrent=max_concurrent,
        )
        self.max_turns = max_turns
        self.shell_timeout_s = shell_timeout_s
        self.partial_credit = partial_credit
        self.max_io_tests = max_io_tests
        self._sem = asyncio.Semaphore(max_concurrent)
        self._workspaces: dict[str, WorkspaceSandbox] = {}

    def tool_schemas(self, task: dict[str, Any]) -> list[dict[str, Any]]:
        return [json.loads(json.dumps(s)) for s in NATIVE_CODING_TOOL_SCHEMAS]

    def max_turns_for(self, task: dict[str, Any]) -> int:
        return self.max_turns

    def _ep_key(self, task: dict[str, Any]) -> str:
        return str(task.get("_episode_id") or task.get("task_id") or "default")

    def _get_or_create_workspace(self, task: dict[str, Any]) -> WorkspaceSandbox:
        key = self._ep_key(task)
        ws = self._workspaces.get(key)
        if ws is None:
            starter = str(task.get("code_prompt") or "")
            if not starter.strip():
                starter = "# Write your complete Python 3 solution here.\n"
            ws = WorkspaceSandbox(
                files={"solution.py": starter},
                shell_timeout_s=self.shell_timeout_s,
                max_output_chars=2400,
                allowed_tools=("write_file", "edit_file", "run_shell"),
                semaphore=self._sem,
            )
            self._workspaces[key] = ws
        return ws

    def cleanup(self, task_id: str) -> None:
        ws = self._workspaces.pop(task_id, None)
        if ws is not None:
            ws.cleanup()

    def initial_messages(self, task: dict[str, Any]) -> list[dict[str, str]]:
        # Ensure workspace is initialized upfront
        self._get_or_create_workspace(task)
        problem = str(task["problem"]).strip()
        is_io = _is_io_task(task)
        io_note = (
            "Write a complete stdin/stdout Python 3 program in `solution.py`."
            if is_io
            else "Write the complete Python 3 implementation (including all required imports and function/class definitions) in `solution.py`."
        )
        is_bcb = "bigcodebench" in str(task.get("source") or task.get("task_id") or "").lower()
        lib_note = (
            "   For library/API tasks, inspect installed library signatures/behavior with `run_shell` "
            "(e.g. `python -c \"import inspect, ...\"`) and carefully verify return types, column names, plot/file outputs, and edge cases.\n"
            if is_bcb
            else ""
        )
        prompt = (
            f"{problem}\n\n"
            "You have native coding tools: `write_file`, `edit_file`, and `run_shell`.\n"
            f"1. {io_note}\n"
            "2. Use `run_shell` (e.g. `python -c ...` or `python solution.py`) to test edge cases, inspect tracebacks, and verify correctness.\n"
            f"{lib_note}"
            "3. When your solution in `solution.py` is verified and ready for final grading, reply briefly in text without calling any tool."
        )
        return [{"role": "user", "content": prompt}]

    async def _grade_workspace(
        self, task: dict[str, Any], ws: WorkspaceSandbox, decoded_turn: str = ""
    ) -> tuple[float, dict[str, Any]]:
        sol_path = ws.root / "solution.py"
        code: str | None = None
        if sol_path.exists():
            raw_sol = sol_path.read_text(encoding="utf-8")
            # Use solution.py if modified from starter or contains actual definitions/code
            starter = str(task.get("code_prompt") or "# Write your complete Python 3 solution here.\n")
            if raw_sol.strip() and raw_sol != starter:
                code = raw_sol
        if not code:
            code = extract_python_code(decoded_turn)

        grade = await grade_code_solution(
            code,
            task,
            self.sandbox,
            partial_credit=self.partial_credit,
            max_io_tests=self.max_io_tests,
        )
        info = grade.to_info()
        info.update(ws.stats.to_dict())

        has_bad_tool = (ws.stats.malformed_json > 0) or (ws.stats.unknown_tool > 0)
        if grade.passed:
            reward = 1.0
        else:
            reward = -0.1 if has_bad_tool else float(grade.reward)
        info["reward"] = reward
        return reward, info

    async def finalize_async(self, task: dict[str, Any]) -> tuple[float, dict[str, Any]]:
        ws = self._get_or_create_workspace(task)
        return await self._grade_workspace(task, ws, "")

    async def step_async(
        self, task: dict[str, Any], decoded_turn: str, turn_idx: int
    ) -> tuple[list[dict[str, str]] | None, float, bool, dict[str, Any]]:
        ws = self._get_or_create_workspace(task)
        parsed = parse_inkling_turn(decoded_turn)
        is_last_turn = (turn_idx + 1) >= self.max_turns

        if parsed.tool_calls:
            tool_msgs: list[dict[str, str]] = []
            for call in parsed.tool_calls:
                out, _ok = await ws.execute_tool(call)
                tool_msgs.append(
                    {
                        "role": "tool",
                        "name": call.name or "unknown",
                        "content": out,
                    }
                )
            if not is_last_turn:
                return tool_msgs, 0.0, False, {
                    "turn_idx": turn_idx,
                    **ws.stats.to_dict(),
                }

        reward, info = await self._grade_workspace(task, ws, decoded_turn)
        info["turn_idx"] = turn_idx
        return None, reward, True, info

    def step(
        self, task: dict[str, Any], decoded_turn: str, turn_idx: int
    ) -> tuple[list[dict[str, str]] | None, float, bool, dict[str, Any]]:
        return asyncio.run(self.step_async(task, decoded_turn, turn_idx))


def _load_rows_from_path(p: Path) -> list[dict[str, Any]]:
    if p.suffix == ".jsonl":
        rows: list[dict[str, Any]] = []
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if s:
                    rows.append(json.loads(s))
        return rows
    return json.loads(p.read_text(encoding="utf-8"))


def load_code_tasks(
    data_dir: Path,
    datasets: list[str],
    *,
    dedup: bool = True,
    inject_missing_signatures: bool = True,
) -> list[dict[str, Any]]:
    """Load and normalize coding RL tasks from `data/code/{train,test}/{name}.{json,jsonl}`."""
    tasks: list[dict[str, Any]] = []
    seen_prefix: set[str] = set()

    for name in datasets:
        p = Path(name) if Path(name).is_absolute() and Path(name).exists() else data_dir / f"{name}.json"
        if not p.exists():
            alt = data_dir / f"{name}.jsonl"
            if alt.exists():
                p = alt
            elif (data_dir / name).exists():
                p = data_dir / name
            else:
                raise FileNotFoundError(f"Coding dataset not found: {p} (or {alt})")
        rows = _load_rows_from_path(p)
        for i, row in enumerate(rows):
            prob = row.get("problem") or row.get("instruct_prompt") or row.get("prompt")
            tests = row.get("tests") if "tests" in row else row.get("test_cases", row.get("test"))
            if not prob or tests is None:
                continue

            prob_str = str(prob)
            if inject_missing_signatures and isinstance(tests, str) and row.get("solutions"):
                sigs = _extract_required_signatures(prob_str, str(row["solutions"]), tests)
                if sigs:
                    stub = "\n".join(sigs)
                    prob_str = f"{prob_str.rstrip()}\n\nUse the exact signature:\n```python\n{stub}\n```"

            if dedup:
                key = " ".join(prob_str.lower().split())[:160]
                if key in seen_prefix:
                    continue
                seen_prefix.add(key)

            task_item: dict[str, Any] = {
                "task_id": str(row.get("task_id") or f"{name}_{i}"),
                "source": str(row.get("source") or name),
                "problem": prob_str,
                "tests": tests,
            }
            if row.get("entry_point"):
                task_item["entry_point"] = row["entry_point"]
            if row.get("code_prompt"):
                task_item["code_prompt"] = row["code_prompt"]
            if row.get("canonical_solution"):
                task_item["canonical_solution"] = row["canonical_solution"]
            tasks.append(task_item)
    return tasks
