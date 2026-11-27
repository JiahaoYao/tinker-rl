"""Multi-turn Agentic Math + Python Tool-Use Environment for Async Tinker RL.

Allows the model to write ```python ... ``` code blocks across up to `max_turns`
turns, executes each block inside the bubblewrap `PythonSandbox`, feeds the stdout/stderr
back via `Inkling2.bridge_to_next_turn(...)` for token-exact trajectory tracking,
and grades the final \\boxed{} answer.
"""

from __future__ import annotations

import re
from typing import Any

from math_grader import extract_answer, grade_answer, strip_thinking
from sandbox import PythonSandbox

PYTHON_BLOCK_RE = re.compile(r"```python\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)

AGENTIC_MATH_INSTRUCTION = (
    "Solve the following math problem. You have access to a Python interpreter with numpy and sympy.\n"
    "To run Python code, output a single ```python ... ``` code block and wait for the execution result.\n"
    "When you are ready to give your final answer, do NOT include a python code block; instead put your final answer inside \\boxed{}."
)


class AgenticMathPythonEnv:
    """Multi-turn math environment with isolated bubblewrap Python execution."""

    def __init__(self, sandbox: PythonSandbox | None = None, max_turns: int = 4) -> None:
        self.sandbox = sandbox or PythonSandbox(timeout_s=5.0, max_memory_mb=512)
        self.max_turns = max_turns

    def initial_messages(self, task: dict[str, Any]) -> list[dict[str, str]]:
        return [
            {
                "role": "user",
                "content": f"{task['problem']}\n\n{AGENTIC_MATH_INSTRUCTION}",
            }
        ]

    async def step_async(
        self, task: dict[str, Any], decoded_turn: str, turn_idx: int
    ) -> tuple[list[dict[str, str]] | None, float, bool, dict[str, Any]]:
        visible = strip_thinking(decoded_turn)
        code_matches = PYTHON_BLOCK_RE.findall(visible)

        # If the model already emitted a \boxed{} answer and no further code (or last turn), finish.
        pred = extract_answer(decoded_turn)
        if (not code_matches) or (turn_idx + 1 >= self.max_turns):
            gold = task["answer"]
            ok = grade_answer(pred, gold)
            return None, (1.0 if ok else 0.0), True, {
                "pred": pred,
                "gold": str(gold),
                "is_correct": ok,
                "used_python": turn_idx > 0,
            }

        # Execute the last python block in the sandbox
        code = code_matches[-1].strip()
        res = await self.sandbox.execute(code)
        obs = res.format_observation(max_chars=1200)
        next_msgs = [
            {
                "role": "user",
                "content": f"Python output:\n```\n{obs}\n```\nContinue solving and put your final answer inside \\boxed{{}}.",
            }
        ]
        return next_msgs, 0.0, False, {"tool_returncode": res.returncode, "timed_out": res.timed_out}
