"""Unified Multi-Domain Agentic RL Environment (`UnifiedMultiDomainEnv`).

Dispatches any task dict (`domain in {"math", "code_single", "code_agentic", "swe_agent", "ifeval"}`)
cleanly inside a single Async RL batch, forwarding native tool schemas, per-domain max turns,
async step execution, and isolated workspace cleanup while tracking live per-domain reward,
pass rate, turn count, and tool-validity statistics.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from coding_env import CodingSingleTurnEnv, NativeToolCodingEnv, load_code_tasks
from curriculum import load_math_tasks
from env import MathSingleTurnEnv
from fast_quant_env import FastQuantEnv, load_fast_quant_tasks
from ifeval_env import IFEvalEnv, load_ifeval_tasks
from long_context_env import LongContextEnv, load_long_context_tasks
from pi_terminal_env import PiTerminalEnv, load_pi_terminal_tasks
from real_swe_env import RealRepoSWEEnv, load_real_swe_tasks
from research_data_env import ResearchDataEnv, load_research_data_tasks
from sandbox import PythonSandbox
from swe_env import MultiFileSWEEnv, load_swe_tasks

CANONICAL_DOMAINS = (
    "math",
    "code_single",
    "code_agentic",
    "bcb_agentic",
    "swe_agent",
    "real_swe",
    "ifeval",
    "long_context",
    "fast_quant",
    "pi_terminal",
    "research_data",
)

_DOMAIN_ALIASES = {
    "math": "math",
    "code_single": "code_single",
    "coding": "code_single",
    "code_agentic": "code_agentic",
    "native_coding": "code_agentic",
    "agentic_coding": "code_agentic",
    "bcb_agentic": "bcb_agentic",
    "bigcodebench_agentic": "bcb_agentic",
    "swe_agent": "swe_agent",
    "swe": "swe_agent",
    "real_swe": "real_swe",
    "real_repo_swe": "real_swe",
    "ifeval": "ifeval",
    "long_context": "long_context",
    "fast_quant": "fast_quant",
    "pi_terminal": "pi_terminal",
    "research_data": "research_data",
}


def normalize_domain(raw: str | None) -> str:
    key = str(raw or "math").strip().lower()
    if key not in _DOMAIN_ALIASES:
        raise ValueError(f"Unsupported unified domain: {raw!r} (valid: {CANONICAL_DOMAINS})")
    return _DOMAIN_ALIASES[key]


@dataclass
class DomainMetrics:
    episodes: int = 0
    correct: int = 0
    reward_sum: float = 0.0
    tool_calls_total: int = 0
    tool_calls_valid: int = 0
    malformed_json: int = 0

    def to_dict(self) -> dict[str, float | int]:
        n = max(1, self.episodes)
        return {
            "episodes": self.episodes,
            "pass_rate": round(self.correct / n, 4),
            "mean_reward": round(self.reward_sum / n, 4),
            "tool_calls_total": self.tool_calls_total,
            "tool_valid_rate": round(
                (self.tool_calls_valid / self.tool_calls_total) if self.tool_calls_total > 0 else 1.0,
                4,
            ),
            "malformed_json": self.malformed_json,
        }


class UnifiedMultiDomainEnv:
    """Single AgentEnv dispatcher multiplexing Math, Single-Turn Code, Native-Tool Code, SWE, and IFEval."""

    def __init__(
        self,
        *,
        math_env: MathSingleTurnEnv | None = None,
        code_single_env: CodingSingleTurnEnv | None = None,
        code_agentic_env: NativeToolCodingEnv | None = None,
        bcb_agentic_env: NativeToolCodingEnv | None = None,
        swe_env: MultiFileSWEEnv | None = None,
        real_swe_env: RealRepoSWEEnv | None = None,
        ifeval_env: IFEvalEnv | None = None,
        long_context_env: LongContextEnv | None = None,
        fast_quant_env: FastQuantEnv | None = None,
        pi_terminal_env: PiTerminalEnv | None = None,
        research_data_env: ResearchDataEnv | None = None,
        code_agentic_max_turns: int = 6,
        swe_max_turns: int = 8,
        real_swe_max_turns: int = 16,
        pi_max_turns: int = 14,
        research_max_turns: int = 10,
        sandbox_timeout_s: float = 10.0,
        sandbox_max_memory_mb: int = 2048,
        max_concurrent: int = 12,
    ) -> None:
        shared_sandbox = PythonSandbox(
            timeout_s=sandbox_timeout_s,
            max_memory_mb=sandbox_max_memory_mb,
            max_concurrent=max_concurrent,
        )
        shared_native_code = code_agentic_env or NativeToolCodingEnv(
            sandbox=shared_sandbox,
            max_turns=code_agentic_max_turns,
            max_concurrent=max_concurrent,
        )
        self.envs: dict[str, Any] = {
            "math": math_env or MathSingleTurnEnv(),
            "code_single": code_single_env or CodingSingleTurnEnv(sandbox=shared_sandbox),
            "code_agentic": shared_native_code,
            "bcb_agentic": bcb_agentic_env or shared_native_code,
            "swe_agent": swe_env
            or MultiFileSWEEnv(
                max_turns=swe_max_turns,
                max_concurrent=max_concurrent,
            ),
            "real_swe": real_swe_env
            or RealRepoSWEEnv(
                max_turns=real_swe_max_turns,
                max_concurrent=max_concurrent,
            ),
            "ifeval": ifeval_env or IFEvalEnv(),
            "long_context": long_context_env or LongContextEnv(),
            "fast_quant": fast_quant_env or FastQuantEnv(sandbox=shared_sandbox),
            "pi_terminal": pi_terminal_env
            or PiTerminalEnv(
                real_swe_max_turns=pi_max_turns,
                max_concurrent=max_concurrent,
            ),
            "research_data": research_data_env
            or ResearchDataEnv(
                max_turns=research_max_turns,
                max_concurrent=max_concurrent,
            ),
        }
        self._episode_domains: dict[str, str] = {}
        self._metrics: dict[str, DomainMetrics] = {d: DomainMetrics() for d in CANONICAL_DOMAINS}

    def _sub_env(self, task: dict[str, Any]) -> tuple[str, Any]:
        dom = normalize_domain(task.get("domain"))
        return dom, self.envs[dom]

    def _ep_key(self, task: dict[str, Any]) -> str:
        return str(task.get("_episode_id") or task.get("task_id") or "")

    def tool_schemas(self, task: dict[str, Any]) -> list[dict[str, Any]] | None:
        _, sub = self._sub_env(task)
        fn = getattr(sub, "tool_schemas", None)
        return fn(task) if callable(fn) else None

    def max_turns_for(self, task: dict[str, Any]) -> int:
        dom, sub = self._sub_env(task)
        fn = getattr(sub, "max_turns_for", None)
        if callable(fn):
            return int(fn(task))
        return 1 if dom in ("math", "code_single", "ifeval") else 5

    def initial_messages(self, task: dict[str, Any]) -> list[dict[str, Any]]:
        dom, sub = self._sub_env(task)
        ep_key = self._ep_key(task)
        if ep_key:
            self._episode_domains[ep_key] = dom
        return sub.initial_messages(task)

    def _record_done(self, dom: str, reward: float, info: dict[str, Any]) -> None:
        m = self._metrics[dom]
        m.episodes += 1
        m.reward_sum += float(reward)
        if info.get("is_correct"):
            m.correct += 1
        m.tool_calls_total += int(info.get("tool_calls_total", 0))
        m.tool_calls_valid += int(info.get("tool_calls_valid", 0))
        m.malformed_json += int(info.get("malformed_json", 0))

    async def step_async(
        self, task: dict[str, Any], decoded_turn: str, turn_idx: int
    ) -> tuple[list[dict[str, Any]] | None, float, bool, dict[str, Any]]:
        dom, sub = self._sub_env(task)
        if hasattr(sub, "step_async"):
            next_msgs, reward, done, info = await sub.step_async(task, decoded_turn, turn_idx)
        else:
            next_msgs, reward, done, info = sub.step(task, decoded_turn, turn_idx)
        info_out = dict(info or {})
        info_out["domain"] = dom
        if done:
            self._record_done(dom, float(reward), info_out)
        return next_msgs, float(reward), done, info_out

    def step(
        self, task: dict[str, Any], decoded_turn: str, turn_idx: int
    ) -> tuple[list[dict[str, Any]] | None, float, bool, dict[str, Any]]:
        return asyncio.run(self.step_async(task, decoded_turn, turn_idx))

    async def finalize_async(self, task: dict[str, Any]) -> tuple[float, dict[str, Any]]:
        dom, sub = self._sub_env(task)
        if hasattr(sub, "finalize_async"):
            reward, info = await sub.finalize_async(task)
        elif hasattr(sub, "finalize"):
            reward, info = sub.finalize(task)
        else:
            reward, info = 0.0, {"is_correct": False}
        info_out = dict(info or {})
        info_out["domain"] = dom
        self._record_done(dom, float(reward), info_out)
        return float(reward), info_out

    def cleanup(self, task_id: str) -> None:
        dom = self._episode_domains.pop(task_id, None)
        if dom is not None:
            sub = self.envs[dom]
            if hasattr(sub, "cleanup"):
                sub.cleanup(task_id)
            return
        for sub in self.envs.values():
            if hasattr(sub, "cleanup"):
                sub.cleanup(task_id)

    def domain_metrics(self) -> dict[str, dict[str, float | int]]:
        return {dom: m.to_dict() for dom, m in self._metrics.items() if m.episodes > 0}

    def reset_metrics(self) -> None:
        self._metrics = {d: DomainMetrics() for d in CANONICAL_DOMAINS}


def load_unified_tasks(
    *,
    math_dir: Path | None = None,
    math_datasets: list[str] | None = None,
    min_math_difficulty: float | None = 4.0,
    code_dir: Path | None = None,
    code_single_datasets: list[str] | None = None,
    code_agentic_datasets: list[str] | None = None,
    bcb_agentic_path: Path | None = None,
    swe_path: Path | None = None,
    real_swe_path: Path | None = None,
    ifeval_path: Path | None = None,
    long_context_path: Path | None = None,
    fast_quant_path: Path | None = None,
    pi_terminal_path: Path | None = None,
    research_data_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Load and tag tasks across all unified domains into one flat task list."""
    tasks: list[dict[str, Any]] = []

    if math_dir and math_datasets:
        for t in load_math_tasks(math_dir, math_datasets, min_difficulty=min_math_difficulty):
            tasks.append({**t, "domain": "math"})

    if code_dir and code_single_datasets:
        for t in load_code_tasks(code_dir, code_single_datasets):
            tasks.append({**t, "domain": "code_single", "task_id": f"cs_{t['task_id']}"})

    if code_dir and code_agentic_datasets:
        for t in load_code_tasks(code_dir, code_agentic_datasets):
            tasks.append({**t, "domain": "code_agentic", "task_id": f"ca_{t['task_id']}"})

    if bcb_agentic_path and bcb_agentic_path.exists():
        for t in load_code_tasks(bcb_agentic_path.parent, [str(bcb_agentic_path)]):
            tasks.append({**t, "domain": "bcb_agentic", "task_id": f"bcb_{t['task_id']}"})

    if swe_path and swe_path.exists():
        for t in load_swe_tasks(swe_path):
            tasks.append({**t, "domain": "swe_agent"})

    if real_swe_path and real_swe_path.exists():
        for t in load_real_swe_tasks(real_swe_path):
            tasks.append({**t, "domain": "real_swe"})

    if ifeval_path and ifeval_path.exists():
        for t in load_ifeval_tasks(ifeval_path):
            tasks.append({**t, "domain": "ifeval"})

    if long_context_path and long_context_path.exists():
        for t in load_long_context_tasks(long_context_path):
            tasks.append({**t, "domain": "long_context"})

    if fast_quant_path and fast_quant_path.exists():
        for t in load_fast_quant_tasks(fast_quant_path):
            tasks.append({**t, "domain": "fast_quant"})

    if pi_terminal_path and pi_terminal_path.exists():
        for t in load_pi_terminal_tasks(pi_terminal_path):
            tasks.append({**t, "domain": "pi_terminal"})

    if research_data_path and research_data_path.exists():
        for t in load_research_data_tasks(research_data_path):
            tasks.append({**t, "domain": "research_data"})

    return tasks
