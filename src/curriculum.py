"""Online difficulty curriculum & task sampler for high-signal RLVR.

Tracks empirical solve counts per task across async rollout workers and dynamically
deprioritizes trivial (always-correct) or hopeless (repeatedly all-wrong) prompts,
focusing rollout budget on the high-variance goldilocks band (0 < p < 1).
"""

from __future__ import annotations

import asyncio
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class TaskStats:
    attempts: int = 0
    total_rollouts: int = 0
    total_correct: int = 0
    last_group_var_zero: bool = False

    @property
    def solve_rate(self) -> float:
        if self.total_rollouts == 0:
            return 0.5
        return self.total_correct / self.total_rollouts


class OnlineTaskCurriculum:
    """Async-safe task scheduler with optional online solve-rate filtering."""

    def __init__(
        self,
        tasks: list[dict[str, Any]],
        enabled: bool = True,
        seed: int = 42,
        retire_easy_after: int = 1,
        retire_hard_after: int = 2,
    ) -> None:
        if not tasks:
            raise ValueError("OnlineTaskCurriculum requires a non-empty task list")
        self.tasks = list(tasks)
        self.enabled = enabled
        self.retire_easy_after = retire_easy_after
        self.retire_hard_after = retire_hard_after
        self.rng = random.Random(seed)
        self.rng.shuffle(self.tasks)

        self._cursor = 0
        self._lock = asyncio.Lock()
        self._stats: dict[str, TaskStats] = {}
        self._retired: set[str] = set()
        self._priority_pool: list[dict[str, Any]] = []

    def summary(self) -> dict[str, int]:
        return {
            "total_tasks": len(self.tasks),
            "seen_tasks": len(self._stats),
            "retired_tasks": len(self._retired),
            "priority_pool": len(self._priority_pool),
        }

    async def next_task(self) -> dict[str, Any]:
        async with self._lock:
            # 35% of the time revisit a known high-variance ("goldilocks") task if available
            if self.enabled and self._priority_pool and self.rng.random() < 0.35:
                idx = self.rng.randrange(len(self._priority_pool))
                return self._priority_pool.pop(idx)

            n = len(self.tasks)
            for _ in range(n):
                task = self.tasks[self._cursor % n]
                self._cursor += 1
                if self._cursor % n == 0:
                    self.rng.shuffle(self.tasks)
                if not self.enabled or task["task_id"] not in self._retired:
                    return task

            # All tasks retired — reset retired set so training never stalls
            self._retired.clear()
            task = self.tasks[self._cursor % n]
            self._cursor += 1
            return task

    async def record_outcome(self, task: dict[str, Any], rewards: list[float]) -> None:
        if not rewards:
            return
        tid = task["task_id"]
        async with self._lock:
            st = self._stats.setdefault(tid, TaskStats())
            st.attempts += 1
            st.total_rollouts += len(rewards)
            correct = sum(1 for r in rewards if r > 0.5)
            st.total_correct += correct
            all_ok = correct == len(rewards)
            all_bad = correct == 0
            st.last_group_var_zero = all_ok or all_bad

            if not self.enabled:
                return

            if all_ok and st.attempts >= self.retire_easy_after and st.solve_rate >= 0.95:
                self._retired.add(tid)
            elif all_bad and st.attempts >= self.retire_hard_after and st.solve_rate <= 0.02:
                self._retired.add(tid)
            elif 0 < correct < len(rewards):
                # High-signal goldilocks task! Keep bounded pool so we revisit while still learning.
                if len(self._priority_pool) < 512:
                    self._priority_pool.append(task)


class WeightedDomainCurriculum:
    """Multi-domain weighted scheduler wrapping one OnlineTaskCurriculum per domain.

    Guarantees exact batch sampling proportions across domains regardless of raw dataset sizes
    (e.g., 250 SWE tasks get exact 20% share alongside 15,000 math tasks), while keeping
    independent online goldilocks priority pools and retirement tracking per domain.
    """

    def __init__(
        self,
        tasks: list[dict[str, Any]],
        domain_weights: dict[str, float],
        enabled: bool = True,
        seed: int = 42,
        retire_easy_after: int = 1,
        retire_hard_after: int = 2,
    ) -> None:
        self.tasks = list(tasks)
        self.enabled = enabled
        self.rng = random.Random(seed + 1337)
        self._lock = asyncio.Lock()

        buckets: dict[str, list[dict[str, Any]]] = {}
        for t in tasks:
            dom = str(t.get("domain") or "math").strip().lower()
            buckets.setdefault(dom, []).append(t)

        self.sub_curricula: dict[str, OnlineTaskCurriculum] = {}
        raw_weights: dict[str, float] = {}
        for idx, (dom, dom_tasks) in enumerate(sorted(buckets.items())):
            w = float(domain_weights.get(dom, 0.0))
            if w <= 0.0 or not dom_tasks:
                continue
            self.sub_curricula[dom] = OnlineTaskCurriculum(
                tasks=dom_tasks,
                enabled=enabled,
                seed=seed + idx * 101,
                retire_easy_after=retire_easy_after,
                retire_hard_after=retire_hard_after,
            )
            raw_weights[dom] = w

        if not self.sub_curricula:
            raise ValueError(
                f"WeightedDomainCurriculum has no active domains! available={sorted(buckets)}, weights={domain_weights}"
            )
        total_w = sum(raw_weights.values())
        self.domains = list(self.sub_curricula.keys())
        self.probs = [raw_weights[d] / total_w for d in self.domains]
        self.sampled_counts: dict[str, int] = {d: 0 for d in self.domains}

    def summary(self) -> dict[str, Any]:
        tot_seen = sum(len(c._stats) for c in self.sub_curricula.values())
        tot_ret = sum(len(c._retired) for c in self.sub_curricula.values())
        tot_prio = sum(len(c._priority_pool) for c in self.sub_curricula.values())
        return {
            "total_tasks": len(self.tasks),
            "seen_tasks": tot_seen,
            "retired_tasks": tot_ret,
            "priority_pool": tot_prio,
            "per_domain_sampled": dict(self.sampled_counts),
        }

    async def next_task(self) -> dict[str, Any]:
        async with self._lock:
            r = self.rng.random()
            acc = 0.0
            chosen = self.domains[-1]
            for dom, p in zip(self.domains, self.probs):
                acc += p
                if r <= acc:
                    chosen = dom
                    break
            self.sampled_counts[chosen] += 1
        return await self.sub_curricula[chosen].next_task()

    async def record_outcome(self, task: dict[str, Any], rewards: list[float]) -> None:
        dom = str(task.get("domain") or "math").strip().lower()
        sub = self.sub_curricula.get(dom)
        if sub is not None:
            await sub.record_outcome(task, rewards)


def load_math_tasks(
    data_dir: Path,
    datasets: list[str],
    min_difficulty: float | None = None,
    max_difficulty: float | None = None,
    dedup: bool = True,
) -> list[dict[str, Any]]:
    """Load, filter by difficulty, and deduplicate competition math tasks."""
    tasks: list[dict[str, Any]] = []
    seen_prefix: set[str] = set()

    for name in datasets:
        p = data_dir / f"{name}.json"
        if not p.exists():
            raise FileNotFoundError(f"Training dataset not found: {p}")
        rows = json.loads(p.read_text(encoding="utf-8"))
        for i, row in enumerate(rows):
            prob = row.get("problem")
            ans = row.get("answer")
            if prob is None or ans is None:
                continue
            diff = row.get("difficulty")
            if min_difficulty is not None:
                if diff is None or float(diff) < min_difficulty:
                    continue
            if max_difficulty is not None:
                if diff is not None and float(diff) > max_difficulty:
                    continue
            if dedup:
                key = " ".join(str(prob).lower().split())[:140]
                if key in seen_prefix:
                    continue
                seen_prefix.add(key)
            tasks.append(
                {
                    "task_id": f"{name}_{i}",
                    "source": name,
                    "problem": prob,
                    "answer": ans,
                    "difficulty": float(diff) if diff is not None else None,
                }
            )
    return tasks
