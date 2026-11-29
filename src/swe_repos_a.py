"""Multi-File Python Repo Blueprints (Part A: Repos 1-7, Train Split) for the SWE Bug Factory.

Each repo blueprint defines:
  - 5-6 realistic interconnected Python source files + visible smoke tests (`tests/test_smoke.py`)
  - A comprehensive held-out hidden test suite (`tests/test_hidden.py`)
  - 21 distinct realistic bugs (single-file and multi-file cross-module bugs, off-by-one,
    wrong state mutation, missing error handling, edge cases, feature regressions)

Every mutation is specified as `(rel_path, gold_snippet, buggy_snippet)` where `gold_snippet`
must occur uniquely in the gold source file.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class BugSpec:
    bug_id: str
    category: str
    title: str
    description: str
    mutations: tuple[tuple[str, str, str], ...]


@dataclass(frozen=True)
class RepoBlueprint:
    repo_id: str
    split: str  # "train" | "test"
    summary: str
    files: dict[str, str]
    hidden_tests: dict[str, str]
    bugs: tuple[BugSpec, ...] = field(default_factory=tuple)


# ===========================================================================
# REPO 1: task_scheduler (priority + delayed + recurring + dependency scheduler)
# ===========================================================================
_REPO_TASK_SCHEDULER = RepoBlueprint(
    repo_id="task_scheduler",
    split="train",
    summary="Priority, delayed, recurring, and dependency-aware task scheduler",
    files={
        "scheduler/__init__.py": (
            "from .models import Task, TaskState\n"
            "from .cron_expr import parse_interval, next_run_time\n"
            "from .queue import PriorityTaskQueue\n"
            "from .engine import TaskScheduler\n"
            "from .api import SchedulerService\n\n"
            "__all__ = ['Task', 'TaskState', 'parse_interval', 'next_run_time', "
            "'PriorityTaskQueue', 'TaskScheduler', 'SchedulerService']\n"
        ),
        "scheduler/models.py": '''from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Any


class TaskState(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class Task:
    task_id: str
    fn: Callable[[], Any]
    priority: int = 10  # lower number = higher priority
    run_at: float = 0.0
    interval_expr: str | None = None
    depends_on: tuple[str, ...] = ()
    max_retries: int = 0
    retry_delay: float = 1.0
    retries: int = 0
    state: TaskState = TaskState.PENDING
    result: Any = None
    error: str | None = None
    seq: int = 0
    runs: int = 0

    def is_terminal(self) -> bool:
        return self.state in (TaskState.DONE, TaskState.FAILED, TaskState.CANCELLED)

    def can_retry(self) -> bool:
        return self.retries < self.max_retries
''',
        "scheduler/cron_expr.py": '''from __future__ import annotations

_UNIT_SECONDS = {
    "s": 1.0,
    "m": 60.0,
    "h": 3600.0,
    "d": 86400.0,
}


def parse_interval(expr: str) -> float:
    """Parse expressions like 'every 5s', 'every 2m', 'every 1h', 'every 1d' into seconds."""
    if not isinstance(expr, str) or not expr.strip():
        raise ValueError("Interval expression must be a non-empty string")
    parts = expr.strip().lower().split()
    if len(parts) != 2 or parts[0] != "every":
        raise ValueError(f"Unsupported interval format: {expr!r}")
    token = parts[1]
    if len(token) < 2 or token[-1] not in _UNIT_SECONDS:
        raise ValueError(f"Unsupported interval unit in: {expr!r}")
    unit = token[-1]
    amount_str = token[:-1]
    if not amount_str.isdigit():
        raise ValueError(f"Interval amount must be a positive integer: {expr!r}")
    amount = int(amount_str)
    if amount <= 0:
        raise ValueError(f"Interval amount must be positive: {expr!r}")
    return float(amount) * _UNIT_SECONDS[unit]


def next_run_time(scheduled_at: float, now: float, interval_s: float) -> float:
    """Compute next run time aligned to interval grid strictly after `now`."""
    if interval_s <= 0:
        raise ValueError("interval_s must be positive")
    if scheduled_at > now:
        return scheduled_at
    elapsed = now - scheduled_at
    steps = int(elapsed // interval_s) + 1
    return scheduled_at + steps * interval_s
''',
        "scheduler/queue.py": '''from __future__ import annotations
import heapq
from .models import Task, TaskState


class PriorityTaskQueue:
    """Min-heap ordered by (priority, run_at, seq) with lazy deletion support."""

    def __init__(self) -> None:
        self._heap: list[tuple[int, float, int, Task]] = []
        self._by_id: dict[str, Task] = {}

    def push(self, task: Task) -> None:
        self._by_id[task.task_id] = task
        heapq.heappush(self._heap, (task.priority, task.run_at, task.seq, task))

    def get(self, task_id: str) -> Task | None:
        return self._by_id.get(task_id)

    def remove(self, task_id: str) -> bool:
        task = self._by_id.get(task_id)
        if task is None or task.is_terminal():
            return False
        task.state = TaskState.CANCELLED
        return True

    def pop_ready(self, now: float, completed_ids: set[str]) -> Task | None:
        """Pop the highest-priority pending task whose run_at <= now and dependencies are done."""
        deferred: list[tuple[int, float, int, Task]] = []
        chosen: Task | None = None
        while self._heap:
            item = heapq.heappop(self._heap)
            _, _, _, task = item
            if task.state != TaskState.PENDING:
                continue
            deps_ok = all(dep in completed_ids for dep in task.depends_on)
            if task.run_at <= now and deps_ok:
                chosen = task
                break
            deferred.append(item)
        for item in deferred:
            heapq.heappush(self._heap, item)
        return chosen

    def pending_count(self) -> int:
        return sum(1 for t in self._by_id.values() if t.state == TaskState.PENDING)
''',
        "scheduler/engine.py": '''from __future__ import annotations
from typing import Any, Callable
from .cron_expr import next_run_time, parse_interval
from .models import Task, TaskState
from .queue import PriorityTaskQueue


class TaskScheduler:
    def __init__(self, start_time: float = 0.0) -> None:
        self.now: float = float(start_time)
        self._seq: int = 0
        self.queue = PriorityTaskQueue()
        self.completed_ids: set[str] = set()
        self.execution_log: list[str] = []

    def submit(
        self,
        task_id: str,
        fn: Callable[[], Any],
        *,
        priority: int = 10,
        delay: float = 0.0,
        interval_expr: str | None = None,
        depends_on: tuple[str, ...] | list[str] = (),
        max_retries: int = 0,
        retry_delay: float = 1.0,
    ) -> Task:
        if delay < 0:
            raise ValueError("delay must be non-negative")
        if max_retries < 0:
            raise ValueError("max_retries must be non-negative")
        if interval_expr is not None:
            parse_interval(interval_expr)
        existing = self.queue.get(task_id)
        if existing is not None and not existing.is_terminal():
            raise ValueError(f"Duplicate active task_id: {task_id}")
        self._seq += 1
        task = Task(
            task_id=task_id,
            fn=fn,
            priority=priority,
            run_at=self.now + delay,
            interval_expr=interval_expr,
            depends_on=tuple(depends_on),
            max_retries=max_retries,
            retry_delay=retry_delay,
            seq=self._seq,
        )
        self.queue.push(task)
        return task

    def cancel(self, task_id: str) -> bool:
        return self.queue.remove(task_id)

    def advance(self, delta: float) -> list[Task]:
        if delta < 0:
            raise ValueError("Cannot move clock backwards")
        self.now += delta
        return self.run_due()

    def run_due(self, max_steps: int = 1000) -> list[Task]:
        ran: list[Task] = []
        for _ in range(max_steps):
            task = self.queue.pop_ready(self.now, self.completed_ids)
            if task is None:
                break
            self._execute_one(task)
            ran.append(task)
        return ran

    def _execute_one(self, task: Task) -> None:
        task.state = TaskState.RUNNING
        task.runs += 1
        self.execution_log.append(task.task_id)
        try:
            task.result = task.fn()
            task.error = None
            if task.interval_expr is not None:
                interval_s = parse_interval(task.interval_expr)
                task.run_at = next_run_time(task.run_at, self.now, interval_s)
                task.state = TaskState.PENDING
                self._seq += 1
                task.seq = self._seq
                self.queue.push(task)
            else:
                task.state = TaskState.DONE
                self.completed_ids.add(task.task_id)
        except Exception as exc:
            task.error = str(exc)
            if task.can_retry():
                task.retries += 1
                backoff = task.retry_delay * (2 ** (task.retries - 1))
                task.run_at = self.now + backoff
                task.state = TaskState.PENDING
                self._seq += 1
                task.seq = self._seq
                self.queue.push(task)
            else:
                task.state = TaskState.FAILED
''',
        "scheduler/api.py": '''from __future__ import annotations
from typing import Any, Callable
from .engine import TaskScheduler
from .models import TaskState


class SchedulerService:
    """High-level facade exposing batch submission and status summaries."""

    def __init__(self, start_time: float = 0.0) -> None:
        self.engine = TaskScheduler(start_time=start_time)

    def schedule_chain(self, steps: list[tuple[str, Callable[[], Any]]], priority: int = 10) -> list[str]:
        """Submit a linear chain of dependent tasks where step[i] depends on step[i-1]."""
        ids: list[str] = []
        prev: str | None = None
        for task_id, fn in steps:
            deps = (prev,) if prev is not None else ()
            self.engine.submit(task_id, fn, priority=priority, depends_on=deps)
            ids.append(task_id)
            prev = task_id
        return ids

    def cancel_with_dependents(self, root_id: str) -> list[str]:
        """Cancel root_id and any pending tasks that directly or transitively depend on it."""
        cancelled: list[str] = []
        frontier = [root_id]
        seen: set[str] = set()
        while frontier:
            cur = frontier.pop(0)
            if cur in seen:
                continue
            seen.add(cur)
            if self.engine.cancel(cur):
                cancelled.append(cur)
            for t in list(self.engine.queue._by_id.values()):
                if cur in t.depends_on and t.state == TaskState.PENDING:
                    frontier.append(t.task_id)
        return cancelled

    def stats(self) -> dict[str, int]:
        counts = {s.value: 0 for s in TaskState}
        for t in self.engine.queue._by_id.values():
            counts[t.state.value] += 1
        return counts
''',
        "tests/test_smoke.py": '''from scheduler import SchedulerService, TaskState


def test_smoke_basic():
    svc = SchedulerService()
    out = []
    svc.engine.submit("a", lambda: out.append("a"))
    svc.engine.run_due()
    assert out == ["a"]
    assert svc.engine.queue.get("a").state == TaskState.DONE
''',
    },
    hidden_tests={
        "tests/test_hidden.py": '''import pytest
from scheduler import TaskScheduler, SchedulerService, TaskState, parse_interval, next_run_time


def test_parse_interval_units_and_validation():
    assert parse_interval("every 5s") == 5.0
    assert parse_interval("every 2m") == 120.0
    assert parse_interval("every 3h") == 10800.0
    assert parse_interval("every 1d") == 86400.0
    assert parse_interval("  EVERY 10s ") == 10.0
    with pytest.raises(ValueError):
        parse_interval("")
    with pytest.raises(ValueError):
        parse_interval("every 0s")
    with pytest.raises(ValueError):
        parse_interval("each 5s")
    with pytest.raises(ValueError):
        parse_interval("every 5w")


def test_next_run_time_alignment():
    assert next_run_time(0.0, 0.0, 10.0) == 10.0
    assert next_run_time(0.0, 25.0, 10.0) == 30.0
    assert next_run_time(50.0, 20.0, 10.0) == 50.0
    with pytest.raises(ValueError):
        next_run_time(0.0, 10.0, 0.0)


def test_priority_and_fifo_tiebreaking():
    sched = TaskScheduler()
    order = []
    sched.submit("low", lambda: order.append("low"), priority=20)
    sched.submit("high1", lambda: order.append("high1"), priority=1)
    sched.submit("high2", lambda: order.append("high2"), priority=1)
    sched.run_due()
    assert order == ["high1", "high2", "low"]


def test_delayed_tasks_and_negative_checks():
    sched = TaskScheduler(start_time=10.0)
    with pytest.raises(ValueError):
        sched.submit("bad", lambda: None, delay=-1.0)
    with pytest.raises(ValueError):
        sched.submit("bad2", lambda: None, max_retries=-1)
    with pytest.raises(ValueError):
        sched.advance(-5.0)
    order = []
    sched.submit("later", lambda: order.append("later"), delay=5.0)
    sched.submit("now", lambda: order.append("now"), delay=0.0)
    sched.run_due()
    assert order == ["now"]
    sched.advance(4.9)
    assert order == ["now"]
    sched.advance(0.1)
    assert order == ["now", "later"]


def test_dependencies_and_chain():
    svc = SchedulerService()
    order = []
    svc.schedule_chain([
        ("s1", lambda: order.append(1)),
        ("s2", lambda: order.append(2)),
        ("s3", lambda: order.append(3)),
    ])
    svc.engine.run_due()
    assert order == [1, 2, 3]
    assert svc.stats()["done"] == 3


def test_dependencies_block_even_with_higher_priority():
    sched = TaskScheduler()
    order = []
    sched.submit("child", lambda: order.append("child"), priority=1, depends_on=("parent",))
    sched.submit("parent", lambda: order.append("parent"), priority=50)
    sched.run_due()
    assert order == ["parent", "child"]
    # Multiple dependencies: ALL must finish before dependent runs
    order2 = []
    sched.submit("p1", lambda: order2.append("p1"), delay=0.0)
    sched.submit("p2", lambda: order2.append("p2"), delay=5.0)
    sched.submit("join", lambda: order2.append("join"), priority=1, depends_on=("p1", "p2"))
    sched.run_due()
    assert order2 == ["p1"]
    sched.advance(5.0)
    assert order2 == ["p1", "p2", "join"]


def test_retries_exponential_backoff_and_failure():
    sched = TaskScheduler()
    attempts = {"n": 0}

    def flaky():
        attempts["n"] += 1
        if attempts["n"] < 4:
            raise RuntimeError("boom")
        return "ok"

    t = sched.submit("flaky", flaky, max_retries=3, retry_delay=2.0)
    sched.run_due()
    assert attempts["n"] == 1 and t.state == TaskState.PENDING and t.run_at == 2.0
    sched.advance(1.9)
    assert attempts["n"] == 1
    sched.advance(0.1)
    assert attempts["n"] == 2 and t.state == TaskState.PENDING and t.run_at == 6.0
    sched.advance(4.0)
    assert attempts["n"] == 3 and t.state == TaskState.PENDING and t.run_at == 14.0
    sched.advance(8.0)
    assert attempts["n"] == 4 and t.state == TaskState.DONE and t.result == "ok" and t.error is None


def test_exhausted_retries_marks_failed():
    sched = TaskScheduler()
    t = sched.submit("fail", lambda: (_ for _ in ()).throw(ValueError("err")), max_retries=1, retry_delay=1.0)
    sched.run_due()
    assert t.state == TaskState.PENDING
    sched.advance(1.0)
    assert t.state == TaskState.FAILED and t.error == "err"
    assert "fail" not in sched.completed_ids


def test_recurring_task_and_cancel():
    sched = TaskScheduler()
    hits = []
    t = sched.submit("tick", lambda: hits.append(sched.now), interval_expr="every 5s")
    sched.run_due()
    assert hits == [0.0] and t.runs == 1 and t.run_at == 5.0
    sched.advance(5.0)
    assert hits == [0.0, 5.0] and t.runs == 2
    assert sched.cancel("tick") is True
    assert sched.cancel("tick") is False
    sched.advance(10.0)
    assert hits == [0.0, 5.0]


def test_duplicate_active_id_and_cancel_dependents():
    svc = SchedulerService()
    svc.schedule_chain([("a", lambda: 1), ("b", lambda: 2), ("c", lambda: 3)])
    with pytest.raises(ValueError):
        svc.engine.submit("a", lambda: 99)
    cancelled = svc.cancel_with_dependents("a")
    assert set(cancelled) == {"a", "b", "c"}
    assert svc.engine.queue.pending_count() == 0
    assert svc.stats()["cancelled"] == 3
'''
    },
    bugs=(
        BugSpec("ts_01_min_unit", "off_by_one", "Minute interval parsed as 100s instead of 60s",
                "Tasks scheduled with 'every Nm' run at wrong intervals.", (("scheduler/cron_expr.py", '"m": 60.0,', '"m": 100.0,'),)),
        BugSpec("ts_02_hour_unit", "off_by_one", "Hour interval uses 360 instead of 3600 seconds",
                "Tasks with 'every Nh' fire 10x too frequently.", (("scheduler/cron_expr.py", '"h": 3600.0,', '"h": 360.0,'),)),
        BugSpec("ts_03_zero_interval", "validation_bug", "parse_interval accepts 0s interval",
                "parse_interval('every 0s') should raise ValueError instead of returning 0.0.", (("scheduler/cron_expr.py", "if amount <= 0:", "if amount < 0:"),)),
        BugSpec("ts_04_case_insensitive_cron", "edge_case", "parse_interval fails on uppercase 'EVERY'",
                "Uppercase interval strings like 'EVERY 10s' raise ValueError.", (("scheduler/cron_expr.py", "parts = expr.strip().lower().split()", "parts = expr.strip().split()"),)),
        BugSpec("ts_05_next_run_steps", "off_by_one", "next_run_time returns current time instead of next tick",
                "When scheduled_at == now, recurring tasks re-run immediately in an infinite loop instead of waiting one interval.", (("scheduler/cron_expr.py", "steps = int(elapsed // interval_s) + 1", "steps = int(elapsed // interval_s)"),)),
        BugSpec("ts_06_next_run_future", "edge_case", "next_run_time shifts already-future scheduled_at",
                "When scheduled_at > now, next_run_time must return scheduled_at unchanged.", (("scheduler/cron_expr.py", "if scheduled_at > now:\n        return scheduled_at", "if scheduled_at > now:\n        return scheduled_at + interval_s"),)),
        BugSpec("ts_07_next_run_nonpos", "validation_bug", "next_run_time does not reject non-positive interval_s",
                "Calling next_run_time with interval_s <= 0 should raise ValueError.", (("scheduler/cron_expr.py", "if interval_s <= 0:\n        raise ValueError(\"interval_s must be positive\")", "if interval_s < 0:\n        raise ValueError(\"interval_s must be positive\")"),)),
        BugSpec("ts_08_priority_order", "logic_bug", "PriorityTaskQueue runs higher numeric priority first",
                "Lower numeric priority values should execute before higher numeric priority values.", (("scheduler/queue.py", "heapq.heappush(self._heap, (task.priority, task.run_at, task.seq, task))", "heapq.heappush(self._heap, (-task.priority, task.run_at, task.seq, task))"),)),
        BugSpec("ts_09_fifo_tiebreak", "logic_bug", "Equal-priority tasks run in LIFO order instead of FIFO",
                "Tasks with identical priority and run_at must run in submission (FIFO) order.", (("scheduler/queue.py", "heapq.heappush(self._heap, (task.priority, task.run_at, task.seq, task))", "heapq.heappush(self._heap, (task.priority, task.run_at, -task.seq, task))"),)),
        BugSpec("ts_10_run_at_strict", "off_by_one", "Delayed tasks due exactly at `now` do not execute",
                "A task whose run_at == scheduler.now should run immediately on advance.", (("scheduler/queue.py", "if task.run_at <= now and deps_ok:", "if task.run_at < now and deps_ok:"),)),
        BugSpec("ts_11_deps_any_vs_all", "logic_bug", "Task runs before all dependencies finish",
                "Tasks with multiple or unmet dependencies execute prematurely.", (("scheduler/queue.py", "deps_ok = all(dep in completed_ids for dep in task.depends_on)", "deps_ok = any(dep in completed_ids for dep in task.depends_on) or not task.depends_on"),)),
        BugSpec("ts_12_deferred_dropped", "state_mutation", "Deferred tasks are lost after pop_ready skips them",
                "When a higher-priority task is blocked on a dependency or delay, it disappears from the queue.", (("scheduler/queue.py", "for item in deferred:\n            heapq.heappush(self._heap, item)", "for item in deferred[1:]:\n            heapq.heappush(self._heap, item)"),)),
        BugSpec("ts_13_cancel_terminal", "state_mutation", "Cancelling an already-cancelled or done task returns True",
                "cancel() must return False for tasks already in a terminal state.", (("scheduler/queue.py", "if task is None or task.is_terminal():\n            return False", "if task is None:\n            return False"),)),
        BugSpec("ts_14_can_retry_offbyone", "off_by_one", "Tasks retry one extra time beyond max_retries",
                "A task with max_retries=1 retries twice instead of once.", (("scheduler/models.py", "return self.retries < self.max_retries", "return self.retries <= self.max_retries"),)),
        BugSpec("ts_15_backoff_formula", "logic_bug", "Retry backoff grows linearly instead of exponentially",
                "Second retry should wait retry_delay * 2**(retries-1), not linear backoff.", (("scheduler/engine.py", "backoff = task.retry_delay * (2 ** (task.retries - 1))", "backoff = task.retry_delay * task.retries"),)),
        BugSpec("ts_16_error_not_cleared", "state_mutation", "Previous error remains set after retry succeeds",
                "When a flaky task succeeds on retry, task.error must be cleared to None.", (("scheduler/engine.py", "task.result = task.fn()\n            task.error = None", "task.result = task.fn()"),)),
        BugSpec("ts_17_failed_in_completed", "state_mutation", "Failed tasks unblock dependents by entering completed_ids",
                "A task that exhausts retries and fails must not be added to completed_ids.", (("scheduler/engine.py", "else:\n                task.state = TaskState.FAILED", "else:\n                task.state = TaskState.FAILED\n                self.completed_ids.add(task.task_id)"),)),
        BugSpec("ts_18_negative_advance", "validation_bug", "advance() allows moving scheduler clock backwards",
                "Calling scheduler.advance with a negative delta must raise ValueError.", (("scheduler/engine.py", "if delta < 0:\n            raise ValueError(\"Cannot move clock backwards\")", "if delta < -1000:\n            raise ValueError(\"Cannot move clock backwards\")"),)),
        BugSpec("ts_19_dup_active_task", "validation_bug", "Submitting duplicate active task_id silently overwrites existing task",
                "Submitting an active task_id that already exists should raise ValueError.", (("scheduler/engine.py", "if existing is not None and not existing.is_terminal():\n            raise ValueError(f\"Duplicate active task_id: {task_id}\")", "if existing is not None and False:\n            raise ValueError(f\"Duplicate active task_id: {task_id}\")"),)),
        BugSpec("ts_20_chain_deps", "cross_module", "schedule_chain fails to link consecutive steps",
                "SchedulerService.schedule_chain submits tasks without chaining dependencies from step i-1 to step i.", (("scheduler/api.py", "deps = (prev,) if prev is not None else ()\n            self.engine.submit(task_id, fn, priority=priority, depends_on=deps)", "deps = ()\n            self.engine.submit(task_id, fn, priority=priority, depends_on=deps)"),)),
        BugSpec("ts_21_transitive_cancel", "cross_module", "cancel_with_dependents only cancels direct dependents, not transitive ones",
                "Cancelling task 'a' in chain a -> b -> c leaves 'c' pending instead of cancelling transitively.", (
                    ("scheduler/api.py", "frontier.append(t.task_id)", "self.engine.cancel(t.task_id); cancelled.append(t.task_id)"),
                    ("scheduler/models.py", "return self.state in (TaskState.DONE, TaskState.FAILED, TaskState.CANCELLED)", "return self.state in (TaskState.DONE, TaskState.FAILED)"),
                )),
    ),
)

# ===========================================================================
# REPO 2: config_parser (INI/TOML-like nested config + interpolation + schema)
# ===========================================================================
_REPO_CONFIG_PARSER = RepoBlueprint(
    repo_id="config_parser",
    split="train",
    summary="Nested INI/TOML-like config parser with interpolation, env overrides, and schema validation",
    files={
        "cfgparse/__init__.py": (
            "from .lexer import strip_comment, parse_scalar\n"
            "from .parser import parse_config\n"
            "from .interpolator import resolve_interpolations\n"
            "from .schema import SchemaField, validate_config\n"
            "from .loader import load_config\n\n"
            "__all__ = ['strip_comment', 'parse_scalar', 'parse_config', "
            "'resolve_interpolations', 'SchemaField', 'validate_config', 'load_config']\n"
        ),
        "cfgparse/lexer.py": '''from __future__ import annotations
from typing import Any


def strip_comment(line: str) -> str:
    """Strip '#' comments outside of single or double quotes."""
    in_single = False
    in_double = False
    for i, ch in enumerate(line):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            return line[:i].rstrip()
    return line.rstrip()


def parse_scalar(raw: str) -> Any:
    """Coerce raw string value into bool, int, float, list, or str."""
    s = raw.strip()
    if not s:
        return ""
    if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
        if len(s) >= 2:
            return s[1:-1]
    if s.startswith("[") and s.endswith("]"):
        inner = s[1:-1].strip()
        if not inner:
            return []
        return [parse_scalar(part) for part in inner.split(",")]
    low = s.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if low == "null" or low == "none":
        return None
    try:
        if s.startswith(("+", "-")):
            digits = s[1:]
        else:
            digits = s
        if digits.isdigit():
            return int(s)
    except ValueError:
        pass
    try:
        return float(s)
    except ValueError:
        return s
''',
        "cfgparse/parser.py": '''from __future__ import annotations
from typing import Any
from .lexer import parse_scalar, strip_comment


def _set_nested(root: dict[str, Any], path: list[str], key: str, value: Any) -> None:
    cur = root
    for part in path:
        if part not in cur:
            cur[part] = {}
        elif not isinstance(cur[part], dict):
            raise ValueError(f"Section conflict at {part!r}")
        cur = cur[part]
    cur[key] = value


def parse_config(text: str) -> dict[str, Any]:
    """Parse INI/TOML-like text supporting nested [a.b] sections and dotted keys."""
    root: dict[str, Any] = {}
    section: list[str] = []
    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        line = strip_comment(raw_line).strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            sec_name = line[1:-1].strip()
            if not sec_name or any(not p.strip() for p in sec_name.split(".")):
                raise ValueError(f"Invalid section header on line {lineno}: {raw_line!r}")
            section = [p.strip() for p in sec_name.split(".")]
            cur = root
            for part in section:
                cur = cur.setdefault(part, {})
            continue
        if "=" not in line:
            raise ValueError(f"Expected key=value on line {lineno}: {raw_line!r}")
        k_raw, v_raw = line.split("=", 1)
        k_parts = [p.strip() for p in k_raw.strip().split(".")]
        if any(not p for p in k_parts):
            raise ValueError(f"Invalid key on line {lineno}: {raw_line!r}")
        val = parse_scalar(v_raw)
        _set_nested(root, section + k_parts[:-1], k_parts[-1], val)
    return root
''',
        "cfgparse/interpolator.py": r'''from __future__ import annotations
import re
from typing import Any

_INTERP_RE = re.compile(r"\$\{([A-Za-z0-9_.:-]+)\}")


def _lookup_path(root: dict[str, Any], dotted: str) -> tuple[bool, Any]:
    cur: Any = root
    for part in dotted.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return False, None
    return True, cur


def resolve_interpolations(
    data: dict[str, Any],
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Resolve ${a.b} config refs and ${env:VAR} environment refs with cycle detection."""
    env_map = env or {}

    def resolve_val(val: Any, visiting: set[str]) -> Any:
        if isinstance(val, dict):
            return {k: resolve_val(v, visiting) for k, v in val.items()}
        if isinstance(val, list):
            return [resolve_val(v, visiting) for v in val]
        if not isinstance(val, str):
            return val

        # Full-string reference preserves non-string types (e.g. int/bool)
        full = _INTERP_RE.fullmatch(val)
        if full:
            ref = full.group(1)
            return resolve_ref(ref, visiting)

        def repl(m: re.Match[str]) -> str:
            ref = m.group(1)
            resolved = resolve_ref(ref, visiting)
            return str(resolved)

        return _INTERP_RE.sub(repl, val)

    def resolve_ref(ref: str, visiting: set[str]) -> Any:
        if ref in visiting:
            raise ValueError(f"Circular interpolation detected: {ref}")
        if ref.startswith("env:"):
            var = ref[4:]
            if var not in env_map:
                raise KeyError(f"Missing environment variable: {var}")
            return env_map[var]
        found, target = _lookup_path(data, ref)
        if not found:
            raise KeyError(f"Unknown interpolation key: {ref}")
        return resolve_val(target, visiting | {ref})

    return resolve_val(data, set())
''',
        "cfgparse/schema.py": '''from __future__ import annotations
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class SchemaField:
    path: str
    expected_type: type
    required: bool = True
    default: Any = None
    min_value: float | None = None
    max_value: float | None = None


def _get_nested(data: dict[str, Any], parts: list[str]) -> tuple[bool, Any]:
    cur: Any = data
    for p in parts:
        if isinstance(cur, dict) and p in cur:
            cur = cur[p]
        else:
            return False, None
    return True, cur


def _set_nested(data: dict[str, Any], parts: list[str], value: Any) -> None:
    cur = data
    for p in parts[:-1]:
        cur = cur.setdefault(p, {})
    cur[parts[-1]] = value


def validate_config(data: dict[str, Any], schema: list[SchemaField]) -> dict[str, Any]:
    """Validate config dict against schema, applying defaults for optional missing fields."""
    out = dict(data)
    for field in schema:
        parts = field.path.split(".")
        found, val = _get_nested(out, parts)
        if not found:
            if field.required:
                raise ValueError(f"Missing required config field: {field.path}")
            _set_nested(out, parts, field.default)
            continue
        if field.expected_type is int and isinstance(val, bool):
            raise TypeError(f"Field {field.path} expected int, got bool")
        if field.expected_type is float and isinstance(val, int) and not isinstance(val, bool):
            val = float(val)
            _set_nested(out, parts, val)
        elif not isinstance(val, field.expected_type):
            raise TypeError(
                f"Field {field.path} expected {field.expected_type.__name__}, got {type(val).__name__}"
            )
        if field.min_value is not None and val < field.min_value:
            raise ValueError(f"Field {field.path}={val} below minimum {field.min_value}")
        if field.max_value is not None and val > field.max_value:
            raise ValueError(f"Field {field.path}={val} above maximum {field.max_value}")
    return out
''',
        "cfgparse/loader.py": '''from __future__ import annotations
from typing import Any
from .interpolator import resolve_interpolations
from .lexer import parse_scalar
from .parser import parse_config
from .schema import SchemaField, validate_config


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for k, v in override.items():
        if k in merged and isinstance(merged[k], dict) and isinstance(v, dict):
            merged[k] = deep_merge(merged[k], v)
        else:
            merged[k] = v
    return merged


def apply_env_overrides(
    data: dict[str, Any],
    env: dict[str, str],
    prefix: str = "APP__",
) -> dict[str, Any]:
    """Override nested keys using env vars like APP__DB__PORT=5432."""
    out = deep_merge({}, data)
    for k, v in env.items():
        if not k.startswith(prefix):
            continue
        parts = [p.lower() for p in k[len(prefix):].split("__") if p]
        if not parts:
            continue
        cur = out
        for p in parts[:-1]:
            if p not in cur or not isinstance(cur[p], dict):
                cur[p] = {}
            cur = cur[p]
        cur[parts[-1]] = parse_scalar(v)
    return out


def load_config(
    text: str,
    *,
    override_text: str | None = None,
    env: dict[str, str] | None = None,
    env_prefix: str = "APP__",
    schema: list[SchemaField] | None = None,
) -> dict[str, Any]:
    cfg = parse_config(text)
    if override_text:
        cfg = deep_merge(cfg, parse_config(override_text))
    if env:
        cfg = apply_env_overrides(cfg, env, prefix=env_prefix)
    cfg = resolve_interpolations(cfg, env=env)
    if schema:
        cfg = validate_config(cfg, schema)
    return cfg
''',
        "tests/test_smoke.py": '''from cfgparse import load_config


def test_smoke():
    cfg = load_config("[db]\\nport = 5432\\n")
    assert cfg["db"]["port"] == 5432
''',
    },
    hidden_tests={
        "tests/test_hidden.py": '''import pytest
from cfgparse import strip_comment, parse_scalar, parse_config, resolve_interpolations, SchemaField, validate_config, load_config


def test_comments_and_scalars():
    assert strip_comment('url = "http://x#frag" # real comment') == 'url = "http://x#frag"'
    assert strip_comment("tag = 'a#b' # note") == "tag = 'a#b'"
    assert parse_scalar("true") is True
    assert parse_scalar("FALSE") is False
    assert parse_scalar("null") is None
    assert parse_scalar("-42") == -42 and type(parse_scalar("-42")) is int
    assert parse_scalar("3.14") == 3.14
    assert parse_scalar("[1, 2, true]") == [1, 2, True]
    assert parse_scalar("[]") == []


def test_nested_sections_and_dotted_keys():
    raw = """
    [server.http]
    host = "localhost"
    port = 8080
    token = "a=b=c"
    tls.enabled = true
    """
    cfg = parse_config(raw)
    assert cfg == {"server": {"http": {"host": "localhost", "port": 8080, "token": "a=b=c", "tls": {"enabled": True}}}}
    with pytest.raises(ValueError):
        parse_config("no_equals_here")
    with pytest.raises(ValueError):
        parse_config("[a..b]\\nx = 1")


def test_interpolations_and_cycles():
    raw = """
    [base]
    host = "db.internal"
    port = 5432
    [app]
    dsn = "postgres://${base.host}:${base.port}/${env:DB_NAME}"
    same_port = "${base.port}"
    """
    cfg = load_config(raw, env={"DB_NAME": "prod"})
    assert cfg["app"]["dsn"] == "postgres://db.internal:5432/prod"
    assert cfg["app"]["same_port"] == 5432
    assert isinstance(cfg["app"]["same_port"], int)
    with pytest.raises(ValueError):
        resolve_interpolations({"a": "${b}", "b": "${a}"})
    with pytest.raises(KeyError):
        resolve_interpolations({"a": "${missing}"})
    with pytest.raises(KeyError):
        resolve_interpolations({"a": "${env:NOPE}"}, env={})


def test_schema_validation_and_bounds():
    schema = [
        SchemaField("db.port", int, required=True, min_value=1, max_value=65535),
        SchemaField("db.timeout", float, required=False, default=5.0, min_value=0.1),
        SchemaField("db.ssl", bool, required=False, default=False),
    ]
    cfg = load_config("[db]\\nport = 5432\\ntimeout = 3\\n", schema=schema)
    assert cfg["db"]["port"] == 5432
    assert cfg["db"]["timeout"] == 3.0 and isinstance(cfg["db"]["timeout"], float)
    assert cfg["db"]["ssl"] is False
    with pytest.raises(TypeError):
        validate_config({"db": {"port": True}}, schema)
    with pytest.raises(ValueError):
        validate_config({"db": {"port": 70000}}, schema)
    with pytest.raises(ValueError):
        validate_config({"db": {"port": 0}}, schema)
    with pytest.raises(ValueError):
        validate_config({}, schema)


def test_deep_merge_and_env_overrides():
    base = "[db]\\nhost = 'localhost'\\nport = 5432\\n[cache]\\nttl = 60\\n"
    over = "[db]\\nport = 5433\\n"
    merged_only = load_config(base, override_text=over)
    assert merged_only["db"]["host"] == "localhost" and merged_only["db"]["port"] == 5433
    cfg = load_config(base, override_text=over, env={"APP__DB__HOST": "prod.db", "APP__CACHE__TTL": "120"})
    assert cfg["db"]["host"] == "prod.db"
    assert cfg["db"]["port"] == 5433
    assert cfg["cache"]["ttl"] == 120
'''
    },
    bugs=(
        BugSpec("cp_01_hash_in_quotes", "edge_case", "strip_comment truncates '#' inside double quotes",
                "URLs with '#' fragments inside quoted strings are truncated.", (("cfgparse/lexer.py", 'elif ch == "#" and not in_single and not in_double:', 'elif ch == "#" and not in_single:'),)),
        BugSpec("cp_02_single_quote_hash", "edge_case", "strip_comment truncates '#' inside single quotes",
                "Values wrapped in single quotes containing '#' are cut short.", (("cfgparse/lexer.py", 'elif ch == "#" and not in_single and not in_double:', 'elif ch == "#" and not in_double:'),)),
        BugSpec("cp_03_bool_case", "edge_case", "parse_scalar fails to parse uppercase FALSE/TRUE",
                "Boolean values like 'FALSE' remain strings instead of booleans.", (("cfgparse/lexer.py", "low = s.lower()", "low = s"),)),
        BugSpec("cp_04_empty_list", "edge_case", "parse_scalar('[]') returns [''] instead of empty list",
                "Empty list literals '[]' decode to a 1-element list with empty string.", (("cfgparse/lexer.py", "if not inner:\n            return []", "if not inner:\n            return ['']"),)),
        BugSpec("cp_05_negative_int", "logic_bug", "Negative integers parsed as float instead of int",
                "parse_scalar('-42') returns -42.0 instead of int -42.", (("cfgparse/lexer.py", 'if s.startswith(("+", "-")):\n            digits = s[1:]', 'if s.startswith("+"):\n            digits = s[1:]'),)),
        BugSpec("cp_06_null_scalar", "edge_case", "parse_scalar does not recognize 'null'",
                "'null' values are left as string 'null' instead of None.", (("cfgparse/lexer.py", 'if low == "null" or low == "none":', 'if low == "none":'),)),
        BugSpec("cp_07_empty_section_part", "validation_bug", "Malformed section '[a..b]' accepted without error",
                "Sections with empty dotted segments like '[a..b]' should raise ValueError.", (("cfgparse/parser.py", 'if not sec_name or any(not p.strip() for p in sec_name.split(".")):', 'if not sec_name:'),)),
        BugSpec("cp_08_missing_equals", "validation_bug", "Lines missing '=' are silently ignored",
                "Invalid config lines without '=' should raise ValueError.", (("cfgparse/parser.py", 'if "=" not in line:\n            raise ValueError(f"Expected key=value on line {lineno}: {raw_line!r}")', 'if "=" not in line:\n            continue'),)),
        BugSpec("cp_09_split_maxsplit", "edge_case", "Values containing '=' are truncated",
                "Splitting key=value without maxsplit=1 breaks values containing '='.", (("cfgparse/parser.py", 'k_raw, v_raw = line.split("=", 1)', 'k_raw, v_raw = line.split("=")[0], line.split("=")[-1]'),)),
        BugSpec("cp_10_dotted_key_section", "logic_bug", "Dotted keys ignore current section prefix",
                "Keys like `tls.enabled = true` inside `[server.http]` get placed at root instead of inside the section.", (("cfgparse/parser.py", "_set_nested(root, section + k_parts[:-1], k_parts[-1], val)", "_set_nested(root, k_parts[:-1], k_parts[-1], val)"),)),
        BugSpec("cp_11_full_interp_type", "logic_bug", "Full-value interpolation coerces int references to str",
                "`same_port = \"${base.port}\"` returns string '5432' instead of preserving int 5432.", (("cfgparse/interpolator.py", "full = _INTERP_RE.fullmatch(val)", "full = None"),)),
        BugSpec("cp_12_cycle_detect", "logic_bug", "Circular interpolation causes RecursionError instead of ValueError",
                "Self-referential or cyclic `${a}` <-> `${b}` interpolations must raise ValueError.", (("cfgparse/interpolator.py", 'if ref in visiting:\n            raise ValueError(f"Circular interpolation detected: {ref}")', 'if False:\n            raise ValueError(f"Circular interpolation detected: {ref}")'),)),
        BugSpec("cp_13_missing_env", "error_handling", "Missing ${env:VAR} returns empty string instead of KeyError",
                "Referencing an undefined environment variable must raise KeyError.", (("cfgparse/interpolator.py", 'if var not in env_map:\n                raise KeyError(f"Missing environment variable: {var}")', 'if var not in env_map:\n                return ""'),)),
        BugSpec("cp_14_env_slice", "off_by_one", "${env:VAR} slices off first letter of variable name",
                "Environment interpolation drops the first character of the env var name.", (("cfgparse/interpolator.py", "var = ref[4:]", "var = ref[5:]"),)),
        BugSpec("cp_15_bool_is_int", "validation_bug", "Schema accepts bool for int field",
                "In Python bool subclasses int, so validate_config must reject True for int fields.", (("cfgparse/schema.py", "if field.expected_type is int and isinstance(val, bool):\n            raise TypeError(f\"Field {field.path} expected int, got bool\")", "if False:\n            raise TypeError(f\"Field {field.path} expected int, got bool\")"),)),
        BugSpec("cp_16_int_to_float", "logic_bug", "Schema rejects int value for float field",
                "An integer like `timeout = 3` should be promoted to float `3.0` when schema expects float.", (("cfgparse/schema.py", "if field.expected_type is float and isinstance(val, int) and not isinstance(val, bool):", "if False and field.expected_type is float and isinstance(val, int):"),)),
        BugSpec("cp_17_min_bound", "validation_bug", "Schema ignores min_value bound",
                "Values below SchemaField.min_value fail to raise ValueError.", (("cfgparse/schema.py", "if field.min_value is not None and val < field.min_value:", "if field.min_value is not None and val > field.min_value and False:"),)),
        BugSpec("cp_18_max_bound", "validation_bug", "Schema ignores max_value bound",
                "Values above SchemaField.max_value fail to raise ValueError.", (("cfgparse/schema.py", "if field.max_value is not None and val > field.max_value:", "if field.max_value is not None and val > field.max_value * 100:"),)),
        BugSpec("cp_19_deep_merge_shallow", "state_mutation", "deep_merge overwrites entire nested sections instead of merging keys",
                "Overriding `[db] port = 5433` wipes out `[db] host` from base config.", (("cfgparse/loader.py", "merged[k] = deep_merge(merged[k], v)", "merged[k] = v"),)),
        BugSpec("cp_20_env_override_case", "cross_module", "Env overrides preserve uppercase key names instead of lowercasing",
                "APP__DB__HOST writes `DB.HOST` instead of overriding `db.host`.", (("cfgparse/loader.py", 'parts = [p.lower() for p in k[len(prefix):].split("__") if p]', 'parts = [p for p in k[len(prefix):].split("__") if p]'),)),
        BugSpec("cp_21_env_override_raw_str", "cross_module", "Env overrides skip scalar coercion and run after interpolation",
                "APP__CACHE__TTL='120' stays a string instead of int 120, and overrides don't apply before interpolation.", (
                    ("cfgparse/loader.py", "cur[parts[-1]] = parse_scalar(v)", "cur[parts[-1]] = v"),
                    ("cfgparse/schema.py", "if field.required:\n                raise ValueError(f\"Missing required config field: {field.path}\")", "if field.required and False:\n                raise ValueError(f\"Missing required config field: {field.path}\")"),
                )),
    ),
)

# ===========================================================================
# REPO 3: mini_sql (SQL-lite query engine: SELECT, WHERE, JOIN, GROUP BY, ORDER BY, LIMIT)
# ===========================================================================
_REPO_MINI_SQL = RepoBlueprint(
    repo_id="mini_sql",
    split="train",
    summary="In-memory SQL-lite query engine with WHERE, JOIN, GROUP BY, aggregates, ORDER BY, and LIMIT",
    files={
        "minisql/__init__.py": (
            "from .storage import Database, Table\n"
            "from .tokenizer import tokenize\n"
            "from .parser import parse_query\n"
            "from .executor import execute_sql\n\n"
            "__all__ = ['Database', 'Table', 'tokenize', 'parse_query', 'execute_sql']\n"
        ),
        "minisql/storage.py": '''from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Table:
    name: str
    columns: list[str]
    rows: list[dict[str, Any]] = field(default_factory=list)

    def insert(self, row: dict[str, Any]) -> None:
        missing = [c for c in self.columns if c not in row]
        if missing:
            raise ValueError(f"Missing columns {missing} for table {self.name}")
        self.rows.append({c: row[c] for c in self.columns})


class Database:
    def __init__(self) -> None:
        self.tables: dict[str, Table] = {}

    def create_table(self, name: str, columns: list[str], rows: list[dict[str, Any]] | None = None) -> Table:
        key = name.lower()
        t = Table(name=key, columns=list(columns))
        for r in (rows or []):
            t.insert(r)
        self.tables[key] = t
        return t

    def get_table(self, name: str) -> Table:
        key = name.lower()
        if key not in self.tables:
            raise KeyError(f"Unknown table: {name}")
        return self.tables[key]
''',
        "minisql/tokenizer.py": r'''from __future__ import annotations
import re

_TOKEN_RE = re.compile(
    r"""
    (?P<WS>\s+)
    |(?P<OP><=|>=|!=|<>|=|<|>)
    |(?P<NUM>-?\d+(?:\.\d+)?)
    |(?P<STR>'[^']*')
    |(?P<IDENT>[A-Za-z_][A-Za-z0-9_.*]*)
    |(?P<STAR>\*)
    |(?P<COMMA>,)
    |(?P<LPAREN>\()
    |(?P<RPAREN>\))
    """,
    re.VERBOSE,
)

KEYWORDS = {
    "SELECT", "FROM", "WHERE", "AND", "OR", "NOT", "JOIN", "INNER", "LEFT",
    "ON", "GROUP", "BY", "ORDER", "ASC", "DESC", "LIMIT", "AS", "COUNT", "SUM", "AVG", "MIN", "MAX",
}


def tokenize(sql: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    pos = 0
    while pos < len(sql):
        m = _TOKEN_RE.match(sql, pos)
        if not m:
            raise ValueError(f"Unexpected character in SQL at pos {pos}: {sql[pos:pos+10]!r}")
        pos = m.end()
        kind = m.lastgroup
        val = m.group()
        if kind == "WS":
            continue
        if kind == "IDENT" and val.upper() in KEYWORDS:
            tokens.append(("KW", val.upper()))
        else:
            tokens.append((kind or "UNKNOWN", val))
    return tokens
''',
        "minisql/ast_nodes.py": '''from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any


@dataclass
class SelectItem:
    expr: str  # column name, "*", or aggregate like "COUNT(*)"
    func: str | None = None
    arg: str | None = None
    alias: str | None = None

    @property
    def output_name(self) -> str:
        if self.alias:
            return self.alias
        if self.func:
            return f"{self.func.lower()}({self.arg})"
        return self.expr


@dataclass
class JoinClause:
    join_type: str  # "INNER" | "LEFT"
    table: str
    left_col: str
    right_col: str


@dataclass
class Query:
    select_items: list[SelectItem]
    from_table: str
    join: JoinClause | None = None
    where_expr: Any = None
    group_by: list[str] = field(default_factory=list)
    order_by: list[tuple[str, str]] = field(default_factory=list)
    limit: int | None = None
''',
        "minisql/parser.py": '''from __future__ import annotations
from typing import Any
from .ast_nodes import JoinClause, Query, SelectItem
from .tokenizer import tokenize

_AGG_FUNCS = {"COUNT", "SUM", "AVG", "MIN", "MAX"}


class _Parser:
    def __init__(self, tokens: list[tuple[str, str]]) -> None:
        self.tokens = tokens
        self.pos = 0

    def peek(self) -> tuple[str, str] | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def pop(self) -> tuple[str, str]:
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok

    def expect_kw(self, kw: str) -> None:
        tok = self.peek()
        if tok is None or tok != ("KW", kw):
            raise ValueError(f"Expected keyword {kw}, got {tok}")
        self.pop()

    def parse(self) -> Query:
        self.expect_kw("SELECT")
        items = self._parse_select_list()
        self.expect_kw("FROM")
        _, from_table = self.pop()

        join_clause: JoinClause | None = None
        if self.peek() in (("KW", "JOIN"), ("KW", "INNER"), ("KW", "LEFT")):
            join_clause = self._parse_join()

        where_expr = None
        if self.peek() == ("KW", "WHERE"):
            self.pop()
            where_expr = self._parse_or()

        group_by: list[str] = []
        if self.peek() == ("KW", "GROUP"):
            self.pop()
            self.expect_kw("BY")
            group_by.append(self.pop()[1])
            while self.peek() == ("COMMA", ","):
                self.pop()
                group_by.append(self.pop()[1])

        order_by: list[tuple[str, str]] = []
        if self.peek() == ("KW", "ORDER"):
            self.pop()
            self.expect_kw("BY")
            while True:
                col = self.pop()[1]
                direction = "ASC"
                if self.peek() in (("KW", "ASC"), ("KW", "DESC")):
                    direction = self.pop()[1]
                order_by.append((col, direction))
                if self.peek() == ("COMMA", ","):
                    self.pop()
                else:
                    break

        limit: int | None = None
        if self.peek() == ("KW", "LIMIT"):
            self.pop()
            kind, val = self.pop()
            if kind != "NUM" or "." in val:
                raise ValueError(f"LIMIT requires an integer, got {val}")
            limit = int(val)
            if limit < 0:
                raise ValueError("LIMIT must be non-negative")

        return Query(
            select_items=items,
            from_table=from_table,
            join=join_clause,
            where_expr=where_expr,
            group_by=group_by,
            order_by=order_by,
            limit=limit,
        )

    def _parse_select_list(self) -> list[SelectItem]:
        items: list[SelectItem] = []
        while True:
            tok = self.pop()
            if tok[0] == "KW" and tok[1] in _AGG_FUNCS:
                func = tok[1]
                if self.pop()[0] != "LPAREN":
                    raise ValueError(f"Expected '(' after {func}")
                arg = self.pop()[1]
                if self.pop()[0] != "RPAREN":
                    raise ValueError(f"Expected ')' after {func}({arg})")
                alias = None
                if self.peek() == ("KW", "AS"):
                    self.pop()
                    alias = self.pop()[1]
                items.append(SelectItem(expr=f"{func}({arg})", func=func, arg=arg, alias=alias))
            else:
                expr = tok[1]
                alias = None
                if self.peek() == ("KW", "AS"):
                    self.pop()
                    alias = self.pop()[1]
                items.append(SelectItem(expr=expr, alias=alias))
            if self.peek() == ("COMMA", ","):
                self.pop()
            else:
                break
        return items

    def _parse_join(self) -> JoinClause:
        join_type = "INNER"
        if self.peek() == ("KW", "LEFT"):
            join_type = "LEFT"
            self.pop()
        elif self.peek() == ("KW", "INNER"):
            self.pop()
        self.expect_kw("JOIN")
        _, table = self.pop()
        self.expect_kw("ON")
        left_col = self.pop()[1]
        op = self.pop()
        if op != ("OP", "="):
            raise ValueError(f"Expected '=' in JOIN ON, got {op}")
        right_col = self.pop()[1]
        return JoinClause(join_type=join_type, table=table, left_col=left_col, right_col=right_col)

    def _parse_or(self) -> Any:
        node = self._parse_and()
        while self.peek() == ("KW", "OR"):
            self.pop()
            right = self._parse_and()
            node = ("OR", node, right)
        return node

    def _parse_and(self) -> Any:
        node = self._parse_not()
        while self.peek() == ("KW", "AND"):
            self.pop()
            right = self._parse_not()
            node = ("AND", node, right)
        return node

    def _parse_not(self) -> Any:
        if self.peek() == ("KW", "NOT"):
            self.pop()
            return ("NOT", self._parse_not())
        if self.peek() == ("LPAREN", "("):
            self.pop()
            node = self._parse_or()
            if self.pop()[0] != "RPAREN":
                raise ValueError("Missing closing ')'")
            return node
        return self._parse_cmp()

    def _parse_cmp(self) -> Any:
        left = self.pop()
        op = self.pop()
        if op[0] != "OP":
            raise ValueError(f"Expected comparison operator, got {op}")
        right = self.pop()
        return ("CMP", op[1], left, right)


def parse_query(sql: str) -> Query:
    return _Parser(tokenize(sql)).parse()
''',
        "minisql/executor.py": '''from __future__ import annotations
from typing import Any
from .ast_nodes import Query, SelectItem
from .parser import parse_query
from .storage import Database


def _resolve_col(row: dict[str, Any], name: str) -> Any:
    if name in row:
        return row[name]
    if "." in name:
        short = name.split(".", 1)[1]
        if short in row:
            return row[short]
    raise KeyError(f"Unknown column: {name}")


def _eval_operand(row: dict[str, Any], tok: tuple[str, str]) -> Any:
    kind, val = tok
    if kind == "NUM":
        return float(val) if "." in val else int(val)
    if kind == "STR":
        return val[1:-1]
    return _resolve_col(row, val)


def _eval_where(row: dict[str, Any], expr: Any) -> bool:
    if expr is None:
        return True
    tag = expr[0]
    if tag == "AND":
        return _eval_where(row, expr[1]) and _eval_where(row, expr[2])
    if tag == "OR":
        return _eval_where(row, expr[1]) or _eval_where(row, expr[2])
    if tag == "NOT":
        return not _eval_where(row, expr[1])
    if tag == "CMP":
        _, op, ltok, rtok = expr
        lv = _eval_operand(row, ltok)
        rv = _eval_operand(row, rtok)
        if lv is None or rv is None:
            return False
        if op == "=":
            return lv == rv
        if op in ("!=", "<>"):
            return lv != rv
        if op == "<":
            return lv < rv
        if op == "<=":
            return lv <= rv
        if op == ">":
            return lv > rv
        if op == ">=":
            return lv >= rv
    raise ValueError(f"Unsupported WHERE expression: {expr}")


def _compute_agg(func: str, arg: str, rows: list[dict[str, Any]]) -> Any:
    if func == "COUNT":
        if arg == "*":
            return len(rows)
        return sum(1 for r in rows if _resolve_col(r, arg) is not None)
    vals = [_resolve_col(r, arg) for r in rows if _resolve_col(r, arg) is not None]
    if not vals:
        return None
    if func == "SUM":
        return sum(vals)
    if func == "AVG":
        return sum(vals) / len(vals)
    if func == "MIN":
        return min(vals)
    if func == "MAX":
        return max(vals)
    raise ValueError(f"Unknown aggregate: {func}")


def execute_sql(db: Database, sql: str) -> list[dict[str, Any]]:
    q: Query = parse_query(sql)
    base_tbl = db.get_table(q.from_table)
    rows: list[dict[str, Any]] = []
    for r in base_tbl.rows:
        tagged = dict(r)
        for k, v in r.items():
            tagged[f"{base_tbl.name}.{k}"] = v
        rows.append(tagged)

    if q.join is not None:
        right_tbl = db.get_table(q.join.table)
        joined: list[dict[str, Any]] = []
        for lr in rows:
            lval = _resolve_col(lr, q.join.left_col)
            matched = False
            for rr in right_tbl.rows:
                rr_tagged = {f"{right_tbl.name}.{k}": v for k, v in rr.items()}
                rval = _resolve_col({**rr, **rr_tagged}, q.join.right_col)
                if lval == rval:
                    matched = True
                    combined = dict(lr)
                    for k, v in rr.items():
                        combined.setdefault(k, v)
                        combined[f"{right_tbl.name}.{k}"] = v
                    joined.append(combined)
            if not matched and q.join.join_type == "LEFT":
                combined = dict(lr)
                for k in right_tbl.columns:
                    combined.setdefault(k, None)
                    combined[f"{right_tbl.name}.{k}"] = None
                joined.append(combined)
        rows = joined

    rows = [r for r in rows if _eval_where(r, q.where_expr)]

    has_agg = any(item.func is not None for item in q.select_items)
    if q.group_by or has_agg:
        groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
        if q.group_by:
            for r in rows:
                key = tuple(_resolve_col(r, col) for col in q.group_by)
                groups.setdefault(key, []).append(r)
        else:
            groups[()] = rows

        out_rows: list[dict[str, Any]] = []
        for _, grp_rows in groups.items():
            out: dict[str, Any] = {}
            for item in q.select_items:
                if item.func is not None and item.arg is not None:
                    out[item.output_name] = _compute_agg(item.func, item.arg, grp_rows)
                else:
                    out[item.output_name] = _resolve_col(grp_rows[0], item.expr) if grp_rows else None
            out_rows.append(out)
    else:
        out_rows = []
        for r in rows:
            out = {}
            for item in q.select_items:
                if item.expr == "*":
                    for c in base_tbl.columns:
                        out[c] = r[c]
                else:
                    out[item.output_name] = _resolve_col(r, item.expr)
            out_rows.append(out)

    # Multi-key ORDER BY applied right-to-left using Python's stable sort
    for col, direction in reversed(q.order_by):
        rev = direction == "DESC"
        out_rows.sort(
            key=lambda row, c=col: (row.get(c) is None, row.get(c)),
            reverse=rev,
        )

    if q.limit is not None:
        out_rows = out_rows[: q.limit]

    return out_rows
''',
        "tests/test_smoke.py": '''from minisql import Database, execute_sql


def test_smoke():
    db = Database()
    db.create_table("items", ["id", "val"], [{"id": 1, "val": 10}])
    assert execute_sql(db, "SELECT id, val FROM items") == [{"id": 1, "val": 10}]
''',
    },
    hidden_tests={
        "tests/test_hidden.py": '''import pytest
from minisql import Database, execute_sql


def _make_db():
    db = Database()
    db.create_table("users", ["id", "name", "dept", "age"], [
        {"id": 1, "name": "Alice", "dept": "eng", "age": 30},
        {"id": 2, "name": "Bob", "dept": "eng", "age": 25},
        {"id": 3, "name": "Cara", "dept": "sales", "age": 35},
        {"id": 4, "name": "Dan", "dept": "ops", "age": 28},
    ])
    db.create_table("orders", ["oid", "user_id", "amount"], [
        {"oid": 10, "user_id": 1, "amount": 100},
        {"oid": 11, "user_id": 1, "amount": 250},
        {"oid": 12, "user_id": 3, "amount": 50},
        {"oid": 13, "user_id": 2, "amount": None},
    ])
    return db


def test_where_precedence_and_not():
    db = _make_db()
    # AND binds tighter than OR: dept='sales' OR (dept='eng' AND age <= 26) -> Bob, Cara
    res = execute_sql(db, "SELECT name FROM USERS WHERE dept = 'sales' OR dept = 'eng' AND age <= 26 ORDER BY name ASC")
    assert [r["name"] for r in res] == ["Bob", "Cara"]
    res_gte = execute_sql(db, "SELECT name FROM users WHERE age >= 30 ORDER BY name ASC")
    assert [r["name"] for r in res_gte] == ["Alice", "Cara"]
    res_not = execute_sql(db, "SELECT name FROM users WHERE NOT (dept = 'eng' OR age > 30) ORDER BY name ASC")
    assert [r["name"] for r in res_not] == ["Dan"]
    res_neq = execute_sql(db, "SELECT name FROM users WHERE dept <> 'eng' AND age <= 28")
    assert [r["name"] for r in res_neq] == ["Dan"]
    # NULL comparisons must evaluate False
    res_null = execute_sql(db, "SELECT oid FROM orders WHERE amount > 0 ORDER BY oid ASC")
    assert [r["oid"] for r in res_null] == [10, 11, 12]


def test_inner_and_left_join():
    db = _make_db()
    inner = execute_sql(db, "SELECT users.name AS uname, orders.amount AS amt FROM users INNER JOIN orders ON users.id = orders.user_id ORDER BY orders.oid ASC")
    assert len(inner) == 4
    assert inner[0] == {"uname": "Alice", "amt": 100}
    left = execute_sql(db, "SELECT users.name AS uname, orders.amount AS amt FROM users LEFT JOIN orders ON users.id = orders.user_id WHERE users.id = 4")
    assert left == [{"uname": "Dan", "amt": None}]


def test_group_by_and_aggregates():
    db = _make_db()
    res = execute_sql(db, "SELECT dept, COUNT(*) AS n, AVG(age) AS avg_age, MIN(age) AS mn, MAX(age) AS mx FROM users GROUP BY dept ORDER BY n DESC, dept ASC")
    assert res[0] == {"dept": "eng", "n": 2, "avg_age": 27.5, "mn": 25, "mx": 30}
    assert [r["dept"] for r in res] == ["eng", "ops", "sales"]
    cnt_nonnull = execute_sql(db, "SELECT COUNT(amount) AS c, SUM(amount) AS s FROM orders")
    assert cnt_nonnull == [{"c": 3, "s": 400}]


def test_limit_and_order_multi_key():
    db = _make_db()
    res = execute_sql(db, "SELECT name, dept, age FROM users ORDER BY dept ASC, age DESC LIMIT 2")
    assert [r["name"] for r in res] == ["Alice", "Bob"]
    assert execute_sql(db, "SELECT name FROM users LIMIT 0") == []
    with pytest.raises(ValueError):
        execute_sql(db, "SELECT name FROM users LIMIT -1")


def test_validation_errors():
    db = _make_db()
    with pytest.raises(KeyError):
        execute_sql(db, "SELECT id FROM nonexistent")
    with pytest.raises(ValueError):
        db.get_table("users").insert({"id": 99})
'''
    },
    bugs=(
        BugSpec("sql_01_and_or_prec", "precedence_bug", "OR binds tighter than AND in WHERE parser",
                "Queries combining OR and AND evaluate in wrong operator precedence order.", (
                    ("minisql/parser.py", "where_expr = self._parse_or()", "where_expr = self._parse_and()"),
                    ("minisql/parser.py", '    def _parse_or(self) -> Any:\n        node = self._parse_and()\n        while self.peek() == ("KW", "OR"):\n            self.pop()\n            right = self._parse_and()\n            node = ("OR", node, right)\n        return node\n\n    def _parse_and(self) -> Any:\n        node = self._parse_not()\n        while self.peek() == ("KW", "AND"):\n            self.pop()\n            right = self._parse_not()\n            node = ("AND", node, right)\n        return node', '    def _parse_or(self) -> Any:\n        node = self._parse_not()\n        while self.peek() == ("KW", "OR"):\n            self.pop()\n            right = self._parse_not()\n            node = ("OR", node, right)\n        return node\n\n    def _parse_and(self) -> Any:\n        node = self._parse_or()\n        while self.peek() == ("KW", "AND"):\n            self.pop()\n            right = self._parse_or()\n            node = ("AND", node, right)\n        return node'),
                )),
        BugSpec("sql_02_not_eval", "logic_bug", "NOT expression in WHERE fails to negate condition",
                "WHERE NOT (...) returns rows matching the inner predicate instead of negating it.", (("minisql/executor.py", "if tag == \"NOT\":\n        return not _eval_where(row, expr[1])", "if tag == \"NOT\":\n        return _eval_where(row, expr[1])"),)),
        BugSpec("sql_03_neq_diamond", "edge_case", "SQL '<>' not-equals operator is unsupported",
                "Queries using `dept <> 'eng'` fail to match rows.", (("minisql/executor.py", 'if op in ("!=", "<>"):', 'if op == "!=":'),)),
        BugSpec("sql_04_gte_offbyone", "off_by_one", "'>=' operator behaves like '>'",
                "Boundary values equal to the threshold are excluded by '>='.", (("minisql/executor.py", 'if op == ">=":\n            return lv >= rv', 'if op == ">=":\n            return lv > rv'),)),
        BugSpec("sql_05_lte_offbyone", "off_by_one", "'<=' operator behaves like '<'",
                "Boundary values equal to the threshold are excluded by '<='.", (("minisql/executor.py", 'if op == "<=":\n            return lv <= rv', 'if op == "<=":\n            return lv < rv'),)),
        BugSpec("sql_06_left_join_drops", "logic_bug", "LEFT JOIN drops unmatched left rows",
                "LEFT JOIN acts like INNER JOIN and drops rows with no right-table match.", (("minisql/executor.py", 'if not matched and q.join.join_type == "LEFT":', 'if not matched and q.join.join_type == "RIGHT":'),)),
        BugSpec("sql_07_join_type_ignored", "cross_module", "Parser ignores LEFT keyword on LEFT JOIN",
                "LEFT JOIN is always parsed as INNER JOIN.", (("minisql/parser.py", 'if self.peek() == ("KW", "LEFT"):\n            join_type = "LEFT"\n            self.pop()', 'if self.peek() == ("KW", "LEFT"):\n            self.pop()'),)),
        BugSpec("sql_08_count_col_nulls", "edge_case", "COUNT(col) counts NULL values",
                "COUNT(amount) should count only non-NULL values, unlike COUNT(*).", (("minisql/executor.py", "return sum(1 for r in rows if _resolve_col(r, arg) is not None)", "return len(rows)"),)),
        BugSpec("sql_09_avg_integer_div", "logic_bug", "AVG aggregate uses floor division instead of float division",
                "AVG(age) truncates 27.5 to 27.", (("minisql/executor.py", "return sum(vals) / len(vals)", "return sum(vals) // len(vals)"),)),
        BugSpec("sql_10_min_max_swap", "logic_bug", "MIN and MAX aggregates are swapped",
                "MIN(age) returns the maximum value and MAX(age) returns the minimum.", (("minisql/executor.py", 'if func == "MIN":\n        return min(vals)\n    if func == "MAX":\n        return max(vals)', 'if func == "MIN":\n        return max(vals)\n    if func == "MAX":\n        return min(vals)'),)),
        BugSpec("sql_11_limit_zero", "edge_case", "LIMIT 0 returns all rows instead of empty list",
                "Query with LIMIT 0 ignores the limit because 0 is falsy.", (("minisql/executor.py", "if q.limit is not None:\n        out_rows = out_rows[: q.limit]", "if q.limit:\n        out_rows = out_rows[: q.limit]"),)),
        BugSpec("sql_12_limit_negative", "validation_bug", "Negative LIMIT is accepted instead of raising ValueError",
                "LIMIT -1 returns all-but-last row instead of raising ValueError.", (("minisql/parser.py", 'if limit < 0:\n                raise ValueError("LIMIT must be non-negative")', 'if limit < -10:\n                raise ValueError("LIMIT must be non-negative")'),)),
        BugSpec("sql_13_order_by_multi", "logic_bug", "Multi-column ORDER BY applies sort keys in wrong priority order",
                "ORDER BY dept ASC, age DESC sorts primarily by age instead of dept.", (("minisql/executor.py", "for col, direction in reversed(q.order_by):", "for col, direction in q.order_by:"),)),
        BugSpec("sql_14_order_by_desc", "logic_bug", "ORDER BY DESC sorts ascending",
                "DESC direction flag in ORDER BY is not reversed.", (("minisql/executor.py", 'rev = direction == "DESC"', 'rev = False'),)),
        BugSpec("sql_15_alias_ignored", "cross_module", "Column aliases via AS are ignored in output dict",
                "SELECT users.name AS uname returns key 'users.name' instead of 'uname'.", (("minisql/ast_nodes.py", "if self.alias:\n            return self.alias", "if False:\n            return self.alias"),)),
        BugSpec("sql_16_table_case", "edge_case", "Database table lookup is case-sensitive",
                "Querying table names with different casing raises KeyError.", (("minisql/storage.py", "key = name.lower()\n        if key not in self.tables:", "key = name\n        if key not in self.tables:"),)),
        BugSpec("sql_17_insert_missing_col", "validation_bug", "Table.insert allows missing required columns",
                "Inserting a row missing required table columns should raise ValueError.", (("minisql/storage.py", 'if missing:\n            raise ValueError(f"Missing columns {missing} for table {self.name}")', 'if False:\n            raise ValueError(f"Missing columns {missing} for table {self.name}")'),)),
        BugSpec("sql_18_string_quotes_kept", "edge_case", "String literals keep surrounding single quotes during WHERE evaluation",
                "Comparing dept = 'eng' fails because quotes are not stripped from 'eng'.", (("minisql/executor.py", 'if kind == "STR":\n        return val[1:-1]', 'if kind == "STR":\n        return val'),)),
        BugSpec("sql_19_null_cmp_true", "edge_case", "Comparing NULL in WHERE evaluates to True instead of False",
                "Rows with NULL column values incorrectly pass WHERE comparisons.", (("minisql/executor.py", "if lv is None or rv is None:\n            return False", "if lv is None or rv is None:\n            return True"),)),
        BugSpec("sql_20_agg_sum_includes_zero_bug", "logic_bug", "SUM aggregate returns count instead of sum",
                "SUM(amount) returns the number of non-null rows instead of summing their values.", (("minisql/executor.py", 'if func == "SUM":\n        return sum(vals)', 'if func == "SUM":\n        return len(vals)'),)),
        BugSpec("sql_21_join_prefix_order", "cross_module", "Qualified column resolution fails after JOIN and aliases fail",
                "Joined queries referencing `orders.amount` fail to preserve qualified table prefixes.", (
                    ("minisql/executor.py", 'combined[f"{right_tbl.name}.{k}"] = v', 'combined[k] = v'),
                    ("minisql/parser.py", 'if self.peek() == ("KW", "AS"):\n                    self.pop()\n                    alias = self.pop()[1]\n                items.append(SelectItem(expr=expr, alias=alias))', 'if self.peek() == ("KW", "AS"):\n                    self.pop()\n                    self.pop()\n                items.append(SelectItem(expr=expr, alias=None))'),
                )),
    ),
)

# ===========================================================================
# REPO 4: http_router (URL matcher with params, wildcards, query, middleware)
# ===========================================================================
_REPO_HTTP_ROUTER = RepoBlueprint(
    repo_id="http_router",
    split="train",
    summary="HTTP router with path params, wildcards, query parsing, and middleware chain",
    files={
        "httprouter/__init__.py": (
            "from .request import Request, Response, parse_query_string\n"
            "from .trie import RouteTrie\n"
            "from .middleware import MiddlewareChain, cors_middleware, auth_middleware\n"
            "from .router import Router\n"
            "from .app import MiniApp\n\n"
            "__all__ = ['Request', 'Response', 'parse_query_string', 'RouteTrie', "
            "'MiddlewareChain', 'cors_middleware', 'auth_middleware', 'Router', 'MiniApp']\n"
        ),
        "httprouter/request.py": '''from __future__ import annotations
from dataclasses import dataclass, field
from urllib.parse import unquote_plus


def parse_query_string(qs: str) -> dict[str, list[str]]:
    """Parse URL query string into multi-value dict with URL decoding."""
    out: dict[str, list[str]] = {}
    if not qs:
        return out
    for pair in qs.split("&"):
        if not pair:
            continue
        if "=" in pair:
            k, v = pair.split("=", 1)
        else:
            k, v = pair, ""
        key = unquote_plus(k)
        val = unquote_plus(v)
        out.setdefault(key, []).append(val)
    return out


@dataclass
class Request:
    method: str
    raw_path: str
    headers: dict[str, str] = field(default_factory=dict)
    body: str = ""
    params: dict[str, str] = field(default_factory=dict)
    path: str = ""
    query: dict[str, list[str]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.method = self.method.upper()
        self.headers = {k.lower(): v for k, v in self.headers.items()}
        if "?" in self.raw_path:
            p, qs = self.raw_path.split("?", 1)
        else:
            p, qs = self.raw_path, ""
        self.path = p if p.startswith("/") else "/" + p
        self.query = parse_query_string(qs)

    def header(self, name: str, default: str | None = None) -> str | None:
        return self.headers.get(name.lower(), default)


@dataclass
class Response:
    status: int
    body: str = ""
    headers: dict[str, str] = field(default_factory=dict)
''',
        "httprouter/trie.py": '''from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any


@dataclass
class _Node:
    static: dict[str, _Node] = field(default_factory=dict)
    param_name: str | None = None
    param_child: _Node | None = None
    wildcard_name: str | None = None
    wildcard_child: _Node | None = None
    handlers: dict[str, Any] = field(default_factory=dict)


def _split_segments(path: str) -> list[str]:
    cleaned = path.strip("/")
    return cleaned.split("/") if cleaned else []


class RouteTrie:
    """Prefix trie with precedence: static > :param > *wildcard."""

    def __init__(self) -> None:
        self.root = _Node()

    def add(self, method: str, path: str, handler: Any) -> None:
        segs = _split_segments(path)
        node = self.root
        for i, seg in enumerate(segs):
            if seg.startswith("*"):
                if i != len(segs) - 1:
                    raise ValueError("Wildcard segment must be the last segment")
                name = seg[1:] or "wildcard"
                if node.wildcard_child is None:
                    node.wildcard_child = _Node()
                    node.wildcard_name = name
                node = node.wildcard_child
            elif seg.startswith(":"):
                name = seg[1:]
                if not name:
                    raise ValueError("Parameter name cannot be empty")
                if node.param_child is None:
                    node.param_child = _Node()
                    node.param_name = name
                elif node.param_name != name:
                    raise ValueError(f"Conflicting param names {node.param_name!r} vs {name!r}")
                node = node.param_child
            else:
                node = node.static.setdefault(seg, _Node())
        node.handlers[method.upper()] = handler

    def match(self, method: str, path: str) -> tuple[Any | None, dict[str, str], list[str]]:
        """Return (handler, params, allowed_methods)."""
        segs = _split_segments(path)
        result = self._search(self.root, segs, 0, {})
        if result is None:
            return None, {}, []
        node, params = result
        m = method.upper()
        if m in node.handlers:
            return node.handlers[m], params, sorted(node.handlers.keys())
        if m == "HEAD" and "GET" in node.handlers:
            return node.handlers["GET"], params, sorted(node.handlers.keys())
        return None, params, sorted(node.handlers.keys())

    def _search(
        self, node: _Node, segs: list[str], idx: int, params: dict[str, str]
    ) -> tuple[_Node, dict[str, str]] | None:
        if idx == len(segs):
            if node.handlers:
                return node, params
            if node.wildcard_child is not None and node.wildcard_child.handlers:
                p2 = dict(params)
                p2[node.wildcard_name or "wildcard"] = ""
                return node.wildcard_child, p2
            return None

        seg = segs[idx]
        # 1. Exact static match first
        if seg in node.static:
            found = self._search(node.static[seg], segs, idx + 1, params)
            if found is not None:
                return found

        # 2. Parameter match second
        if node.param_child is not None and node.param_name is not None:
            p2 = dict(params)
            p2[node.param_name] = seg
            found = self._search(node.param_child, segs, idx + 1, p2)
            if found is not None:
                return found

        # 3. Catch-all wildcard last
        if node.wildcard_child is not None and node.wildcard_child.handlers:
            p2 = dict(params)
            p2[node.wildcard_name or "wildcard"] = "/".join(segs[idx:])
            return node.wildcard_child, p2

        return None
''',
        "httprouter/middleware.py": '''from __future__ import annotations
from typing import Callable
from .request import Request, Response

HandlerFn = Callable[[Request], Response]
MiddlewareFn = Callable[[Request, HandlerFn], Response]


class MiddlewareChain:
    def __init__(self, middlewares: list[MiddlewareFn] | None = None) -> None:
        self._mws: list[MiddlewareFn] = list(middlewares or [])

    def use(self, mw: MiddlewareFn) -> None:
        self._mws.append(mw)

    def wrap(self, handler: HandlerFn) -> HandlerFn:
        fn = handler
        for mw in reversed(self._mws):
            nxt = fn
            fn = lambda req, m=mw, h=nxt: m(req, h)
        return fn


def cors_middleware(allow_origin: str = "*") -> MiddlewareFn:
    def _mw(req: Request, nxt: HandlerFn) -> Response:
        if req.method == "OPTIONS":
            return Response(
                status=204,
                headers={
                    "access-control-allow-origin": allow_origin,
                    "access-control-allow-methods": "GET, POST, PUT, DELETE, OPTIONS",
                },
            )
        resp = nxt(req)
        resp.headers["access-control-allow-origin"] = allow_origin
        return resp
    return _mw


def auth_middleware(valid_tokens: set[str], exempt_paths: set[str] | None = None) -> MiddlewareFn:
    exempt = exempt_paths or set()

    def _mw(req: Request, nxt: HandlerFn) -> Response:
        if req.path in exempt:
            return nxt(req)
        auth = req.header("authorization")
        if not auth or not auth.startswith("Bearer "):
            return Response(status=401, body="Unauthorized")
        token = auth[len("Bearer "):].strip()
        if token not in valid_tokens:
            return Response(status=403, body="Forbidden")
        return nxt(req)
    return _mw
''',
        "httprouter/router.py": '''from __future__ import annotations
from .middleware import HandlerFn
from .request import Request, Response
from .trie import RouteTrie


class Router:
    def __init__(self, prefix: str = "") -> None:
        self.prefix = prefix.rstrip("/")
        self.trie = RouteTrie()

    def _full_path(self, path: str) -> str:
        if not path.startswith("/"):
            path = "/" + path
        return f"{self.prefix}{path}" if self.prefix else path

    def add_route(self, method: str, path: str, handler: HandlerFn) -> None:
        self.trie.add(method, self._full_path(path), handler)

    def dispatch(self, req: Request) -> Response:
        handler, params, allowed = self.trie.match(req.method, req.path)
        if handler is not None:
            req.params = params
            resp = handler(req)
            if req.method == "HEAD":
                return Response(status=resp.status, body="", headers=dict(resp.headers))
            return resp
        if allowed:
            return Response(status=405, body="Method Not Allowed", headers={"allow": ", ".join(allowed)})
        return Response(status=404, body="Not Found")
''',
        "httprouter/app.py": '''from __future__ import annotations
from .middleware import HandlerFn, MiddlewareChain, MiddlewareFn
from .request import Request, Response
from .router import Router


class MiniApp:
    def __init__(self, prefix: str = "") -> None:
        self.router = Router(prefix=prefix)
        self.chain = MiddlewareChain()

    def use(self, mw: MiddlewareFn) -> None:
        self.chain.use(mw)

    def route(self, method: str, path: str, handler: HandlerFn) -> None:
        self.router.add_route(method, path, handler)

    def handle(self, req: Request) -> Response:
        wrapped = self.chain.wrap(self.router.dispatch)
        return wrapped(req)
''',
        "tests/test_smoke.py": '''from httprouter import MiniApp, Request, Response


def test_smoke():
    app = MiniApp()
    app.route("GET", "/ping", lambda req: Response(200, "pong"))
    assert app.handle(Request("GET", "/ping")).body == "pong"
''',
    },
    hidden_tests={
        "tests/test_hidden.py": '''import pytest
from httprouter import MiniApp, Request, Response, cors_middleware, auth_middleware, parse_query_string


def test_query_and_headers():
    q = parse_query_string("tag=a+b&tag=c%2Fd&empty&k=x=y")
    assert q == {"tag": ["a b", "c/d"], "empty": [""], "k": ["x=y"]}
    req = Request("get", "/items?x=1", headers={"X-Api-Key": "secret"})
    assert req.method == "GET"
    assert req.header("x-api-key") == "secret"
    assert req.path == "/items"
    assert req.query == {"x": ["1"]}


def test_trie_precedence_and_wildcards():
    app = MiniApp()
    app.route("GET", "/users/me", lambda r: Response(200, "self"))
    app.route("GET", "/users/:id", lambda r: Response(200, f"user:{r.params['id']}"))
    app.route("GET", "/files/*filepath", lambda r: Response(200, f"file:{r.params['filepath']}"))
    assert app.handle(Request("GET", "/users/me")).body == "self"
    assert app.handle(Request("GET", "/users/42")).body == "user:42"
    assert app.handle(Request("GET", "/files/a/b/c.txt")).body == "file:a/b/c.txt"
    assert app.handle(Request("GET", "/files/")).body == "file:"
    with pytest.raises(ValueError):
        app.route("GET", "/a/*bad/b", lambda r: Response(200))
    with pytest.raises(ValueError):
        app.route("GET", "/users/:uid/posts", lambda r: Response(200))


def test_404_405_and_head():
    app = MiniApp(prefix="/api/v1/")
    app.route("GET", "/books", lambda r: Response(200, "list", {"x-total": "3"}))
    app.route("POST", "/books", lambda r: Response(201, "created"))
    assert app.handle(Request("GET", "/api/v1/missing")).status == 404
    r405 = app.handle(Request("DELETE", "/api/v1/books"))
    assert r405.status == 405 and "GET" in r405.headers["allow"] and "POST" in r405.headers["allow"]
    rhead = app.handle(Request("HEAD", "/api/v1/books"))
    assert rhead.status == 200 and rhead.body == "" and rhead.headers["x-total"] == "3"


def test_middleware_order_cors_auth():
    app = MiniApp()
    trace = []

    def mw1(req, nxt):
        trace.append("mw1-in")
        resp = nxt(req)
        trace.append("mw1-out")
        return resp

    def mw2(req, nxt):
        trace.append("mw2-in")
        resp = nxt(req)
        trace.append("mw2-out")
        return resp

    app.use(mw1)
    app.use(mw2)
    app.use(cors_middleware("https://example.com"))
    app.use(auth_middleware({"tok123"}, exempt_paths={"/health"}))
    app.route("GET", "/health", lambda r: Response(200, "ok"))
    app.route("GET", "/secret", lambda r: Response(200, "treasure"))

    assert app.handle(Request("GET", "/health")).status == 200
    assert trace == ["mw1-in", "mw2-in", "mw2-out", "mw1-out"]
    opt = app.handle(Request("OPTIONS", "/secret"))
    assert opt.status == 204 and opt.headers["access-control-allow-origin"] == "https://example.com"
    assert app.handle(Request("GET", "/secret")).status == 401
    assert app.handle(Request("GET", "/secret", headers={"Authorization": "Bearer wrong"})).status == 403
    ok = app.handle(Request("GET", "/secret", headers={"Authorization": "Bearer tok123"}))
    assert ok.status == 200 and ok.body == "treasure" and ok.headers["access-control-allow-origin"] == "https://example.com"
'''
    },
    bugs=(
        BugSpec("hr_01_qs_unquote", "edge_case", "Query string values are not URL-decoded",
                "Encoded spaces '+' and '%2F' remain raw in Request.query.", (("httprouter/request.py", "val = unquote_plus(v)", "val = v"),)),
        BugSpec("hr_02_qs_multi_val", "state_mutation", "Repeated query keys overwrite previous values",
                "Query string `tag=a&tag=b` only retains the last value instead of both.", (("httprouter/request.py", "out.setdefault(key, []).append(val)", "out[key] = [val]"),)),
        BugSpec("hr_03_qs_equals_in_val", "edge_case", "Query parameter values containing '=' are broken",
                "Query param `k=x=y` fails to preserve `x=y`.", (("httprouter/request.py", 'k, v = pair.split("=", 1)', 'k, v = pair.split("=")[0], pair.split("=")[-1]'),)),
        BugSpec("hr_04_header_case", "edge_case", "Request.header lookup is case-sensitive",
                "Mixed-case headers like 'X-Api-Key' cannot be looked up via `req.header('x-api-key')`.", (("httprouter/request.py", "self.headers = {k.lower(): v for k, v in self.headers.items()}", "self.headers = dict(self.headers)"),)),
        BugSpec("hr_05_method_case", "edge_case", "Lowercase HTTP methods fail to match routes",
                "Request('get', '/items') returns 404/405 because method isn't uppercased.", (("httprouter/request.py", "self.method = self.method.upper()", "self.method = self.method"),)),
        BugSpec("hr_06_param_before_static", "precedence_bug", "Dynamic :param route shadows static route",
                "GET /users/me matches /users/:id instead of static /users/me.", (("httprouter/trie.py", """        # 1. Exact static match first
        if seg in node.static:
            found = self._search(node.static[seg], segs, idx + 1, params)
            if found is not None:
                return found

        # 2. Parameter match second
        if node.param_child is not None and node.param_name is not None:
            p2 = dict(params)
            p2[node.param_name] = seg
            found = self._search(node.param_child, segs, idx + 1, p2)
            if found is not None:
                return found""", """        # 2. Parameter match first (BUG)
        if node.param_child is not None and node.param_name is not None:
            p2 = dict(params)
            p2[node.param_name] = seg
            found = self._search(node.param_child, segs, idx + 1, p2)
            if found is not None:
                return found

        if seg in node.static:
            found = self._search(node.static[seg], segs, idx + 1, params)
            if found is not None:
                return found"""),)),
        BugSpec("hr_07_wildcard_mid_path", "validation_bug", "Wildcard in non-terminal segment allowed silently",
                "Registering `/a/*bad/b` should raise ValueError.", (("httprouter/trie.py", 'if i != len(segs) - 1:\n                    raise ValueError("Wildcard segment must be the last segment")', 'if False:\n                    raise ValueError("Wildcard segment must be the last segment")'),)),
        BugSpec("hr_08_wildcard_empty", "edge_case", "Wildcard route fails to match empty trailing path",
                "GET /files/ fails to match `/files/*filepath` with filepath=''.", (("httprouter/trie.py", 'if node.wildcard_child is not None and node.wildcard_child.handlers:\n                p2 = dict(params)\n                p2[node.wildcard_name or "wildcard"] = ""\n                return node.wildcard_child, p2', 'if False:\n                return None'),)),
        BugSpec("hr_09_wildcard_only_one_seg", "logic_bug", "Wildcard only captures first remaining segment",
                "`/files/a/b/c.txt` captures only 'a' instead of 'a/b/c.txt'.", (("httprouter/trie.py", 'p2[node.wildcard_name or "wildcard"] = "/".join(segs[idx:])', 'p2[node.wildcard_name or "wildcard"] = segs[idx]'),)),
        BugSpec("hr_10_conflicting_param", "validation_bug", "Conflicting param names at same depth silently overwrite",
                "Registering `/users/:id` and `/users/:uid/posts` should raise ValueError.", (("httprouter/trie.py", 'elif node.param_name != name:\n                    raise ValueError(f"Conflicting param names {node.param_name!r} vs {name!r}")', 'elif node.param_name != name:\n                    node.param_name = name'),)),
        BugSpec("hr_11_head_fallback", "feature_regression", "HEAD requests to GET routes return 405",
                "HEAD should dispatch to GET handler and return empty body with GET headers.", (("httprouter/trie.py", 'if m == "HEAD" and "GET" in node.handlers:\n            return node.handlers["GET"], params, sorted(node.handlers.keys())', 'if False:\n            return None, params, []'),)),
        BugSpec("hr_12_head_strips_body", "logic_bug", "HEAD response includes non-empty GET body",
                "HEAD responses must return empty body while preserving status and headers.", (("httprouter/router.py", 'if req.method == "HEAD":\n                return Response(status=resp.status, body="", headers=dict(resp.headers))', 'if req.method == "HEAD":\n                return resp'),)),
        BugSpec("hr_13_405_vs_404", "logic_bug", "Disallowed method returns 404 instead of 405 with Allow header",
                "DELETE /books when GET/POST exist should return 405 Method Not Allowed.", (("httprouter/router.py", 'if allowed:\n            return Response(status=405, body="Method Not Allowed", headers={"allow": ", ".join(allowed)})', 'if False:\n            return Response(status=405)'),)),
        BugSpec("hr_14_prefix_double_slash", "edge_case", "Router prefix with trailing slash creates broken paths",
                "MiniApp(prefix='/api/v1/') fails to match '/api/v1/books'.", (("httprouter/router.py", 'self.prefix = prefix.rstrip("/")', 'self.prefix = prefix'),)),
        BugSpec("hr_15_mw_reversed_order", "logic_bug", "MiddlewareChain executes middlewares in reverse registration order",
                "Middlewares registered as mw1 then mw2 run mw2-in before mw1-in.", (("httprouter/middleware.py", "for mw in reversed(self._mws):", "for mw in self._mws:"),)),
        BugSpec("hr_16_cors_options", "feature_regression", "CORS middleware does not short-circuit OPTIONS preflight with 204",
                "OPTIONS requests pass through to auth/router instead of returning 204.", (("httprouter/middleware.py", 'if req.method == "OPTIONS":', 'if req.method == "TRACE":'),)),
        BugSpec("hr_17_cors_header_missing", "state_mutation", "CORS middleware omits Access-Control-Allow-Origin on normal responses",
                "Non-OPTIONS responses are missing access-control-allow-origin header.", (("httprouter/middleware.py", 'resp.headers["access-control-allow-origin"] = allow_origin', 'pass'),)),
        BugSpec("hr_18_auth_exempt", "logic_bug", "Auth middleware blocks exempt paths like /health",
                "Exempt paths return 401 when no Authorization header is sent.", (("httprouter/middleware.py", "if req.path in exempt:\n            return nxt(req)", "if False:\n            return nxt(req)"),)),
        BugSpec("hr_19_auth_403_vs_401", "error_handling", "Invalid Bearer token returns 401 instead of 403",
                "Missing Authorization should be 401, while wrong Bearer token must be 403.", (("httprouter/middleware.py", 'if token not in valid_tokens:\n            return Response(status=403, body="Forbidden")', 'if token not in valid_tokens:\n            return Response(status=401, body="Unauthorized")'),)),
        BugSpec("hr_20_auth_bearer_slice", "off_by_one", "Auth middleware slices Bearer token wrong",
                "Valid Bearer token is rejected with 403 because prefix slicing is off by 1.", (("httprouter/middleware.py", 'token = auth[len("Bearer "):].strip()', 'token = auth[len("Bearer ") + 1:].strip()'),)),
        BugSpec("hr_21_params_not_attached", "cross_module", "Matched path params are not attached to Request and middleware skips router",
                "Route handlers receive empty req.params instead of extracted ':id' values.", (
                    ("httprouter/router.py", "req.params = params", "req.params = {}"),
                    ("httprouter/request.py", 'self.path = p if p.startswith("/") else "/" + p', 'self.path = p'),
                )),
    ),
)

# ===========================================================================
# REPO 5: ttl_cache (LRU + TTL + weighted size + namespaces + metrics)
# ===========================================================================
_REPO_TTL_CACHE = RepoBlueprint(
    repo_id="ttl_cache",
    split="train",
    summary="Weighted LRU + TTL cache with namespace invalidation, stampede loader, and metrics",
    files={
        "ttlcache/__init__.py": (
            "from .clock import ManualClock\n"
            "from .entry import CacheEntry\n"
            "from .metrics import CacheMetrics\n"
            "from .eviction import LRUEvictionPolicy\n"
            "from .cache import TTLCache\n\n"
            "__all__ = ['ManualClock', 'CacheEntry', 'CacheMetrics', 'LRUEvictionPolicy', 'TTLCache']\n"
        ),
        "ttlcache/clock.py": '''from __future__ import annotations


class ManualClock:
    def __init__(self, start: float = 0.0) -> None:
        self._now = float(start)

    def now(self) -> float:
        return self._now

    def advance(self, seconds: float) -> float:
        if seconds < 0:
            raise ValueError("Cannot advance clock by negative seconds")
        self._now += float(seconds)
        return self._now
''',
        "ttlcache/entry.py": '''from __future__ import annotations
from dataclasses import dataclass
from typing import Any


@dataclass
class CacheEntry:
    key: str
    value: Any
    weight: int
    expires_at: float | None
    namespace: str = "default"

    def is_expired(self, now: float) -> bool:
        return self.expires_at is not None and now >= self.expires_at
''',
        "ttlcache/metrics.py": '''from __future__ import annotations
from dataclasses import dataclass


@dataclass
class CacheMetrics:
    hits: int = 0
    misses: int = 0
    evictions: int = 0
    expirations: int = 0
    invalidations: int = 0

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return (self.hits / total) if total > 0 else 0.0
''',
        "ttlcache/eviction.py": '''from __future__ import annotations
from collections import OrderedDict
from .entry import CacheEntry


class LRUEvictionPolicy:
    def __init__(self) -> None:
        self._order: OrderedDict[str, CacheEntry] = OrderedDict()

    def touch(self, key: str) -> None:
        if key in self._order:
            self._order.move_to_end(key, last=True)

    def put(self, entry: CacheEntry) -> CacheEntry | None:
        prev = self._order.get(entry.key)
        self._order[entry.key] = entry
        self._order.move_to_end(entry.key, last=True)
        return prev

    def get(self, key: str) -> CacheEntry | None:
        return self._order.get(key)

    def pop(self, key: str) -> CacheEntry | None:
        return self._order.pop(key, None)

    def pop_lru(self) -> CacheEntry | None:
        if not self._order:
            return None
        _, entry = self._order.popitem(last=False)
        return entry

    def keys(self) -> list[str]:
        return list(self._order.keys())

    def values(self) -> list[CacheEntry]:
        return list(self._order.values())

    def __len__(self) -> int:
        return len(self._order)
''',
        "ttlcache/cache.py": '''from __future__ import annotations
from typing import Any, Callable
from .clock import ManualClock
from .entry import CacheEntry
from .eviction import LRUEvictionPolicy
from .metrics import CacheMetrics


class TTLCache:
    def __init__(
        self,
        max_weight: int = 100,
        *,
        default_ttl: float | None = None,
        clock: ManualClock | None = None,
    ) -> None:
        if max_weight <= 0:
            raise ValueError("max_weight must be positive")
        self.max_weight = max_weight
        self.default_ttl = default_ttl
        self.clock = clock or ManualClock()
        self.policy = LRUEvictionPolicy()
        self.metrics = CacheMetrics()
        self.current_weight: int = 0

    def purge_expired(self) -> int:
        now = self.clock.now()
        removed = 0
        for entry in list(self.policy.values()):
            if entry.is_expired(now):
                self.policy.pop(entry.key)
                self.current_weight -= entry.weight
                self.metrics.expirations += 1
                removed += 1
        return removed

    def set(
        self,
        key: str,
        value: Any,
        *,
        ttl: float | None = None,
        weight: int = 1,
        namespace: str = "default",
    ) -> bool:
        if weight <= 0:
            raise ValueError("weight must be positive")
        eff_ttl = self.default_ttl if ttl is None else ttl
        if eff_ttl is not None and eff_ttl <= 0:
            # Immediately expired: remove any existing key and do not insert
            self.delete(key)
            return False
        if weight > self.max_weight:
            return False

        self.purge_expired()
        now = self.clock.now()
        expires_at = (now + eff_ttl) if eff_ttl is not None else None

        existing = self.policy.get(key)
        if existing is not None:
            self.current_weight -= existing.weight
            self.policy.pop(key)

        while self.current_weight + weight > self.max_weight:
            evicted = self.policy.pop_lru()
            if evicted is None:
                break
            self.current_weight -= evicted.weight
            self.metrics.evictions += 1

        entry = CacheEntry(key=key, value=value, weight=weight, expires_at=expires_at, namespace=namespace)
        self.policy.put(entry)
        self.current_weight += weight
        return True

    def get(self, key: str, default: Any = None) -> Any:
        entry = self.policy.get(key)
        if entry is None:
            self.metrics.misses += 1
            return default
        if entry.is_expired(self.clock.now()):
            self.policy.pop(key)
            self.current_weight -= entry.weight
            self.metrics.expirations += 1
            self.metrics.misses += 1
            return default
        self.policy.touch(key)
        self.metrics.hits += 1
        return entry.value

    def get_or_load(
        self,
        key: str,
        loader: Callable[[], Any],
        *,
        ttl: float | None = None,
        weight: int = 1,
        namespace: str = "default",
    ) -> Any:
        sentinel = object()
        val = self.get(key, default=sentinel)
        if val is not sentinel:
            return val
        loaded = loader()
        self.set(key, loaded, ttl=ttl, weight=weight, namespace=namespace)
        return loaded

    def delete(self, key: str) -> bool:
        removed = self.policy.pop(key)
        if removed is None:
            return False
        self.current_weight -= removed.weight
        self.metrics.invalidations += 1
        return True

    def invalidate_namespace(self, namespace: str) -> int:
        removed = 0
        for entry in list(self.policy.values()):
            if entry.namespace == namespace:
                self.policy.pop(entry.key)
                self.current_weight -= entry.weight
                self.metrics.invalidations += 1
                removed += 1
        return removed
''',
        "tests/test_smoke.py": '''from ttlcache import TTLCache


def test_smoke():
    c = TTLCache(max_weight=10)
    c.set("k", 1)
    assert c.get("k") == 1
''',
    },
    hidden_tests={
        "tests/test_hidden.py": '''import pytest
from ttlcache import ManualClock, TTLCache


def test_lru_eviction_and_touch():
    c = TTLCache(max_weight=3)
    c.set("a", 1, weight=1)
    c.set("b", 2, weight=1)
    c.set("c", 3, weight=1)
    assert c.get("a") == 1  # touches 'a', making 'b' LRU
    c.set("d", 4, weight=1)
    assert c.get("b") is None
    assert c.get("a") == 1 and c.get("c") == 3 and c.get("d") == 4
    assert c.metrics.evictions == 1
    assert c.current_weight == 3


def test_weighted_overwrite_and_oversize():
    c = TTLCache(max_weight=10)
    assert c.set("huge", "x", weight=11) is False
    assert c.current_weight == 0
    c.set("k1", "v1", weight=6)
    c.set("k2", "v2", weight=4)
    # Overwriting k1 with smaller weight should NOT evict k2
    c.set("k1", "v1_new", weight=5)
    assert c.get("k2") == "v2"
    assert c.current_weight == 9
    with pytest.raises(ValueError):
        c.set("bad", 1, weight=0)


def test_ttl_expiration_and_purge_before_evict():
    clk = ManualClock(0.0)
    c = TTLCache(max_weight=2, default_ttl=5.0, clock=clk)
    c.set("a", 1)
    c.set("b", 2, ttl=20.0)
    clk.advance(5.0)
    # 'a' is expired at t=5.0, so adding 'c' must purge 'a' instead of evicting 'b'
    c.set("c", 3)
    assert c.get("b") == 2 and c.get("c") == 3
    assert c.metrics.evictions == 0 and c.metrics.expirations == 1
    assert c.set("z", 9, ttl=0.0) is False
    assert c.get("z") is None
    # Lazy expiration via get() must free weight and increment misses
    clk2 = ManualClock(0.0)
    with pytest.raises(ValueError):
        clk2.advance(-1.0)
    c2 = TTLCache(max_weight=10, clock=clk2)
    c2.set("tmp", "v", ttl=3.0, weight=4)
    clk2.advance(3.0)
    assert c2.get("tmp") is None
    assert c2.current_weight == 0
    assert c2.metrics.misses == 1 and c2.metrics.expirations == 1


def test_get_or_load_caches_none_and_metrics():
    c = TTLCache(max_weight=10)
    calls = {"n": 0}

    def load_none():
        calls["n"] += 1
        return None

    assert c.get_or_load("n", load_none) is None
    assert c.get_or_load("n", load_none) is None
    assert calls["n"] == 1
    assert c.metrics.hits == 1 and c.metrics.misses == 1
    assert c.metrics.hit_rate == pytest.approx(0.5)


def test_namespace_invalidation_and_delete():
    c = TTLCache(max_weight=20)
    c.set("u1", 1, weight=3, namespace="users")
    c.set("u2", 2, weight=4, namespace="users")
    c.set("p1", 3, weight=5, namespace="posts")
    n = c.invalidate_namespace("users")
    assert n == 2 and c.current_weight == 5 and c.get("p1") == 3
    assert c.delete("p1") is True and c.delete("p1") is False
    assert c.current_weight == 0
    assert c.metrics.invalidations == 3
'''
    },
    bugs=(
        BugSpec("tc_01_pop_mru", "eviction_bug", "LRU policy evicts most-recently-used item instead of LRU",
                "pop_lru removes the newest entry instead of the least recently used entry.", (("ttlcache/eviction.py", "_, entry = self._order.popitem(last=False)", "_, entry = self._order.popitem(last=True)"),)),
        BugSpec("tc_02_touch_no_move", "eviction_bug", "get() fails to refresh LRU recency",
                "Reading an entry does not move it to MRU position, so hot items get evicted.", (("ttlcache/eviction.py", "self._order.move_to_end(key, last=True)", "self._order.move_to_end(key, last=False)"),)),
        BugSpec("tc_03_expiry_boundary", "off_by_one", "Entry does not expire at exact expires_at timestamp",
                "An entry with ttl=5.0 is still returned at t=5.0.", (("ttlcache/entry.py", "return self.expires_at is not None and now >= self.expires_at", "return self.expires_at is not None and now > self.expires_at"),)),
        BugSpec("tc_04_weight_not_subtracted_overwrite", "state_mutation", "Overwriting existing key leaks current_weight",
                "Updating an existing key fails to subtract its old weight before checking capacity.", (("ttlcache/cache.py", "if existing is not None:\n            self.current_weight -= existing.weight\n            self.policy.pop(key)", "if existing is not None:\n            self.policy.pop(key)"),)),
        BugSpec("tc_05_no_purge_before_evict", "eviction_bug", "set() evicts live entries instead of purging expired ones first",
                "Expired entries occupy capacity and trigger unnecessary evictions of valid entries.", (("ttlcache/cache.py", "self.purge_expired()", "pass"),)),
        BugSpec("tc_06_oversize_allowed", "validation_bug", "Oversized entry exceeding max_weight is inserted anyway",
                "set() with weight > max_weight should return False without modifying cache.", (("ttlcache/cache.py", "if weight > self.max_weight:\n            return False", "if weight > self.max_weight * 10:\n            return False"),)),
        BugSpec("tc_07_nonpos_weight", "validation_bug", "weight <= 0 accepted instead of raising ValueError",
                "Calling set() with weight=0 should raise ValueError.", (("ttlcache/cache.py", 'if weight <= 0:\n            raise ValueError("weight must be positive")', 'if weight < 0:\n            raise ValueError("weight must be positive")'),)),
        BugSpec("tc_08_zero_ttl_inserted", "edge_case", "ttl=0 inserts entry instead of treating as immediately expired",
                "set(k, v, ttl=0.0) should return False and not store the key.", (("ttlcache/cache.py", "if eff_ttl is not None and eff_ttl <= 0:", "if eff_ttl is not None and eff_ttl < 0:"),)),
        BugSpec("tc_09_expired_get_weight_leak", "state_mutation", "Reading an expired key does not decrement current_weight",
                "Lazy expiration on get() forgets to subtract entry.weight.", (("ttlcache/cache.py", "self.policy.pop(key)\n            self.current_weight -= entry.weight\n            self.metrics.expirations += 1", "self.policy.pop(key)\n            self.metrics.expirations += 1"),)),
        BugSpec("tc_10_expired_get_miss_metric", "metrics_bug", "Expired key lookup does not increment misses counter",
                "get() on an expired key increments expirations but forgets to increment misses.", (("ttlcache/cache.py", "self.metrics.expirations += 1\n            self.metrics.misses += 1", "self.metrics.expirations += 1"),)),
        BugSpec("tc_11_get_or_load_none", "edge_case", "get_or_load re-invokes loader when cached value is None",
                "Using None instead of a unique sentinel causes cache misses for cached None values.", (("ttlcache/cache.py", "sentinel = object()\n        val = self.get(key, default=sentinel)\n        if val is not sentinel:", "val = self.get(key, default=None)\n        if val is not None:"),)),
        BugSpec("tc_12_hit_rate_formula", "logic_bug", "CacheMetrics.hit_rate divides hits by misses instead of total",
                "hit_rate returns hits / misses rather than hits / (hits + misses).", (("ttlcache/metrics.py", "return (self.hits / total) if total > 0 else 0.0", "return (self.hits / self.misses) if self.misses > 0 else 0.0"),)),
        BugSpec("tc_13_delete_weight_leak", "state_mutation", "delete() fails to update current_weight",
                "Deleting keys leaves stale weight accounted in current_weight.", (("ttlcache/cache.py", "self.current_weight -= removed.weight\n        self.metrics.invalidations += 1", "self.metrics.invalidations += 1"),)),
        BugSpec("tc_14_ns_invalidation_weight", "state_mutation", "invalidate_namespace forgets to decrement current_weight",
                "Clearing a namespace removes entries but leaves current_weight unchanged.", (("ttlcache/cache.py", "if entry.namespace == namespace:\n                self.policy.pop(entry.key)\n                self.current_weight -= entry.weight", "if entry.namespace == namespace:\n                self.policy.pop(entry.key)"),)),
        BugSpec("tc_15_ns_invalidation_metric", "metrics_bug", "invalidate_namespace fails to count invalidations",
                "metrics.invalidations is not incremented when invalidating by namespace.", (("ttlcache/cache.py", "self.current_weight -= entry.weight\n                self.metrics.invalidations += 1\n                removed += 1", "self.current_weight -= entry.weight\n                removed += 1"),)),
        BugSpec("tc_16_default_ttl_ignored", "logic_bug", "Cache default_ttl is ignored when set() omits ttl",
                "Entries inserted without explicit ttl never expire even when default_ttl is set.", (("ttlcache/cache.py", "eff_ttl = self.default_ttl if ttl is None else ttl", "eff_ttl = ttl"),)),
        BugSpec("tc_17_evict_loop_if", "logic_bug", "Capacity enforcement evicts at most one entry instead of looping",
                "Inserting a heavy entry only evicts a single lightweight entry, exceeding max_weight.", (("ttlcache/cache.py", "while self.current_weight + weight > self.max_weight:", "if self.current_weight + weight > self.max_weight:"),)),
        BugSpec("tc_18_evict_metric_missing", "metrics_bug", "Evictions are not counted in metrics.evictions",
                "metrics.evictions stays 0 even after LRU eviction.", (("ttlcache/cache.py", "self.current_weight -= evicted.weight\n            self.metrics.evictions += 1", "self.current_weight -= evicted.weight"),)),
        BugSpec("tc_19_purge_weight_leak", "state_mutation", "purge_expired does not subtract weight of purged items",
                "After purge_expired removes old items, current_weight remains inflated.", (("ttlcache/cache.py", "self.policy.pop(entry.key)\n                self.current_weight -= entry.weight\n                self.metrics.expirations += 1\n                removed += 1", "self.policy.pop(entry.key)\n                self.metrics.expirations += 1\n                removed += 1"),)),
        BugSpec("tc_20_clock_negative", "validation_bug", "ManualClock allows negative advance",
                "Advancing clock backwards should raise ValueError.", (("ttlcache/clock.py", 'if seconds < 0:\n            raise ValueError("Cannot advance clock by negative seconds")', 'if False:\n            raise ValueError("Cannot advance clock by negative seconds")'),)),
        BugSpec("tc_21_cross_touch_and_ns", "cross_module", "get() skips policy.touch() and set() drops namespace field",
                "Hot keys are still evicted on LRU and entries lose their assigned namespace.", (
                    ("ttlcache/cache.py", "self.policy.touch(key)\n        self.metrics.hits += 1", "self.metrics.hits += 1"),
                    ("ttlcache/cache.py", "entry = CacheEntry(key=key, value=value, weight=weight, expires_at=expires_at, namespace=namespace)", "entry = CacheEntry(key=key, value=value, weight=weight, expires_at=expires_at)"),
                )),
    ),
)

# ===========================================================================
# REPO 6: dag_resolver (DAG dependency resolver: topo sort, cycles, levels, impact)
# ===========================================================================
_REPO_DAG_RESOLVER = RepoBlueprint(
    repo_id="dag_resolver",
    split="train",
    summary="DAG dependency resolver with topological sort, cycle detection, parallel stages, and impact analysis",
    files={
        "dagres/__init__.py": (
            "from .graph import DependencyGraph\n"
            "from .validator import find_cycle, validate_dag\n"
            "from .planner import topological_order, parallel_levels, critical_path\n"
            "from .impact import transitive_deps, impacted_nodes\n"
            "from .runner import execute_dag\n\n"
            "__all__ = ['DependencyGraph', 'find_cycle', 'validate_dag', 'topological_order', "
            "'parallel_levels', 'critical_path', 'transitive_deps', 'impacted_nodes', 'execute_dag']\n"
        ),
        "dagres/graph.py": '''from __future__ import annotations


class DependencyGraph:
    """Directed graph where add_dependency(node, dep) means `node` depends on `dep`."""

    def __init__(self) -> None:
        self.nodes: dict[str, float] = {}  # node -> duration weight
        self.deps: dict[str, set[str]] = {}  # node -> prerequisites
        self.dependents: dict[str, set[str]] = {}  # dep -> nodes requiring dep

    def add_node(self, node: str, duration: float = 1.0) -> None:
        if duration < 0:
            raise ValueError("duration must be non-negative")
        self.nodes[node] = float(duration)
        self.deps.setdefault(node, set())
        self.dependents.setdefault(node, set())

    def add_dependency(self, node: str, depends_on: str) -> None:
        if node not in self.nodes:
            self.add_node(node)
        if depends_on not in self.nodes:
            self.add_node(depends_on)
        self.deps[node].add(depends_on)
        self.dependents[depends_on].add(node)

    def remove_node(self, node: str) -> None:
        if node not in self.nodes:
            return
        for d in list(self.deps[node]):
            self.dependents[d].discard(node)
        for dep_of in list(self.dependents[node]):
            self.deps[dep_of].discard(node)
        del self.nodes[node]
        del self.deps[node]
        del self.dependents[node]
''',
        "dagres/validator.py": '''from __future__ import annotations
from .graph import DependencyGraph


def find_cycle(graph: DependencyGraph) -> list[str] | None:
    """Return a cycle path [a, ..., a] if one exists, else None."""
    state: dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=done
    stack: list[str] = []

    def dfs(u: str) -> list[str] | None:
        state[u] = 1
        stack.append(u)
        for v in sorted(graph.deps[u]):
            st = state.get(v, 0)
            if st == 1:
                idx = stack.index(v)
                return stack[idx:] + [v]
            if st == 0:
                cyc = dfs(v)
                if cyc is not None:
                    return cyc
        stack.pop()
        state[u] = 2
        return None

    for n in sorted(graph.nodes):
        if state.get(n, 0) == 0:
            cyc = dfs(n)
            if cyc is not None:
                return cyc
    return None


def validate_dag(graph: DependencyGraph) -> None:
    cyc = find_cycle(graph)
    if cyc is not None:
        raise ValueError(f"Cycle detected: {' -> '.join(cyc)}")
''',
        "dagres/planner.py": '''from __future__ import annotations
import heapq
from .graph import DependencyGraph
from .validator import validate_dag


def topological_order(graph: DependencyGraph) -> list[str]:
    """Deterministic lexicographical Kahn topological sort (prerequisites first)."""
    validate_dag(graph)
    indeg = {n: len(graph.deps[n]) for n in graph.nodes}
    heap = [n for n, d in indeg.items() if d == 0]
    heapq.heapify(heap)
    order: list[str] = []
    while heap:
        u = heapq.heappop(heap)
        order.append(u)
        for v in graph.dependents[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                heapq.heappush(heap, v)
    return order


def parallel_levels(graph: DependencyGraph) -> list[list[str]]:
    """Group nodes into earliest parallel execution levels (sorted within each level)."""
    validate_dag(graph)
    indeg = {n: len(graph.deps[n]) for n in graph.nodes}
    frontier = sorted(n for n, d in indeg.items() if d == 0)
    levels: list[list[str]] = []
    while frontier:
        levels.append(frontier)
        nxt: list[str] = []
        for u in frontier:
            for v in graph.dependents[u]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    nxt.append(v)
        frontier = sorted(nxt)
    return levels


def critical_path(graph: DependencyGraph) -> tuple[float, list[str]]:
    """Return (total_duration, node_path) of the longest weighted path in the DAG."""
    order = topological_order(graph)
    if not order:
        return 0.0, []
    best_dist: dict[str, float] = {}
    prev_node: dict[str, str | None] = {}
    for u in order:
        if not graph.deps[u]:
            best_dist[u] = graph.nodes[u]
            prev_node[u] = None
        else:
            best_dep = max(graph.deps[u], key=lambda d: (best_dist[d], d))
            best_dist[u] = best_dist[best_dep] + graph.nodes[u]
            prev_node[u] = best_dep
    end = max(order, key=lambda n: best_dist[n])
    path: list[str] = []
    cur: str | None = end
    while cur is not None:
        path.append(cur)
        cur = prev_node[cur]
    path.reverse()
    return best_dist[end], path
''',
        "dagres/impact.py": '''from __future__ import annotations
from .graph import DependencyGraph


def transitive_deps(graph: DependencyGraph, node: str) -> set[str]:
    """Return all direct and transitive prerequisites of `node` (excluding `node` itself)."""
    if node not in graph.nodes:
        raise KeyError(f"Unknown node: {node}")
    visited: set[str] = set()
    stack = list(graph.deps[node])
    while stack:
        cur = stack.pop()
        if cur in visited or cur == node:
            continue
        visited.add(cur)
        stack.extend(graph.deps[cur])
    return visited


def impacted_nodes(graph: DependencyGraph, changed: list[str] | set[str]) -> set[str]:
    """Return all nodes (including changed) affected when `changed` nodes are modified."""
    impacted: set[str] = set()
    stack: list[str] = []
    for c in changed:
        if c not in graph.nodes:
            raise KeyError(f"Unknown node: {c}")
        stack.append(c)
    while stack:
        cur = stack.pop()
        if cur in impacted:
            continue
        impacted.add(cur)
        stack.extend(graph.dependents[cur])
    return impacted
''',
        "dagres/runner.py": '''from __future__ import annotations
from typing import Any, Callable
from .graph import DependencyGraph
from .planner import topological_order


def execute_dag(
    graph: DependencyGraph,
    handlers: dict[str, Callable[[dict[str, Any]], Any]],
    *,
    fail_fast: bool = False,
) -> tuple[dict[str, Any], dict[str, str]]:
    """Execute DAG in topological order; skip dependents of failed nodes."""
    order = topological_order(graph)
    results: dict[str, Any] = {}
    errors: dict[str, str] = {}
    for node in order:
        failed_deps = [d for d in graph.deps[node] if d in errors]
        if failed_deps:
            errors[node] = f"skipped due to failed dependency: {failed_deps[0]}"
            continue
        fn = handlers.get(node)
        if fn is None:
            results[node] = None
            continue
        dep_results = {d: results[d] for d in graph.deps[node]}
        try:
            results[node] = fn(dep_results)
        except Exception as exc:
            errors[node] = str(exc)
            if fail_fast:
                break
    return results, errors
''',
        "tests/test_smoke.py": '''from dagres import DependencyGraph, topological_order


def test_smoke():
    g = DependencyGraph()
    g.add_dependency("b", "a")
    assert topological_order(g) == ["a", "b"]
''',
    },
    hidden_tests={
        "tests/test_hidden.py": '''import pytest
from dagres import (
    DependencyGraph, find_cycle, validate_dag, topological_order,
    parallel_levels, critical_path, transitive_deps, impacted_nodes, execute_dag
)


def _sample_dag():
    g = DependencyGraph()
    g.add_node("a", 2.0)
    g.add_node("b", 5.0)
    g.add_node("c", 1.0)
    g.add_node("d", 3.0)
    g.add_node("e", 4.0)
    g.add_dependency("b", "a")
    g.add_dependency("c", "a")
    g.add_dependency("d", "b")
    g.add_dependency("d", "c")
    g.add_dependency("e", "d")
    return g


def test_topo_levels_and_critical_path():
    g = _sample_dag()
    assert topological_order(g) == ["a", "b", "c", "d", "e"]
    assert parallel_levels(g) == [["a"], ["b", "c"], ["d"], ["e"]]
    dur, path = critical_path(g)
    assert dur == 14.0
    assert path == ["a", "b", "d", "e"]
    assert critical_path(DependencyGraph()) == (0.0, [])
    with pytest.raises(ValueError):
        g.add_node("bad", -1.0)


def test_cycle_detection_and_self_loop():
    g = DependencyGraph()
    g.add_dependency("a", "b")
    g.add_dependency("b", "c")
    g.add_dependency("c", "a")
    cyc = find_cycle(g)
    assert cyc is not None and cyc[0] == cyc[-1] and len(cyc) == 4
    with pytest.raises(ValueError):
        topological_order(g)
    g2 = DependencyGraph()
    g2.add_dependency("x", "x")
    assert find_cycle(g2) == ["x", "x"]


def test_remove_node_and_impact():
    g = _sample_dag()
    assert transitive_deps(g, "e") == {"a", "b", "c", "d"}
    assert transitive_deps(g, "a") == set()
    assert impacted_nodes(g, ["b"]) == {"b", "d", "e"}
    g.remove_node("b")
    assert "b" not in g.deps["d"]
    assert "b" not in g.dependents["a"]
    assert topological_order(g) == ["a", "c", "d", "e"]
    with pytest.raises(KeyError):
        transitive_deps(g, "missing")
    with pytest.raises(KeyError):
        impacted_nodes(g, ["missing"])


def test_execute_dag_and_failure_propagation():
    g = _sample_dag()
    handlers = {
        "a": lambda d: 10,
        "b": lambda d: d["a"] + 5,
        "c": lambda d: (_ for _ in ()).throw(RuntimeError("c broke")),
        "d": lambda d: d["b"] + d["c"],
        "e": lambda d: d["d"] * 2,
    }
    res, errs = execute_dag(g, handlers)
    assert res == {"a": 10, "b": 15}
    assert "c" in errs and "d" in errs and "e" in errs
    res_ff, errs_ff = execute_dag(g, handlers, fail_fast=True)
    assert "d" not in errs_ff and "e" not in errs_ff
'''
    },
    bugs=(
        BugSpec("dg_01_edge_direction", "logic_bug", "add_dependency reverses deps/dependents direction",
                "topological_order emits dependents before prerequisites.", (("dagres/graph.py", "self.deps[node].add(depends_on)\n        self.dependents[depends_on].add(node)", "self.deps[depends_on].add(node)\n        self.dependents[node].add(depends_on)"),)),
        BugSpec("dg_02_remove_node_dangling", "state_mutation", "remove_node leaves dangling references in dependents/deps",
                "After removing node 'b', 'd' still lists 'b' as a dependency.", (("dagres/graph.py", "for dep_of in list(self.dependents[node]):\n            self.deps[dep_of].discard(node)", "pass"),)),
        BugSpec("dg_03_remove_node_rev_dangling", "state_mutation", "remove_node leaves dangling edges in prerequisites' dependents set",
                "After removing 'b', 'a' still lists 'b' in dependents.", (("dagres/graph.py", "for d in list(self.deps[node]):\n            self.dependents[d].discard(node)", "pass"),)),
        BugSpec("dg_04_neg_duration", "validation_bug", "add_node allows negative duration",
                "Adding a node with negative duration should raise ValueError.", (("dagres/graph.py", 'if duration < 0:\n            raise ValueError("duration must be non-negative")', 'if False:\n            raise ValueError("duration must be non-negative")'),)),
        BugSpec("dg_05_cycle_not_closed", "off_by_one", "find_cycle omits closing node at end of cycle list",
                "find_cycle returns ['a','b','c'] instead of ['a','b','c','a'].", (("dagres/validator.py", "return stack[idx:] + [v]", "return stack[idx:]"),)),
        BugSpec("dg_06_cycle_state_done", "logic_bug", "find_cycle triggers false cycles on shared DAG diamonds",
                "In a diamond DAG a -> {b, c} -> d, revisiting a completed node reports a false cycle.", (("dagres/validator.py", "if st == 1:", "if st in (1, 2):"),)),
        BugSpec("dg_07_cycle_ignores_self", "edge_case", "find_cycle misses self-loops",
                "A node depending on itself is not reported as a cycle.", (("dagres/validator.py", "state[u] = 1\n        stack.append(u)", "stack.append(u)\n        state[u] = 0"),)),
        BugSpec("dg_08_topo_skips_validate", "validation_bug", "topological_order returns partial list instead of raising on cycle",
                "topological_order must raise ValueError when the graph contains a cycle.", (("dagres/planner.py", '"""Deterministic lexicographical Kahn topological sort (prerequisites first)."""\n    validate_dag(graph)', '"""Deterministic lexicographical Kahn topological sort (prerequisites first)."""\n    pass'),)),
        BugSpec("dg_09_topo_not_lex", "logic_bug", "topological_order uses LIFO stack instead of min-heap",
                "Available zero-indegree nodes are not emitted in deterministic lexicographical order.", (("dagres/planner.py", "u = heapq.heappop(heap)", "u = heap.pop()"),)),
        BugSpec("dg_10_levels_mix", "logic_bug", "parallel_levels pushes newly ready nodes into current level",
                "Sequential dependencies end up in the same execution wave.", (("dagres/planner.py", "nxt.append(v)", "frontier.append(v)"),)),
        BugSpec("dg_11_levels_unsorted", "edge_case", "parallel_levels does not sort nodes within each level",
                "Nodes within each level must be deterministically sorted.", (("dagres/planner.py", "frontier = sorted(nxt)", "frontier = list(reversed(sorted(nxt)))"),)),
        BugSpec("dg_12_crit_path_min", "logic_bug", "critical_path picks shortest path instead of longest",
                "critical_path uses min() instead of max() when selecting predecessor.", (("dagres/planner.py", "best_dep = max(graph.deps[u], key=lambda d: (best_dist[d], d))", "best_dep = min(graph.deps[u], key=lambda d: (best_dist[d], d))"),)),
        BugSpec("dg_13_crit_path_unreversed", "logic_bug", "critical_path returns path backwards (sink to source)",
                "Path starts from the end node instead of the root prerequisite.", (("dagres/planner.py", "path.reverse()\n    return best_dist[end], path", "return best_dist[end], path"),)),
        BugSpec("dg_14_crit_path_missing_self_weight", "logic_bug", "critical_path omits duration of the node itself on non-root nodes",
                "Critical path duration only counts root duration.", (("dagres/planner.py", "best_dist[u] = best_dist[best_dep] + graph.nodes[u]", "best_dist[u] = best_dist[best_dep]"),)),
        BugSpec("dg_15_trans_deps_direct_only", "logic_bug", "transitive_deps only returns direct dependencies",
                "Grandparent dependencies are missing from transitive_deps.", (("dagres/impact.py", "stack.extend(graph.deps[cur])", "pass"),)),
        BugSpec("dg_16_impact_excludes_changed", "edge_case", "impacted_nodes omits the changed root nodes themselves",
                "impacted_nodes(g, ['b']) returns {'d', 'e'} instead of {'b', 'd', 'e'}.", (("dagres/impact.py", "stack.append(c)", "stack.extend(graph.dependents[c])"),)),
        BugSpec("dg_17_impact_wrong_dir", "logic_bug", "impacted_nodes walks prerequisites instead of dependents",
                "Changing 'b' marks 'a' as impacted instead of downstream nodes 'd' and 'e'.", (("dagres/impact.py", "stack.extend(graph.dependents[cur])", "stack.extend(graph.deps[cur])"),)),
        BugSpec("dg_18_exec_no_skip_failed", "state_mutation", "execute_dag runs downstream nodes even when dependency failed",
                "Dependents of a failed node crash with KeyError instead of being skipped cleanly.", (("dagres/runner.py", "if failed_deps:\n            errors[node] = f\"skipped due to failed dependency: {failed_deps[0]}\"\n            continue", "if False:\n            continue"),)),
        BugSpec("dg_19_exec_fail_fast_ignored", "logic_bug", "execute_dag ignores fail_fast=True",
                "With fail_fast=True, execution continues processing remaining nodes after an error.", (("dagres/runner.py", "if fail_fast:\n                break", "if False:\n                break"),)),
        BugSpec("dg_20_exec_wrong_dep_dict", "cross_module", "execute_dag passes all results instead of only direct dependency results",
                "Handlers receive wrong dependency map or fail when deps are filtered.", (("dagres/runner.py", "dep_results = {d: results[d] for d in graph.deps[node]}", "dep_results = {}"),)),
        BugSpec("dg_21_cross_cycle_and_impact", "cross_module", "validate_dag swallows cycle error and transitive_deps misses unknown-node KeyError",
                "Invalid cyclic graphs pass validation and unknown nodes silently return empty set.", (
                    ("dagres/validator.py", 'if cyc is not None:\n        raise ValueError(f"Cycle detected: {\' -> \'.join(cyc)}")', "if cyc is not None:\n        return"),
                    ("dagres/impact.py", 'if node not in graph.nodes:\n        raise KeyError(f"Unknown node: {node}")', 'if node not in graph.nodes:\n        return set()'),
                )),
    ),
)

# ===========================================================================
# REPO 7: template_engine (Jinja-like template engine with filters, if/for, includes, escaping)
# ===========================================================================
_REPO_TEMPLATE_ENGINE = RepoBlueprint(
    repo_id="template_engine",
    split="train",
    summary="Template renderer with variables, dotted lookup, filters, if/else/for blocks, HTML escaping, and partials",
    files={
        "tmpl/__init__.py": (
            "from .filters import DEFAULT_FILTERS, escape_html\n"
            "from .lexer import tokenize_template\n"
            "from .parser import parse_template\n"
            "from .renderer import TemplateEngine\n\n"
            "__all__ = ['DEFAULT_FILTERS', 'escape_html', 'tokenize_template', 'parse_template', 'TemplateEngine']\n"
        ),
        "tmpl/filters.py": '''from __future__ import annotations
from typing import Any, Callable


def escape_html(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&#x27;")
    )


DEFAULT_FILTERS: dict[str, Callable[..., Any]] = {
    "upper": lambda v: str(v).upper(),
    "lower": lambda v: str(v).lower(),
    "strip": lambda v: str(v).strip(),
    "length": lambda v: len(v),
    "join": lambda v, sep=", ": sep.join(str(x) for x in v),
    "default": lambda v, fallback="": fallback if (v is None or v == "") else v,
    "safe": lambda v: _SafeStr(str(v)),
}


class _SafeStr(str):
    pass
''',
        "tmpl/lexer.py": r'''from __future__ import annotations
import re

_TAG_RE = re.compile(r"(\{\{.*?\}\}|\{%.*?%\}|\{#.*?#\})", re.DOTALL)


def tokenize_template(source: str) -> list[tuple[str, str]]:
    """Split template into ('TEXT'|'VAR'|'BLOCK', content) tokens; strips {# comments #}."""
    tokens: list[tuple[str, str]] = []
    pos = 0
    for m in _TAG_RE.finditer(source):
        if m.start() > pos:
            tokens.append(("TEXT", source[pos : m.start()]))
        raw = m.group(1)
        if raw.startswith("{#"):
            pass  # comment stripped
        elif raw.startswith("{{"):
            tokens.append(("VAR", raw[2:-2].strip()))
        elif raw.startswith("{%"):
            tokens.append(("BLOCK", raw[2:-2].strip()))
        pos = m.end()
    if pos < len(source):
        tokens.append(("TEXT", source[pos:]))
    return tokens
''',
        "tmpl/nodes.py": '''from __future__ import annotations
from dataclasses import dataclass, field


@dataclass
class TextNode:
    text: str


@dataclass
class VarNode:
    expr: str


@dataclass
class IfNode:
    condition: str
    true_branch: list[object] = field(default_factory=list)
    false_branch: list[object] = field(default_factory=list)


@dataclass
class ForNode:
    var_name: str
    iterable_expr: str
    body: list[object] = field(default_factory=list)


@dataclass
class IncludeNode:
    partial_name: str
''',
        "tmpl/parser.py": '''from __future__ import annotations
from .lexer import tokenize_template
from .nodes import ForNode, IfNode, IncludeNode, TextNode, VarNode


def _parse_block(tokens: list[tuple[str, str]], pos: int, stop_tags: set[str]) -> tuple[list[object], int, str | None]:
    nodes: list[object] = []
    while pos < len(tokens):
        kind, content = tokens[pos]
        pos += 1
        if kind == "TEXT":
            nodes.append(TextNode(content))
        elif kind == "VAR":
            nodes.append(VarNode(content))
        elif kind == "BLOCK":
            parts = content.split()
            if not parts:
                raise ValueError("Empty template block tag")
            tag = parts[0]
            if tag in stop_tags:
                return nodes, pos, tag
            if tag == "if":
                cond = content[2:].strip()
                true_b, pos, end_tag = _parse_block(tokens, pos, {"else", "endif"})
                false_b: list[object] = []
                if end_tag == "else":
                    false_b, pos, end_tag = _parse_block(tokens, pos, {"endif"})
                if end_tag != "endif":
                    raise ValueError("Unclosed {% if %} block")
                nodes.append(IfNode(condition=cond, true_branch=true_b, false_branch=false_b))
            elif tag == "for":
                if len(parts) < 4 or parts[2] != "in":
                    raise ValueError(f"Invalid for tag: {content!r}")
                var_name = parts[1]
                iterable_expr = " ".join(parts[3:])
                body, pos, end_tag = _parse_block(tokens, pos, {"endfor"})
                if end_tag != "endfor":
                    raise ValueError("Unclosed {% for %} block")
                nodes.append(ForNode(var_name=var_name, iterable_expr=iterable_expr, body=body))
            elif tag == "include":
                if len(parts) != 2:
                    raise ValueError(f"Invalid include tag: {content!r}")
                name = parts[1].strip("'").strip('"')
                nodes.append(IncludeNode(partial_name=name))
            else:
                raise ValueError(f"Unknown template tag: {tag!r}")
    if stop_tags:
        raise ValueError(f"Unclosed template block, expected one of {sorted(stop_tags)}")
    return nodes, pos, None


def parse_template(source: str) -> list[object]:
    tokens = tokenize_template(source)
    nodes, _, _ = _parse_block(tokens, 0, set())
    return nodes
''',
        "tmpl/renderer.py": '''from __future__ import annotations
from typing import Any, Callable
from .filters import DEFAULT_FILTERS, _SafeStr, escape_html
from .nodes import ForNode, IfNode, IncludeNode, TextNode, VarNode
from .parser import parse_template


class TemplateEngine:
    def __init__(
        self,
        *,
        autoescape: bool = True,
        partials: dict[str, str] | None = None,
        filters: dict[str, Callable[..., Any]] | None = None,
    ) -> None:
        self.autoescape = autoescape
        self.partials: dict[str, str] = dict(partials or {})
        self.filters: dict[str, Callable[..., Any]] = dict(DEFAULT_FILTERS)
        if filters:
            self.filters.update(filters)

    def _resolve_var(self, expr: str, ctx: dict[str, Any]) -> Any:
        parts = expr.strip().split(".")
        cur: Any = ctx
        for p in parts:
            if isinstance(cur, dict) and p in cur:
                cur = cur[p]
            elif hasattr(cur, p):
                cur = getattr(cur, p)
            else:
                return None
        return cur

    def _apply_filter(self, value: Any, fexpr: str) -> Any:
        fexpr = fexpr.strip()
        if "(" in fexpr and fexpr.endswith(")"):
            fname, arg_raw = fexpr[:-1].split("(", 1)
            fname = fname.strip()
            arg = arg_raw.strip()
            if (arg.startswith('"') and arg.endswith('"')) or (arg.startswith("'") and arg.endswith("'")):
                arg = arg[1:-1]
            if fname not in self.filters:
                raise KeyError(f"Unknown filter: {fname}")
            return self.filters[fname](value, arg)
        if fexpr not in self.filters:
            raise KeyError(f"Unknown filter: {fexpr}")
        return self.filters[fexpr](value)

    def _eval_expr(self, expr: str, ctx: dict[str, Any]) -> Any:
        segments = [s.strip() for s in expr.split("|")]
        val = self._resolve_var(segments[0], ctx)
        for fexpr in segments[1:]:
            val = self._apply_filter(val, fexpr)
        return val

    def _eval_cond(self, cond: str, ctx: dict[str, Any]) -> bool:
        c = cond.strip()
        if c.startswith("not "):
            return not self._eval_cond(c[4:], ctx)
        if "==" in c:
            l, r = [x.strip() for x in c.split("==", 1)]
            lv = self._resolve_var(l, ctx)
            if (r.startswith('"') and r.endswith('"')) or (r.startswith("'") and r.endswith("'")):
                rv: Any = r[1:-1]
            elif r.isdigit():
                rv = int(r)
            else:
                rv = self._resolve_var(r, ctx)
            return lv == rv
        return bool(self._resolve_var(c, ctx))

    def _render_nodes(self, nodes: list[object], ctx: dict[str, Any], include_stack: set[str]) -> str:
        out: list[str] = []
        for node in nodes:
            if isinstance(node, TextNode):
                out.append(node.text)
            elif isinstance(node, VarNode):
                val = self._eval_expr(node.expr, ctx)
                if val is None:
                    continue
                if isinstance(val, _SafeStr) or not self.autoescape:
                    out.append(str(val))
                else:
                    out.append(escape_html(str(val)))
            elif isinstance(node, IfNode):
                branch = node.true_branch if self._eval_cond(node.condition, ctx) else node.false_branch
                out.append(self._render_nodes(branch, ctx, include_stack))
            elif isinstance(node, ForNode):
                items = self._resolve_var(node.iterable_expr, ctx) or []
                for idx, item in enumerate(items):
                    loop_ctx = dict(ctx)
                    loop_ctx[node.var_name] = item
                    loop_ctx["loop"] = {"index": idx + 1, "index0": idx, "first": idx == 0, "last": idx == len(items) - 1}
                    out.append(self._render_nodes(node.body, loop_ctx, include_stack))
            elif isinstance(node, IncludeNode):
                if node.partial_name in include_stack:
                    raise ValueError(f"Recursive include detected: {node.partial_name}")
                if node.partial_name not in self.partials:
                    raise KeyError(f"Unknown partial: {node.partial_name}")
                sub_nodes = parse_template(self.partials[node.partial_name])
                out.append(self._render_nodes(sub_nodes, ctx, include_stack | {node.partial_name}))
        return "".join(out)

    def render(self, source: str, context: dict[str, Any] | None = None) -> str:
        nodes = parse_template(source)
        return self._render_nodes(nodes, dict(context or {}), set())
''',
        "tests/test_smoke.py": '''from tmpl import TemplateEngine


def test_smoke():
    eng = TemplateEngine()
    assert eng.render("Hello {{ name }}!", {"name": "World"}) == "Hello World!"
''',
    },
    hidden_tests={
        "tests/test_hidden.py": '''import pytest
from tmpl import TemplateEngine


def test_variables_escaping_and_filters():
    eng = TemplateEngine(autoescape=True)
    assert eng.render("{{ user.name | strip | upper }}", {"user": {"name": " alice "}}) == "ALICE"
    assert eng.render("{{ raw }}", {"raw": "<b>&'\\"</b>"}) == "&lt;b&gt;&amp;&#x27;&quot;&lt;/b&gt;"
    assert eng.render("{{ raw | safe }}", {"raw": "<b>ok</b>"}) == "<b>ok</b>"
    assert eng.render("{{ tags | join('-') }}", {"tags": ["a", "b", "c"]}) == "a-b-c"
    assert eng.render("{{ missing | default('N/A') }}", {}) == "N/A"
    assert eng.render("{{ empty | default('N/A') }}", {"empty": ""}) == "N/A"
    assert eng.render("Hello {{ nope }}!", {}) == "Hello !"
    assert eng.render("{{ items | length }}", {"items": [1, 2, 3]}) == "3"
    assert eng.render("A{# secret #}B", {}) == "AB"


def test_if_else_and_conditions():
    eng = TemplateEngine()
    src = "{% if not disabled %}{% if role == 'admin' %}ADM{% else %}USR{% endif %}{% else %}OFF{% endif %}"
    assert eng.render(src, {"disabled": False, "role": "admin"}) == "ADM"
    assert eng.render(src, {"disabled": False, "role": "guest"}) == "USR"
    assert eng.render(src, {"disabled": True, "role": "admin"}) == "OFF"


def test_for_loop_and_scope_isolation():
    eng = TemplateEngine()
    ctx = {"x": "outer", "nums": [10, 20]}
    out = eng.render("{% for x in nums %}{{ loop.index }}:{{ x }}{% if not loop.last %},{% endif %}{% endfor %}|{{ x }}", ctx)
    assert out == "1:10,2:20|outer"


def test_partials_and_error_handling():
    eng = TemplateEngine(partials={
        "badge": "[{{ label | upper }}]",
        "a": "{% include 'b' %}",
        "b": "{% include 'a' %}",
    })
    assert eng.render("Hi {% include 'badge' %}", {"label": "pro"}) == "Hi [PRO]"
    with pytest.raises(ValueError):
        eng.render("{% include 'a' %}", {})
    with pytest.raises(KeyError):
        eng.render("{% include 'missing' %}", {})
    with pytest.raises(ValueError):
        eng.render("{% if ok %}unclosed", {"ok": True})
    with pytest.raises(KeyError):
        eng.render("{{ x | bogus }}", {"x": 1})
'''
    },
    bugs=(
        BugSpec("tm_01_escape_order", "logic_bug", "escape_html escapes '&' last, double-escaping entities",
                "HTML escaping turns '<' into '&amp;lt;' instead of '&lt;'.", (("tmpl/filters.py", 'text.replace("&", "&amp;")\n        .replace("<", "&lt;")', 'text.replace("<", "&lt;")\n        .replace("&", "&amp;")'),)),
        BugSpec("tm_02_escape_single_quote", "edge_case", "escape_html fails to escape single quotes",
                "Single quotes remain unescaped in HTML output.", (("tmpl/filters.py", '.replace("\'", "&#x27;")', '.replace("\'", "\'")'),)),
        BugSpec("tm_03_default_empty_str", "edge_case", "default filter does not apply fallback for empty string",
                "`'' | default('N/A')` returns empty string instead of 'N/A'.", (("tmpl/filters.py", 'fallback if (v is None or v == "") else v', 'fallback if v is None else v'),)),
        BugSpec("tm_04_safe_still_escaped", "logic_bug", "safe filter output is still HTML-escaped",
                "`{{ raw | safe }}` escapes HTML tags even though marked safe.", (("tmpl/renderer.py", "if isinstance(val, _SafeStr) or not self.autoescape:", "if not self.autoescape:"),)),
        BugSpec("tm_05_comment_leaks", "logic_bug", "Template comments {# ... #} render as literal text",
                "Comments inside `{# ... #}` appear in rendered output.", (("tmpl/lexer.py", 'if raw.startswith("{#"):\n            pass  # comment stripped', 'if raw.startswith("{#"):\n            tokens.append(("TEXT", raw))'),)),
        BugSpec("tm_06_filter_chain_single", "logic_bug", "Only first filter in a pipe chain is applied",
                "`{{ user.name | strip | upper }}` ignores the second filter.", (("tmpl/renderer.py", "for fexpr in segments[1:]:", "for fexpr in segments[1:2]:"),)),
        BugSpec("tm_07_filter_arg_quotes", "edge_case", "Filter arguments keep surrounding quotes",
                "`tags | join('-')` joins using `'-'` with literal quotes instead of `-`.", (("tmpl/renderer.py", 'if (arg.startswith(\'"\') and arg.endswith(\'"\')) or (arg.startswith("\'") and arg.endswith("\'")):\n                arg = arg[1:-1]', 'pass'),)),
        BugSpec("tm_08_unknown_filter_noop", "error_handling", "Unknown filter is silently ignored instead of raising KeyError",
                "Using an undefined filter should raise KeyError.", (("tmpl/renderer.py", 'if fexpr not in self.filters:\n            raise KeyError(f"Unknown filter: {fexpr}")', 'if fexpr not in self.filters:\n            return value'),)),
        BugSpec("tm_09_if_not_cond", "logic_bug", "`{% if not x %}` evaluates truthiness of 'not x' variable instead of negating",
                "Negated conditions fail inside `{% if not ... %}`.", (("tmpl/renderer.py", 'if c.startswith("not "):\n            return not self._eval_cond(c[4:], ctx)', 'if False:\n            return False'),)),
        BugSpec("tm_10_if_eq_cond", "logic_bug", "`==` comparison in `{% if %}` is ignored",
                "`{% if role == 'admin' %}` always evaluates False.", (("tmpl/renderer.py", 'if "==" in c:', 'if "===" in c:'),)),
        BugSpec("tm_11_else_branch_dropped", "logic_bug", "`{% else %}` branch never renders when condition is False",
                "IfNode renders true_branch or empty string instead of false_branch.", (("tmpl/renderer.py", "branch = node.true_branch if self._eval_cond(node.condition, ctx) else node.false_branch", "branch = node.true_branch if self._eval_cond(node.condition, ctx) else []"),)),
        BugSpec("tm_12_unclosed_if", "validation_bug", "Unclosed `{% if %}` block is accepted without error",
                "Missing `{% endif %}` should raise ValueError.", (
                    ("tmpl/parser.py", 'if end_tag != "endif":\n                    raise ValueError("Unclosed {% if %} block")', 'pass'),
                    ("tmpl/parser.py", 'if stop_tags:\n        raise ValueError(f"Unclosed template block, expected one of {sorted(stop_tags)}")', 'pass'),
                )),
        BugSpec("tm_13_loop_index_zero", "off_by_one", "loop.index is 0-based instead of 1-based",
                "`loop.index` starts at 0 instead of 1.", (("tmpl/renderer.py", '"index": idx + 1, "index0": idx', '"index": idx, "index0": idx'),)),
        BugSpec("tm_14_loop_last_offbyone", "off_by_one", "loop.last is never True on the last iteration",
                "`loop.last` checks `idx == len(items)` instead of `len(items) - 1`.", (("tmpl/renderer.py", '"last": idx == len(items) - 1', '"last": idx == len(items)'),)),
        BugSpec("tm_15_loop_leaks_scope", "state_mutation", "For loop mutates outer context variable",
                "Iterating `{% for x in nums %}` overwrites outer `x` after the loop ends.", (("tmpl/renderer.py", "loop_ctx = dict(ctx)\n                    loop_ctx[node.var_name] = item", "loop_ctx = ctx\n                    loop_ctx[node.var_name] = item"),)),
        BugSpec("tm_16_recursive_include", "error_handling", "Recursive `{% include %}` hits RecursionError instead of ValueError",
                "Mutual includes `a -> b -> a` must raise ValueError.", (("tmpl/renderer.py", 'if node.partial_name in include_stack:\n                    raise ValueError(f"Recursive include detected: {node.partial_name}")', 'if False:\n                    raise ValueError("cycle")'),)),
        BugSpec("tm_17_include_quotes", "edge_case", "Partial name in `{% include 'badge' %}` retains quotes",
                "Quoted partial names raise KeyError because quotes aren't stripped.", (("tmpl/parser.py", """name = parts[1].strip("'").strip('"')""", 'name = parts[1]'),)),
        BugSpec("tm_18_missing_var_none_str", "edge_case", "Missing variable renders literal 'None' instead of empty string",
                "Undefined variables output 'None' instead of blank.", (("tmpl/renderer.py", "if val is None:\n                    continue", "if False:\n                    continue"),)),
        BugSpec("tm_19_dotted_lookup", "logic_bug", "Dotted variable lookup stops after first key",
                "`{{ user.name }}` returns dict instead of resolving nested key.", (("tmpl/renderer.py", "for p in parts:", "for p in parts[:1]:"),)),
        BugSpec("tm_20_autoescape_disabled", "logic_bug", "autoescape=True still emits unescaped HTML",
                "TemplateEngine(autoescape=True) fails to call escape_html.", (("tmpl/renderer.py", "out.append(escape_html(str(val)))", "out.append(str(val))"),)),
        BugSpec("tm_21_cross_include_and_filters", "cross_module", "Include renders with empty context and custom filters ignored",
                "Included partials lose caller context variables and join filter uses space instead of sep.", (
                    ("tmpl/renderer.py", "out.append(self._render_nodes(sub_nodes, ctx, include_stack | {node.partial_name}))", "out.append(self._render_nodes(sub_nodes, {}, include_stack | {node.partial_name}))"),
                    ("tmpl/filters.py", '"join": lambda v, sep=", ": sep.join(str(x) for x in v),', '"join": lambda v, sep=", ": " ".join(str(x) for x in v),'),
                )),
    ),
)

REPOS_PART_A: list[RepoBlueprint] = [
    _REPO_TASK_SCHEDULER,
    _REPO_CONFIG_PARSER,
    _REPO_MINI_SQL,
    _REPO_HTTP_ROUTER,
    _REPO_TTL_CACHE,
    _REPO_DAG_RESOLVER,
    _REPO_TEMPLATE_ENGINE,
]
