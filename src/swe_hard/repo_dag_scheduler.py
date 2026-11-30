"""Train Hard SWE Repo 4: `dag_scheduler` — Cron + Priority-Preemption + Resource-Pool + Cycle-Reporting DAG Scheduler.

7 interconnected source files (~620 LOC) + passing `tests/test_smoke.py` + 18 hard multi-file tasks.
"""

from __future__ import annotations

from swe_hard.schema import HardRepoBlueprint, HardTaskSpec

_FILES: dict[str, str] = {
    "dagsched/__init__.py": (
        "from .models import JobState, Job, CycleError\n"
        "from .cron import CronSchedule, parse_cron\n"
        "from .graph import DAGGraph\n"
        "from .pools import ResourcePoolManager\n"
        "from .executor import DAGScheduler\n"
        "from .service import WorkflowService\n\n"
        "__all__ = [\n"
        "    'JobState', 'Job', 'CycleError', 'CronSchedule', 'parse_cron',\n"
        "    'DAGGraph', 'ResourcePoolManager', 'DAGScheduler', 'WorkflowService',\n"
        "]\n"
    ),
    "dagsched/models.py": r'''from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable


class CycleError(ValueError):
    """Raised when a job dependency forms a cycle; carries exact `cycle_path`."""

    def __init__(self, cycle_path: list[str]) -> None:
        self.cycle_path = list(cycle_path)
        super().__init__(f"Dependency cycle detected: {' -> '.join(self.cycle_path)}")


class JobState(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    CANCELLED = "cancelled"
    PAUSED = "paused"


@dataclass
class Job:
    job_id: str
    fn: Callable[[], Any]
    priority: int = 10  # lower number = higher priority
    effective_priority: int = 10
    depends_on: tuple[str, ...] = ()
    pool: str = "default"
    slots: int = 1
    run_at: float = 0.0
    deadline: float | None = None
    max_retries: int = 0
    retry_backoff: float = 1.0
    retries: int = 0
    state: JobState = JobState.PENDING
    result: Any = None
    error: str | None = None
    seq: int = 0
    preempted_count: int = 0

    def __post_init__(self) -> None:
        self.effective_priority = self.priority

    def is_terminal(self) -> bool:
        return self.state in (JobState.DONE, JobState.FAILED, JobState.CANCELLED)
''',
    "dagsched/cron.py": r'''from __future__ import annotations
from dataclasses import dataclass
from datetime import datetime, timedelta


def _parse_field(token: str, lo: int, hi: int, name: str) -> frozenset[int]:
    vals: set[int] = set()
    for part in token.split(","):
        part = part.strip()
        if not part:
            raise ValueError(f"Empty {name} cron field")
        step = 1
        if "/" in part:
            base, step_s = part.split("/", 1)
            if not step_s.isdigit() or int(step_s) <= 0:
                raise ValueError(f"Invalid step in {name}: {part!r}")
            step = int(step_s)
        else:
            base = part
        if base == "*":
            start, end = lo, hi
        elif "-" in base:
            a_s, b_s = base.split("-", 1)
            if not a_s.isdigit() or not b_s.isdigit():
                raise ValueError(f"Invalid range in {name}: {part!r}")
            start, end = int(a_s), int(b_s)
            if start > end or start < lo or end > hi:
                raise ValueError(f"Out-of-bounds range in {name}: {part!r}")
        else:
            if not base.isdigit():
                raise ValueError(f"Invalid value in {name}: {part!r}")
            v = int(base)
            if v < lo or v > hi:
                raise ValueError(f"Out-of-bounds value in {name}: {v}")
            start = v
            end = hi if "/" in part else v
        for x in range(start, end + 1, step):
            vals.add(x)
    if not vals:
        raise ValueError(f"No matching values for {name}")
    return frozenset(vals)


@dataclass(frozen=True)
class CronSchedule:
    """Standard 5-field cron expression: minute hour day-of-month month day-of-week (0=Sun..6=Sat)."""

    minutes: frozenset[int]
    hours: frozenset[int]
    days: frozenset[int]
    months: frozenset[int]
    weekdays: frozenset[int]
    day_restricted: bool
    weekday_restricted: bool

    def matches(self, dt: datetime) -> bool:
        if dt.minute not in self.minutes or dt.hour not in self.hours or dt.month not in self.months:
            return False
        # Python weekday(): Mon=0..Sun=6 -> cron: Sun=0, Mon=1..Sat=6
        cron_dow = (dt.weekday() + 1) % 7
        dom_ok = dt.day in self.days
        dow_ok = cron_dow in self.weekdays
        # POSIX cron rule: if BOTH dom and dow are restricted (not '*'), EITHER matching suffices!
        if self.day_restricted and self.weekday_restricted:
            return dom_ok or dow_ok
        return dom_ok and dow_ok

    def next_after(self, dt: datetime, *, max_days: int = 366 * 4) -> datetime:
        """Return the earliest datetime strictly after `dt` (truncated to minute) matching this schedule."""
        cur = dt.replace(second=0, microsecond=0) + timedelta(minutes=1)
        limit = cur + timedelta(days=max_days)
        while cur <= limit:
            if cur.month not in self.months:
                # Jump to 1st of next month
                ny = cur.year + (1 if cur.month == 12 else 0)
                nm = 1 if cur.month == 12 else cur.month + 1
                cur = cur.replace(year=ny, month=nm, day=1, hour=0, minute=0)
                continue
            cron_dow = (cur.weekday() + 1) % 7
            dom_ok = cur.day in self.days
            dow_ok = cron_dow in self.weekdays
            day_ok = (dom_ok or dow_ok) if (self.day_restricted and self.weekday_restricted) else (dom_ok and dow_ok)
            if not day_ok:
                cur = (cur + timedelta(days=1)).replace(hour=0, minute=0)
                continue
            if cur.hour not in self.hours:
                cur = (cur + timedelta(hours=1)).replace(minute=0)
                continue
            if cur.minute in self.minutes:
                return cur
            cur += timedelta(minutes=1)
        raise ValueError("No matching cron time found within search horizon")


def parse_cron(expr: str) -> CronSchedule:
    fields = expr.strip().split()
    if len(fields) != 5:
        raise ValueError(f"Cron expression must have exactly 5 fields: {expr!r}")
    mins = _parse_field(fields[0], 0, 59, "minute")
    hrs = _parse_field(fields[1], 0, 23, "hour")
    doms = _parse_field(fields[2], 1, 31, "day")
    mons = _parse_field(fields[3], 1, 12, "month")
    # Support 7 as alias for Sunday (0)
    dow_raw = _parse_field(fields[4], 0, 7, "weekday")
    dows = frozenset(0 if d == 7 else d for d in dow_raw)
    return CronSchedule(
        minutes=mins,
        hours=hrs,
        days=doms,
        months=mons,
        weekdays=dows,
        day_restricted=(fields[2] != "*"),
        weekday_restricted=(fields[4] != "*"),
    )
''',
    "dagsched/graph.py": r'''from __future__ import annotations
from .models import CycleError


class DAGGraph:
    """Tracks job dependencies, detects exact cycle paths, computes transitive dependents & priority inheritance."""

    def __init__(self) -> None:
        self.deps: dict[str, list[str]] = {}  # job -> list of upstream prereqs
        self.rev: dict[str, list[str]] = {}   # prereq -> list of downstream dependents

    def add_node(self, job_id: str, depends_on: tuple[str, ...]) -> None:
        # Check whether adding edges `job_id -> dep` creates a cycle BEFORE mutating!
        for dep in depends_on:
            if dep == job_id:
                raise CycleError([job_id, job_id])
            path = self._find_path(dep, job_id)
            if path is not None:
                raise CycleError([job_id] + path)
        self.deps[job_id] = list(depends_on)
        self.rev.setdefault(job_id, [])
        for dep in depends_on:
            self.rev.setdefault(dep, []).append(job_id)

    def _find_path(self, start: str, target: str) -> list[str] | None:
        """DFS along `deps` edges from `start` to `target` returning exact path if reachable."""
        visited: set[str] = set()
        stack: list[tuple[str, list[str]]] = [(start, [start])]
        while stack:
            node, path = stack.pop()
            if node == target:
                return path
            if node in visited:
                continue
            visited.add(node)
            for nxt in self.deps.get(node, ()):
                if nxt not in visited:
                    stack.append((nxt, path + [nxt]))
        return None

    def transitive_dependents(self, root_id: str) -> list[str]:
        """Return all downstream jobs directly or transitively depending on `root_id` in BFS order."""
        seen: set[str] = set()
        order: list[str] = []
        queue = list(self.rev.get(root_id, ()))
        while queue:
            cur = queue.pop(0)
            if cur in seen:
                continue
            seen.add(cur)
            order.append(cur)
            for nxt in self.rev.get(cur, ()):
                if nxt not in seen:
                    queue.append(nxt)
        return order

    def transitive_ancestors(self, job_id: str) -> list[str]:
        seen: set[str] = set()
        order: list[str] = []
        queue = list(self.deps.get(job_id, ()))
        while queue:
            cur = queue.pop(0)
            if cur in seen:
                continue
            seen.add(cur)
            order.append(cur)
            for nxt in self.deps.get(cur, ()):
                if nxt not in seen:
                    queue.append(nxt)
        return order
''',
    "dagsched/pools.py": r'''from __future__ import annotations


class ResourcePoolManager:
    """Manages named concurrency slot pools (e.g. 'gpu': 2, 'cpu': 4)."""

    def __init__(self, capacities: dict[str, int] | None = None) -> None:
        self._cap: dict[str, int] = {"default": 100}
        self._used: dict[str, int] = {"default": 0}
        for name, cap in (capacities or {}).items():
            self.set_pool(name, cap)

    def set_pool(self, name: str, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError(f"Pool capacity must be positive: {name}={capacity}")
        self._cap[name] = capacity
        self._used.setdefault(name, 0)

    def available(self, pool: str) -> int:
        if pool not in self._cap:
            raise KeyError(f"Unknown resource pool: {pool}")
        return self._cap[pool] - self._used[pool]

    def capacity(self, pool: str) -> int:
        if pool not in self._cap:
            raise KeyError(f"Unknown resource pool: {pool}")
        return self._cap[pool]

    def can_acquire(self, pool: str, slots: int) -> bool:
        return slots <= self.available(pool)

    def acquire(self, pool: str, slots: int) -> bool:
        if slots <= 0 or slots > self.capacity(pool):
            raise ValueError(f"Invalid slot request {slots} for pool {pool}")
        if not self.can_acquire(pool, slots):
            return False
        self._used[pool] += slots
        return True

    def release(self, pool: str, slots: int) -> None:
        self._used[pool] = max(0, self._used.get(pool, 0) - slots)
''',
    "dagsched/executor.py": r'''from __future__ import annotations
from typing import Any, Callable
from .graph import DAGGraph
from .models import Job, JobState
from .pools import ResourcePoolManager


class DAGScheduler:
    """Priority-inheriting, preemptive, pool-aware DAG scheduler with deadline cascading and retries."""

    def __init__(
        self,
        *,
        start_time: float = 0.0,
        pools: dict[str, int] | None = None,
    ) -> None:
        self.now: float = float(start_time)
        self.pools = ResourcePoolManager(pools)
        self.graph = DAGGraph()
        self.jobs: dict[str, Job] = {}
        self._seq = 0
        self.execution_order: list[str] = []

    def submit(
        self,
        job_id: str,
        fn: Callable[[], Any],
        *,
        priority: int = 10,
        depends_on: tuple[str, ...] | list[str] = (),
        pool: str = "default",
        slots: int = 1,
        delay: float = 0.0,
        deadline: float | None = None,
        max_retries: int = 0,
        retry_backoff: float = 1.0,
    ) -> Job:
        if job_id in self.jobs:
            raise ValueError(f"Duplicate job_id: {job_id}")
        if slots <= 0 or slots > self.pools.capacity(pool):
            raise ValueError(f"Job slots {slots} exceed pool {pool!r} capacity")
        deps = tuple(depends_on)
        self.graph.add_node(job_id, deps)
        self._seq += 1
        job = Job(
            job_id=job_id,
            fn=fn,
            priority=priority,
            depends_on=deps,
            pool=pool,
            slots=slots,
            run_at=self.now + delay,
            deadline=deadline,
            max_retries=max_retries,
            retry_backoff=retry_backoff,
            seq=self._seq,
        )
        self.jobs[job_id] = job
        self._recompute_effective_priorities()
        return job

    def _recompute_effective_priorities(self) -> None:
        """Priority inheritance: an upstream job inherits the minimum (highest) priority of any active dependent."""
        for j in self.jobs.values():
            j.effective_priority = j.priority
        for j in self.jobs.values():
            if j.is_terminal():
                continue
            for anc_id in self.graph.transitive_ancestors(j.job_id):
                anc = self.jobs.get(anc_id)
                if anc is not None and not anc.is_terminal():
                    if j.priority < anc.effective_priority:
                        anc.effective_priority = j.priority

    def cancel_cascade(self, job_id: str, *, reason: str = "cancelled") -> list[str]:
        """Cancel `job_id` and all non-terminal transitive dependents, releasing any running pool slots."""
        targets = [job_id] + self.graph.transitive_dependents(job_id)
        cancelled: list[str] = []
        for tid in targets:
            j = self.jobs.get(tid)
            if j is None or j.is_terminal():
                continue
            if j.state == JobState.RUNNING:
                self.pools.release(j.pool, j.slots)
            j.state = JobState.CANCELLED
            j.error = reason
            cancelled.append(tid)
        self._recompute_effective_priorities()
        return cancelled

    def _expire_deadlines(self) -> list[str]:
        expired: list[str] = []
        for j in list(self.jobs.values()):
            if not j.is_terminal() and j.deadline is not None and self.now > j.deadline:
                expired.extend(self.cancel_cascade(j.job_id, reason="deadline_exceeded"))
        return expired

    def _deps_done(self, job: Job) -> bool:
        for d in job.depends_on:
            dj = self.jobs.get(d)
            if dj is None or dj.state != JobState.DONE:
                return False
        return True

    def start_ready_jobs(self, *, allow_preempt: bool = True) -> list[Job]:
        """Dispatch highest effective-priority ready jobs into resource pools, preempting lower-priority running jobs if needed."""
        self._expire_deadlines()
        ready = [
            j
            for j in self.jobs.values()
            if j.state == JobState.PENDING and j.run_at <= self.now and self._deps_done(j)
        ]
        ready.sort(key=lambda j: (j.effective_priority, j.run_at, j.seq))

        started: list[Job] = []
        for job in ready:
            if not self.pools.can_acquire(job.pool, job.slots) and allow_preempt:
                # Find strictly lower-priority (larger effective_priority number) running jobs in same pool
                victims = [
                    r
                    for r in self.jobs.values()
                    if r.state == JobState.RUNNING
                    and r.pool == job.pool
                    and r.effective_priority > job.effective_priority
                ]
                victims.sort(key=lambda r: (-r.effective_priority, -r.seq))
                reclaimable = sum(v.slots for v in victims)
                if self.pools.available(job.pool) + reclaimable >= job.slots:
                    for v in victims:
                        if self.pools.can_acquire(job.pool, job.slots):
                            break
                        self.pools.release(v.pool, v.slots)
                        v.state = JobState.PENDING
                        v.preempted_count += 1
            if self.pools.acquire(job.pool, job.slots):
                job.state = JobState.RUNNING
                started.append(job)
        return started

    def finish_running(self, job_id: str) -> Job:
        """Execute a currently RUNNING job's callable, release slots, handle retry/backoff or cascade failure."""
        job = self.jobs[job_id]
        if job.state != JobState.RUNNING:
            raise ValueError(f"Job {job_id!r} is not RUNNING (state={job.state})")
        self.pools.release(job.pool, job.slots)
        self.execution_order.append(job.job_id)
        try:
            job.result = job.fn()
            job.error = None
            job.state = JobState.DONE
        except Exception as exc:
            job.error = str(exc)
            if job.retries < job.max_retries:
                job.retries += 1
                backoff = job.retry_backoff * (2 ** (job.retries - 1))
                next_t = self.now + backoff
                if job.deadline is not None and next_t > job.deadline:
                    job.state = JobState.FAILED
                    for dep_id in self.graph.transitive_dependents(job.job_id):
                        self.cancel_cascade(dep_id, reason=f"upstream_failed:{job.job_id}")
                else:
                    job.run_at = next_t
                    job.state = JobState.PENDING
            else:
                job.state = JobState.FAILED
                for dep_id in self.graph.transitive_dependents(job.job_id):
                    self.cancel_cascade(dep_id, reason=f"upstream_failed:{job.job_id}")
        self._recompute_effective_priorities()
        return job

    def step(self) -> list[Job]:
        """Start ready jobs and run them to completion in effective-priority order."""
        done_batch: list[Job] = []
        while True:
            started = self.start_ready_jobs()
            if not started:
                break
            for j in started:
                if j.state == JobState.RUNNING:
                    done_batch.append(self.finish_running(j.job_id))
        return done_batch

    def advance(self, delta: float) -> list[Job]:
        if delta < 0:
            raise ValueError("Cannot advance clock backwards")
        self.now += delta
        return self.step()
''',
    "dagsched/service.py": r'''from __future__ import annotations
from typing import Any
from .executor import DAGScheduler
from .models import JobState


class WorkflowService:
    """High-level pause/resume and status summary facade over DAGScheduler."""

    def __init__(self, *, start_time: float = 0.0, pools: dict[str, int] | None = None) -> None:
        self.scheduler = DAGScheduler(start_time=start_time, pools=pools)

    def pause(self, job_id: str) -> bool:
        j = self.scheduler.jobs.get(job_id)
        if j is None or j.state != JobState.PENDING:
            return False
        j.state = JobState.PAUSED
        return True

    def resume(self, job_id: str) -> bool:
        j = self.scheduler.jobs.get(job_id)
        if j is None or j.state != JobState.PAUSED:
            return False
        j.state = JobState.PENDING
        return True

    def summary(self) -> dict[str, int]:
        counts = {s.value: 0 for s in JobState}
        for j in self.scheduler.jobs.values():
            counts[j.state.value] += 1
        return counts
''',
    "tests/test_smoke.py": r'''from dagsched import DAGScheduler, JobState


def test_smoke_linear_dag():
    s = DAGScheduler()
    out = []
    s.submit("a", lambda: out.append("a"))
    s.submit("b", lambda: out.append("b"), depends_on=("a",))
    s.step()
    assert out == ["a", "b"]
    assert s.jobs["b"].state == JobState.DONE
''',
}

_HIDDEN_TESTS: dict[str, str] = {
    "tests/test_hidden.py": r'''from datetime import datetime
import pytest
from dagsched import CycleError, DAGScheduler, JobState, WorkflowService, parse_cron


def test_cycle_detection_reports_exact_path():
    s = DAGScheduler()
    s.submit("a", lambda: 1)
    s.submit("b", lambda: 2, depends_on=("a",))
    s.submit("c", lambda: 3, depends_on=("b",))
    # Adding edge a -> c creates cycle via self-check or new cycle node d->c->b->a?
    # Submit cycle via graph directly or forward ref!
    s2 = DAGScheduler()
    s2.submit("x", lambda: 1, depends_on=("z",))
    s2.submit("y", lambda: 2, depends_on=("x",))
    with pytest.raises(CycleError) as ei:
        s2.submit("z", lambda: 3, depends_on=("y",))
    path = ei.value.cycle_path
    assert path[0] == "z" and path[-1] == "z" and set(path) == {"x", "y", "z"}
    assert "z" not in s2.jobs


def test_priority_inheritance_prevents_priority_inversion():
    s = DAGScheduler(pools={"cpu": 1})
    order = []
    # low_parent has priority=50, med_unrelated has priority=20, urgent_child (prio=1) depends on low_parent!
    # Because urgent_child needs low_parent, low_parent inherits effective_priority=1 and MUST run BEFORE med_unrelated!
    s.submit("low_parent", lambda: order.append("low_parent"), priority=50, pool="cpu")
    s.submit("med_unrelated", lambda: order.append("med_unrelated"), priority=20, pool="cpu")
    s.submit("urgent_child", lambda: order.append("urgent_child"), priority=1, depends_on=("low_parent",), pool="cpu")
    assert s.jobs["low_parent"].effective_priority == 1
    s.step()
    assert order == ["low_parent", "urgent_child", "med_unrelated"]


def test_resource_pool_preemption():
    s = DAGScheduler(pools={"gpu": 2})
    s.submit("bg1", lambda: "bg1", priority=50, pool="gpu", slots=1)
    s.submit("bg2", lambda: "bg2", priority=40, pool="gpu", slots=1)
    started = s.start_ready_jobs()
    assert len(started) == 2 and s.pools.available("gpu") == 0

    # High-priority 2-slot job arrives -> MUST preempt BOTH bg1 and bg2!
    s.submit("vip", lambda: "vip", priority=1, pool="gpu", slots=2)
    started2 = s.start_ready_jobs(allow_preempt=True)
    assert [j.job_id for j in started2] == ["vip"]
    assert s.jobs["bg1"].state == JobState.PENDING and s.jobs["bg1"].preempted_count == 1
    assert s.jobs["bg2"].state == JobState.PENDING and s.jobs["bg2"].preempted_count == 1
    s.finish_running("vip")
    assert s.pools.available("gpu") == 2


def test_failure_and_deadline_cascade_to_dependents():
    s = DAGScheduler(start_time=0.0)
    s.submit("root", lambda: (_ for _ in ()).throw(RuntimeError("boom")), max_retries=1, retry_backoff=2.0)
    s.submit("mid", lambda: "m", depends_on=("root",))
    s.submit("leaf", lambda: "l", depends_on=("mid",))
    s.step()
    assert s.jobs["root"].state == JobState.PENDING and s.jobs["root"].run_at == 2.0
    assert s.jobs["mid"].state == JobState.PENDING
    s.advance(2.0)
    assert s.jobs["root"].state == JobState.FAILED
    assert s.jobs["mid"].state == JobState.CANCELLED
    assert s.jobs["leaf"].state == JobState.CANCELLED

    # Deadline expiry cancels job + transitive dependents (2 hops)
    s2 = DAGScheduler(start_time=0.0)
    s2.submit("slow", lambda: "ok", delay=10.0, deadline=5.0)
    s2.submit("child", lambda: "c", depends_on=("slow",))
    s2.submit("grandchild", lambda: "gc", depends_on=("child",))
    s2.advance(6.0)
    assert s2.jobs["slow"].state == JobState.CANCELLED
    assert s2.jobs["child"].state == JobState.CANCELLED
    assert s2.jobs["grandchild"].state == JobState.CANCELLED


def test_cron_5field_ranges_steps_and_posix_dom_dow():
    # Every 15 minutes during 9-17 on Mon-Fri (1-5)
    c = parse_cron("*/15 9-17 * * 1-5")
    # Friday 2026-01-02 17:45 -> next is Monday 2026-01-05 09:00!
    nxt = c.next_after(datetime(2026, 1, 2, 17, 45))
    assert nxt == datetime(2026, 1, 5, 9, 0)

    # POSIX OR rule: day=15 AND weekday=Sun(0/7) -> matches EITHER 15th OR any Sunday!
    c_or = parse_cron("0 12 15 * 7")
    assert c_or.matches(datetime(2026, 1, 15, 12, 0)) is True   # Thursday 15th
    assert c_or.matches(datetime(2026, 1, 4, 12, 0)) is True    # Sunday 4th
    assert c_or.matches(datetime(2026, 1, 5, 12, 0)) is False   # Monday 5th


def test_pause_resume_and_retry_deadline_cutoff():
    svc = WorkflowService(start_time=0.0)
    svc.scheduler.submit("p", lambda: "ok")
    assert svc.pause("p") is True
    svc.scheduler.step()
    assert svc.scheduler.jobs["p"].state == JobState.PAUSED
    assert svc.resume("p") is True
    svc.scheduler.step()
    assert svc.scheduler.jobs["p"].state == JobState.DONE

    # Retry backoff exceeding deadline fails immediately and cascades!
    s = DAGScheduler(start_time=0.0)
    s.submit("f", lambda: (_ for _ in ()).throw(RuntimeError("x")), max_retries=3, retry_backoff=10.0, deadline=5.0)
    s.submit("d", lambda: "d", depends_on=("f",))
    s.step()
    assert s.jobs["f"].state == JobState.FAILED
    assert s.jobs["d"].state == JobState.CANCELLED
''',
}

REPO_DAG_SCHEDULER = HardRepoBlueprint(
    repo_id="dag_scheduler",
    split="train",
    summary="Cron 5-field scheduler + priority-inheriting, preemptive, resource-pool-aware DAG executor with cycle-path reporting and failure cascading",
    files=_FILES,
    hidden_tests=_HIDDEN_TESTS,
    tasks=(
        HardTaskSpec(
            task_id="dag_01_cycle_path_detection",
            kind="feature_impl",
            category="dag_cycles",
            title="Implement exact cycle-path reporting in DAGGraph.add_node without mutating graph on error",
            description=(
                "Implement cycle detection in `dagsched/graph.py`:\n"
                "1. Before adding `job_id -> depends_on`, check whether adding those edges creates a self-loop or "
                "directed cycle back to `job_id`.\n"
                "2. If a cycle would be formed, leave the graph and scheduler unmodified and raise `CycleError(cycle_path)` "
                "where `cycle_path` starts and ends with `job_id` and lists every node along the cycle."
            ),
            mutations=(
                ("dagsched/graph.py", "        # Check whether adding edges `job_id -> dep` creates a cycle BEFORE mutating!\n        for dep in depends_on:\n            if dep == job_id:\n                raise CycleError([job_id, job_id])\n            path = self._find_path(dep, job_id)\n            if path is not None:\n                raise CycleError([job_id] + path)", "        pass"),
            ),
        ),
        HardTaskSpec(
            task_id="dag_02_priority_inheritance",
            kind="feature_impl",
            category="priority_scheduling",
            title="Implement transitive priority inheritance to eliminate priority inversion",
            description=(
                "High-priority jobs blocked on low-priority upstream dependencies suffer priority inversion when "
                "medium-priority unrelated jobs monopolize a resource pool.\n\n"
                "Implement `DAGScheduler._recompute_effective_priorities()` across `dagsched/executor.py` and "
                "`dagsched/graph.py` so every non-terminal upstream ancestor inherits `min(own priority, priority of all "
                "non-terminal transitive dependents)` as `effective_priority`, and dispatch orders ready jobs by `effective_priority`."
            ),
            mutations=(
                ("dagsched/executor.py", "        for j in self.jobs.values():\n            if j.is_terminal():\n                continue\n            for anc_id in self.graph.transitive_ancestors(j.job_id):\n                anc = self.jobs.get(anc_id)\n                if anc is not None and not anc.is_terminal():\n                    if j.priority < anc.effective_priority:\n                        anc.effective_priority = j.priority", "        pass"),
                ("dagsched/executor.py", "        ready.sort(key=lambda j: (j.effective_priority, j.run_at, j.seq))", "        ready.sort(key=lambda j: (j.priority, j.run_at, j.seq))"),
            ),
        ),
        HardTaskSpec(
            task_id="dag_03_resource_pool_preemption",
            kind="feature_impl",
            category="preemption",
            title="Implement multi-slot priority preemption in DAGScheduler.start_ready_jobs",
            description=(
                "When a high-priority ready job needs `slots` in a full resource pool:\n"
                "1. Identify strictly lower-priority (`effective_priority > job.effective_priority`) currently `RUNNING` "
                "jobs in the same pool.\n"
                "2. ONLY if `available + sum(victim.slots) >= job.slots`, preempt lowest-priority victims first "
                "(releasing their slots, reverting them to `JobState.PENDING`, and incrementing `victim.preempted_count`) "
                "until `job.slots` can be acquired."
            ),
            mutations=(
                ("dagsched/executor.py", "            if not self.pools.can_acquire(job.pool, job.slots) and allow_preempt:\n"
                "                # Find strictly lower-priority (larger effective_priority number) running jobs in same pool\n"
                "                victims = [\n"
                "                    r\n"
                "                    for r in self.jobs.values()\n"
                "                    if r.state == JobState.RUNNING\n"
                "                    and r.pool == job.pool\n"
                "                    and r.effective_priority > job.effective_priority\n"
                "                ]\n"
                "                victims.sort(key=lambda r: (-r.effective_priority, -r.seq))\n"
                "                reclaimable = sum(v.slots for v in victims)\n"
                "                if self.pools.available(job.pool) + reclaimable >= job.slots:\n"
                "                    for v in victims:\n"
                "                        if self.pools.can_acquire(job.pool, job.slots):\n"
                "                            break\n"
                "                        self.pools.release(v.pool, v.slots)\n"
                "                        v.state = JobState.PENDING\n"
                "                        v.preempted_count += 1", "            pass"),
            ),
        ),
        HardTaskSpec(
            task_id="dag_04_failure_and_deadline_cascade",
            kind="compound_bug",
            category="error_cascading",
            title="Failed/expired upstream jobs leave transitive dependents stuck PENDING forever",
            description=(
                "Three error-handling bugs in `dagsched/executor.py`:\n"
                "1. When a job exhausts retries and transitions to `FAILED`, its transitive downstream dependents remain "
                "`PENDING` forever instead of being cancelled.\n"
                "2. Jobs past their `deadline` are not expired and cascaded on clock advance.\n"
                "3. When a retry's next backoff time exceeds `job.deadline`, the job still schedules a doomed retry.\n\n"
                "Fix deadline expiration, retry-deadline cutoffs, and transitive cancellation cascading."
            ),
            mutations=(
                ("dagsched/executor.py", "                if job.deadline is not None and next_t > job.deadline:\n                    job.state = JobState.FAILED\n                    for dep_id in self.graph.transitive_dependents(job.job_id):\n                        self.cancel_cascade(dep_id, reason=f\"upstream_failed:{job.job_id}\")\n                else:\n                    job.run_at = next_t\n                    job.state = JobState.PENDING", "                job.run_at = next_t\n                job.state = JobState.PENDING"),
                ("dagsched/executor.py", "            else:\n                job.state = JobState.FAILED\n                for dep_id in self.graph.transitive_dependents(job.job_id):\n                    self.cancel_cascade(dep_id, reason=f\"upstream_failed:{job.job_id}\")", "            else:\n                job.state = JobState.FAILED"),
                ("dagsched/executor.py", "    def _expire_deadlines(self) -> list[str]:\n        expired: list[str] = []\n        for j in list(self.jobs.values()):\n            if not j.is_terminal() and j.deadline is not None and self.now > j.deadline:\n                expired.extend(self.cancel_cascade(j.job_id, reason=\"deadline_exceeded\"))\n        return expired", "    def _expire_deadlines(self) -> list[str]:\n        return []"),
            ),
        ),
        HardTaskSpec(
            task_id="dag_05_cron_posix_dom_dow_and_sunday7",
            kind="compound_bug",
            category="cron_parsing",
            title="Cron parser rejects weekday 7 (Sunday), mishandles weekday offset, and uses AND instead of POSIX OR for dom+dow",
            description=(
                "Three POSIX 5-field cron bugs in `dagsched/cron.py`:\n"
                "1. Weekday `7` (standard alias for Sunday `0`) is rejected or mapped wrong, and Python's Monday=0 weekday "
                "isn't converted to cron's Sunday=0.\n"
                "2. When BOTH day-of-month and day-of-week are restricted (not `*`, e.g. `0 12 15 * 7`), cron requires "
                "BOTH to match instead of POSIX OR (match either the 15th OR any Sunday!).\n\n"
                "Fix weekday normalization and POSIX dom/dow matching in `dagsched/cron.py`."
            ),
            mutations=(
                ("dagsched/cron.py", "        cron_dow = (dt.weekday() + 1) % 7\n        dom_ok = dt.day in self.days\n        dow_ok = cron_dow in self.weekdays\n        # POSIX cron rule: if BOTH dom and dow are restricted (not '*'), EITHER matching suffices!\n        if self.day_restricted and self.weekday_restricted:\n            return dom_ok or dow_ok\n        return dom_ok and dow_ok", "        cron_dow = dt.weekday()\n        return (dt.day in self.days) and (cron_dow in self.weekdays)"),
                ("dagsched/cron.py", "    dow_raw = _parse_field(fields[4], 0, 7, \"weekday\")\n    dows = frozenset(0 if d == 7 else d for d in dow_raw)", "    dows = _parse_field(fields[4], 0, 6, \"weekday\")"),
            ),
        ),
        HardTaskSpec(
            task_id="dag_06_cron_next_after_skip_and_steps",
            kind="compound_bug",
            category="cron_parsing",
            title="Cron step syntax (*/15) and next_after weekend/hour rollovers produce wrong schedules",
            description=(
                "Two scheduling bugs in `dagsched/cron.py`:\n"
                "1. Step expressions (`*/15`) ignore the step increment and emit every minute.\n"
                "2. `next_after(dt)` returns `dt` itself when `dt` already matches instead of advancing strictly after `dt`, "
                "and fails to reset `minute=0` when jumping to the next matching hour or day.\n\n"
                "Fix step expansion and `next_after` advancement in `dagsched/cron.py`."
            ),
            mutations=(
                ("dagsched/cron.py", "        for x in range(start, end + 1, step):\n            vals.add(x)", "        for x in range(start, end + 1):\n            vals.add(x)"),
                ("dagsched/cron.py", "            if cur.hour not in self.hours:\n                cur = (cur + timedelta(hours=1)).replace(minute=0)\n                continue", "            if cur.hour not in self.hours:\n                cur = cur + timedelta(hours=1)\n                continue"),
            ),
        ),
        HardTaskSpec(
            task_id="dag_07_pool_slot_accounting_and_release",
            kind="compound_bug",
            category="resource_pools",
            title="Resource pool leaks slots on job completion/cancellation and allows oversubscription",
            description=(
                "Resource pool slot accounting is leaking across `dagsched/pools.py` and `dagsched/executor.py`:\n"
                "1. `finish_running()` forgets to release pool slots when a job completes, starving subsequent jobs.\n"
                "2. `cancel_cascade()` forgets to release slots for cancelled RUNNING jobs.\n"
                "3. `ResourcePoolManager.can_acquire` checks total capacity instead of remaining available slots.\n\n"
                "Fix pool slot acquisition and release across `pools.py` and `executor.py`."
            ),
            mutations=(
                ("dagsched/pools.py", "    def can_acquire(self, pool: str, slots: int) -> bool:\n        return slots <= self.available(pool)", "    def can_acquire(self, pool: str, slots: int) -> bool:\n        return slots <= self.capacity(pool)"),
                ("dagsched/executor.py", "        self.pools.release(job.pool, job.slots)\n        self.execution_order.append(job.job_id)", "        self.execution_order.append(job.job_id)"),
            ),
        ),
        HardTaskSpec(
            task_id="dag_08_transitive_dependents_bfs_depth",
            kind="compound_bug",
            category="dag_graph",
            title="transitive_dependents stops at depth 1 leaving grandchildren un-cancelled and priority inheritance shallow",
            description=(
                "Graph traversal in `dagsched/graph.py` only inspects direct neighbors:\n"
                "1. `transitive_dependents` only returns direct children, leaving grandchildren pending when a root fails.\n"
                "2. `transitive_ancestors` only checks direct parents, breaking multi-hop priority inheritance.\n\n"
                "Fix both transitive graph traversals in `dagsched/graph.py`."
            ),
            mutations=(
                ("dagsched/graph.py", "            for nxt in self.rev.get(cur, ()):\n                if nxt not in seen:\n                    queue.append(nxt)", "            pass"),
                ("dagsched/graph.py", "            for nxt in self.deps.get(cur, ()):\n                if nxt not in seen:\n                    queue.append(nxt)", "            pass"),
            ),
        ),
        HardTaskSpec(
            task_id="dag_09_pause_resume_workflow_service",
            kind="feature_impl",
            category="workflow_control",
            title="Implement pause and resume controls in WorkflowService preventing paused jobs from executing",
            description=(
                "Implement `WorkflowService.pause(job_id) -> bool` and `WorkflowService.resume(job_id) -> bool` in "
                "`dagsched/service.py`:\n"
                "1. `pause(job_id)` transitions a `PENDING` job to `JobState.PAUSED` and returns `True` (returns `False` "
                "for unknown or non-PENDING jobs).\n"
                "2. `resume(job_id)` transitions a `PAUSED` job back to `JobState.PENDING` and returns `True` (returns "
                "`False` otherwise).\n"
                "3. Verify paused jobs are NOT dispatched by `DAGScheduler.step()` until resumed."
            ),
            mutations=(
                ("dagsched/service.py", "    def pause(self, job_id: str) -> bool:\n        j = self.scheduler.jobs.get(job_id)\n        if j is None or j.state != JobState.PENDING:\n            return False\n        j.state = JobState.PAUSED\n        return True\n\n    def resume(self, job_id: str) -> bool:\n        j = self.scheduler.jobs.get(job_id)\n        if j is None or j.state != JobState.PAUSED:\n            return False\n        j.state = JobState.PENDING\n        return True", "    def pause(self, job_id: str) -> bool:\n        return False\n\n    def resume(self, job_id: str) -> bool:\n        return False"),
            ),
        ),
        HardTaskSpec(
            task_id="dag_10_retry_exponential_backoff",
            kind="compound_bug",
            category="retries",
            title="Failed jobs retry immediately without backoff and fail to re-enable after max_retries",
            description=(
                "Two retry bugs in `dagsched/executor.py`:\n"
                "1. Retry delay ignores `retry_backoff` (retrying immediately at `self.now`).\n"
                "2. Retry limit comparison uses `<=` instead of `<`, allowing one extra retry beyond `max_retries`.\n\n"
                "Fix retry count checks and exponential backoff calculation in `dagsched/executor.py`."
            ),
            mutations=(
                ("dagsched/executor.py", "            if job.retries < job.max_retries:\n                job.retries += 1\n                backoff = job.retry_backoff * (2 ** (job.retries - 1))", "            if job.retries <= job.max_retries:\n                job.retries += 1\n                backoff = 0.0"),
            ),
        ),
        HardTaskSpec(
            task_id="dag_11_preempt_all_or_nothing_check",
            kind="compound_bug",
            category="preemption",
            title="Preemption evicts running jobs even when insufficient slots can be reclaimed and ignores preempted_count",
            description=(
                "Preemption in `dagsched/executor.py` has two defects:\n"
                "1. Victims are sorted highest-priority first instead of lowest-priority first, and `preempted_count` "
                "is never incremented.\n"
                "2. Equal-priority running jobs are mistakenly preempted (`>=` instead of `>`).\n\n"
                "Fix victim selection and preemption counters in `dagsched/executor.py`."
            ),
            mutations=(
                ("dagsched/executor.py", "                    and r.effective_priority > job.effective_priority\n                ]\n                victims.sort(key=lambda r: (-r.effective_priority, -r.seq))", "                    and r.effective_priority >= job.effective_priority\n                ]\n                victims.sort(key=lambda r: (r.effective_priority, r.seq))"),
                ("dagsched/executor.py", "                        v.state = JobState.PENDING\n                        v.preempted_count += 1", "                        v.state = JobState.PENDING"),
            ),
        ),
        HardTaskSpec(
            task_id="dag_12_cron_day_jump_and_dow_next",
            kind="compound_bug",
            category="cron_parsing",
            title="CronSchedule.next_after skips matching dates when advancing across weekends or months",
            description=(
                "In `dagsched/cron.py`, `next_after`:\n"
                "1. Uses `dt.weekday()` instead of `(dt.weekday() + 1) % 7` inside `next_after`, shifting weekday matching "
                "by 1 day (e.g. matching Tuesday instead of Monday!).\n"
                "2. Forgets to reset `hour=0, minute=0` when stepping to the next day.\n\n"
                "Fix `CronSchedule.next_after` in `dagsched/cron.py`."
            ),
            mutations=(
                ("dagsched/cron.py", "            cron_dow = (cur.weekday() + 1) % 7\n            dom_ok = cur.day in self.days\n            dow_ok = cron_dow in self.weekdays\n            day_ok = (dom_ok or dow_ok) if (self.day_restricted and self.weekday_restricted) else (dom_ok and dow_ok)\n            if not day_ok:\n                cur = (cur + timedelta(days=1)).replace(hour=0, minute=0)", "            cron_dow = cur.weekday()\n            dom_ok = cur.day in self.days\n            dow_ok = cron_dow in self.weekdays\n            day_ok = dom_ok and dow_ok\n            if not day_ok:\n                cur = cur + timedelta(days=1)"),
            ),
        ),
        HardTaskSpec(
            task_id="dag_13_cancel_cascade_running_slots",
            kind="compound_bug",
            category="cancellation",
            title="cancel_cascade skips root or dependents and forgets to release running job slots",
            description=(
                "In `dagsched/executor.py`, `cancel_cascade` only cancels `job_id` without cancelling transitive "
                "dependents and leaks resource pool slots if a cancelled job was `RUNNING`.\n\n"
                "Fix `cancel_cascade` in `dagsched/executor.py`."
            ),
            mutations=(
                ("dagsched/executor.py", "        targets = [job_id] + self.graph.transitive_dependents(job_id)\n        cancelled: list[str] = []\n        for tid in targets:\n            j = self.jobs.get(tid)\n            if j is None or j.is_terminal():\n                continue\n            if j.state == JobState.RUNNING:\n                self.pools.release(j.pool, j.slots)", "        targets = [job_id]\n        cancelled: list[str] = []\n        for tid in targets:\n            j = self.jobs.get(tid)\n            if j is None or j.is_terminal():\n                continue"),
            ),
        ),
        HardTaskSpec(
            task_id="dag_14_recompute_priority_after_done",
            kind="compound_bug",
            category="priority_scheduling",
            title="effective_priority never resets when recomputing and ignores higher-priority dependents",
            description=(
                "Priority inheritance in `dagsched/executor.py` uses `>` instead of `<` (inheriting WORSE priority "
                "instead of higher/smaller numeric priority) and fails to initialize `effective_priority` from `priority`.\n\n"
                "Fix `_recompute_effective_priorities` in `dagsched/executor.py`."
            ),
            mutations=(
                ("dagsched/executor.py", "                    if j.priority < anc.effective_priority:\n                        anc.effective_priority = j.priority", "                    if j.priority > anc.effective_priority:\n                        anc.effective_priority = j.priority"),
            ),
        ),
        HardTaskSpec(
            task_id="dag_15_cron_range_and_list_parser",
            kind="feature_impl",
            category="cron_parsing",
            title="Implement full 5-field cron field parser supporting ranges, lists, and steps",
            description=(
                "Implement `_parse_field(token, lo, hi, name)` in `dagsched/cron.py` supporting:\n"
                "1. Comma-separated lists (`1,3,5`), wildcards (`*`), ranges (`9-17`), and `/step` modifiers (`*/15`, `1-10/2`, `5/10`).\n"
                "2. Bounds validation (`lo <= v <= hi`, `start <= end`, `step > 0`), raising `ValueError` on invalid input."
            ),
            mutations=(
                ("dagsched/cron.py", "        if base == \"*\":\n            start, end = lo, hi\n        elif \"-\" in base:\n            a_s, b_s = base.split(\"-\", 1)\n            if not a_s.isdigit() or not b_s.isdigit():\n                raise ValueError(f\"Invalid range in {name}: {part!r}\")\n            start, end = int(a_s), int(b_s)\n            if start > end or start < lo or end > hi:\n                raise ValueError(f\"Out-of-bounds range in {name}: {part!r}\")\n        else:\n            if not base.isdigit():\n                raise ValueError(f\"Invalid value in {name}: {part!r}\")\n            v = int(base)\n            if v < lo or v > hi:\n                raise ValueError(f\"Out-of-bounds value in {name}: {v}\")\n            start = v\n            end = hi if \"/\" in part else v", "        if base == \"*\":\n            start, end = lo, hi\n        else:\n            start = end = int(base)"),
            ),
        ),
        HardTaskSpec(
            task_id="dag_16_cycle_dfs_order_and_atomicity",
            kind="compound_bug",
            category="dag_cycles",
            title="CycleError omits closing node from cycle_path and leaves cyclic node registered in scheduler",
            description=(
                "Two cycle-reporting defects across `dagsched/graph.py` and `dagsched/executor.py`:\n"
                "1. `DAGGraph.add_node` omits the closing node from `CycleError.cycle_path` (returning `[a, b, c]` instead of `[z, y, x, z]`).\n"
                "2. `DAGScheduler.submit` inserts `job_id` into `self.jobs` BEFORE validating cycles in `self.graph.add_node`, "
                "leaving the rejected job dangling in `self.jobs`.\n\n"
                "Fix cycle-path formatting and submission atomicity."
            ),
            mutations=(
                ("dagsched/graph.py", "            if path is not None:\n                raise CycleError([job_id] + path)", "            if path is not None:\n                raise CycleError(path)"),
                ("dagsched/executor.py", "        deps = tuple(depends_on)\n        self.graph.add_node(job_id, deps)\n        self._seq += 1", "        deps = tuple(depends_on)\n        self._seq += 1\n        self.jobs[job_id] = Job(job_id=job_id, fn=fn)\n        self.graph.add_node(job_id, deps)"),
            ),
        ),
        HardTaskSpec(
            task_id="dag_17_delayed_job_clock_check",
            kind="compound_bug",
            category="scheduling_clock",
            title="Delayed jobs execute prematurely before run_at and advance() forgets to run due jobs",
            description=(
                "Clock-driven scheduling in `dagsched/executor.py` is broken:\n"
                "1. `start_ready_jobs` ignores `j.run_at <= self.now`, immediately running delayed/retry jobs.\n"
                "2. `advance(delta)` updates `self.now` without calling `self.step()` to trigger newly due/expired jobs.\n\n"
                "Fix delay filtering and clock advancement in `dagsched/executor.py`."
            ),
            mutations=(
                ("dagsched/executor.py", "            if j.state == JobState.PENDING and j.run_at <= self.now and self._deps_done(j)", "            if j.state == JobState.PENDING and self._deps_done(j)"),
                ("dagsched/executor.py", "        self.now += delta\n        return self.step()", "        self.now += delta\n        return []"),
            ),
        ),
        HardTaskSpec(
            task_id="dag_18_deadline_boundary_and_retry_reset",
            kind="compound_bug",
            category="deadlines",
            title="Jobs missing deadlines stay PENDING and retry failures clear error before cascade",
            description=(
                "In `dagsched/executor.py`:\n"
                "1. `_expire_deadlines` cancels jobs only when `self.now >= deadline + 100` instead of `self.now > deadline`.\n"
                "2. When `retry_backoff` would exceed `job.deadline`, the job transitions to `PENDING` instead of `FAILED` + cascading cancellation to dependents.\n\n"
                "Fix deadline boundary checks across `dagsched/executor.py`."
            ),
            mutations=(
                ("dagsched/executor.py", "            if not j.is_terminal() and j.deadline is not None and self.now > j.deadline:", "            if not j.is_terminal() and j.deadline is not None and self.now > j.deadline + 100:"),
                ("dagsched/executor.py", "                if job.deadline is not None and next_t > job.deadline:", "                if False:"),
            ),
        ),
    ),
)
