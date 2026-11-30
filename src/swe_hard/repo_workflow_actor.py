"""Held-Out Hard SWE Repo 4: `hard_workflow_actor` — Durable Saga Orchestrator & Partitioned Event Broker.

7 interconnected source modules (~750 LOC) + passing `tests/test_smoke.py` + 10 genuinely hard
multi-file tasks (5 compound cross-module bugs + 5 multi-file feature specs).
"""

from __future__ import annotations

from swe_hard.schema import HardRepoBlueprint, HardTaskSpec

_FILES: dict[str, str] = {
    "flownet/__init__.py": (
        "from .messages import Event, Delivery, VectorClock\n"
        "from .routing import topic_matches, partition_for_key\n"
        "from .store import Deduplicator, PartitionLog, OffsetStore\n"
        "from .broker import EventBroker\n"
        "from .saga import SagaStep, SagaStatus, SagaInstance, SagaOrchestrator\n"
        "from .cluster import CausalDeliveryBuffer, FlowCluster\n\n"
        "__all__ = [\n"
        "    'Event', 'Delivery', 'VectorClock', 'topic_matches', 'partition_for_key',\n"
        "    'Deduplicator', 'PartitionLog', 'OffsetStore', 'EventBroker',\n"
        "    'SagaStep', 'SagaStatus', 'SagaInstance', 'SagaOrchestrator',\n"
        "    'CausalDeliveryBuffer', 'FlowCluster',\n"
        "]\n"
    ),
    "flownet/messages.py": '''from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any


@dataclass
class VectorClock:
    """Logical vector clock supporting causal partial ordering across nodes."""

    clocks: dict[str, int] = field(default_factory=dict)

    def copy(self) -> VectorClock:
        return VectorClock(dict(self.clocks))

    def increment(self, node: str) -> VectorClock:
        self.clocks[node] = self.clocks.get(node, 0) + 1
        return self

    def merge(self, other: VectorClock) -> VectorClock:
        for k, v in other.clocks.items():
            if v > self.clocks.get(k, 0):
                self.clocks[k] = v
        return self

    def happens_before(self, other: VectorClock) -> bool:
        """Return True iff self <= other for all keys AND strictly < for at least one key."""
        all_keys = set(self.clocks.keys()) | set(other.clocks.keys())
        strictly_less = False
        for k in all_keys:
            a = self.clocks.get(k, 0)
            b = other.clocks.get(k, 0)
            if a > b:
                return False
            if a < b:
                strictly_less = True
        return strictly_less

    def is_concurrent(self, other: VectorClock) -> bool:
        if self.clocks == other.clocks:
            return False
        # Normalize zero entries for equality check
        all_keys = set(self.clocks.keys()) | set(other.clocks.keys())
        if all(self.clocks.get(k, 0) == other.clocks.get(k, 0) for k in all_keys):
            return False
        return (not self.happens_before(other)) and (not other.happens_before(self))


@dataclass
class Event:
    event_id: str
    topic: str
    payload: Any
    key: str | None = None
    headers: dict[str, Any] = field(default_factory=dict)
    timestamp: float = 0.0
    vector_clock: VectorClock | None = None
    sender: str | None = None


@dataclass
class Delivery:
    delivery_id: str
    group: str
    consumer_id: str
    partition: int
    offset: int
    event: Event
    attempt: int
    visible_after: float
''',
    "flownet/routing.py": '''from __future__ import annotations
from functools import lru_cache
import hashlib


def topic_matches(pattern: str, topic: str) -> bool:
    """Match dot-separated topic against AMQP/MQTT wildcards:
      - '*' matches exactly ONE non-empty segment
      - '#' matches ZERO or MORE segments (at start, middle, or end)
    """
    if not pattern or not topic:
        return False
    p_parts = pattern.split(".")
    t_parts = topic.split(".")
    if any(seg == "" for seg in t_parts):
        return False

    @lru_cache(maxsize=None)
    def dp(pi: int, ti: int) -> bool:
        if pi == len(p_parts) and ti == len(t_parts):
            return True
        if pi == len(p_parts):
            return False
        p = p_parts[pi]
        if p == "#":
            # '#' matches 0 segments OR consumes 1 segment and stays on '#'
            return dp(pi + 1, ti) or (ti < len(t_parts) and dp(pi, ti + 1))
        if ti == len(t_parts):
            return False
        if p == "*" or p == t_parts[ti]:
            return dp(pi + 1, ti + 1)
        return False

    return dp(0, 0)


def partition_for_key(key: str | None, num_partitions: int, fallback_seq: int = 0) -> int:
    """Deterministically map a non-empty key to `[0, num_partitions)`, or round-robin on None."""
    if num_partitions <= 0:
        raise ValueError("num_partitions must be positive")
    if key is None:
        return fallback_seq % num_partitions
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    val = int.from_bytes(digest[:4], "big")
    return val % num_partitions
''',
    "flownet/store.py": '''from __future__ import annotations
from collections import OrderedDict
from .messages import Event


class Deduplicator:
    """Bounded FIFO/LRU TTL deduplication store for event_id idempotency."""

    def __init__(self, *, ttl: float = 60.0, max_entries: int = 1000) -> None:
        if ttl <= 0:
            raise ValueError("ttl must be positive")
        if max_entries <= 0:
            raise ValueError("max_entries must be positive")
        self.ttl = float(ttl)
        self.max_entries = int(max_entries)
        self._seen: OrderedDict[str, float] = OrderedDict()

    def _evict_expired(self, now: float) -> None:
        expired = [eid for eid, exp in self._seen.items() if now >= exp]
        for eid in expired:
            del self._seen[eid]

    def check_and_record(self, event_id: str, now: float) -> bool:
        """Return True if `event_id` is NEW (and record it); False if duplicate within TTL."""
        self._evict_expired(now)
        if event_id in self._seen:
            return False
        while len(self._seen) >= self.max_entries:
            self._seen.popitem(last=False)  # Evict oldest entry
        self._seen[event_id] = now + self.ttl
        return True

    def clear(self) -> None:
        self._seen.clear()


class PartitionLog:
    """Append-only partitioned event log assigning monotonic offsets per partition."""

    def __init__(self, num_partitions: int = 4) -> None:
        self.num_partitions = num_partitions
        self._logs: list[list[Event]] = [[] for _ in range(num_partitions)]

    def append(self, partition: int, event: Event) -> int:
        log = self._logs[partition]
        offset = len(log)
        log.append(event)
        return offset

    def read(self, partition: int, offset: int) -> Event | None:
        log = self._logs[partition]
        if 0 <= offset < len(log):
            return log[offset]
        return None

    def length(self, partition: int) -> int:
        return len(self._logs[partition])


class OffsetStore:
    """Tracks committed next-read offsets per (group, partition)."""

    def __init__(self) -> None:
        self._offsets: dict[tuple[str, int], int] = {}

    def get(self, group: str, partition: int) -> int:
        return self._offsets.get((group, partition), 0)

    def set(self, group: str, partition: int, offset: int) -> None:
        if offset < 0:
            raise ValueError("offset must be non-negative")
        self._offsets[(group, partition)] = offset
''',
    "flownet/broker.py": '''from __future__ import annotations
from collections import deque
from dataclasses import dataclass, field
from typing import Any
from .messages import Delivery, Event
from .routing import partition_for_key, topic_matches
from .store import Deduplicator, OffsetStore, PartitionLog


@dataclass
class _QueueItem:
    partition: int
    offset: int
    event: Event
    attempts: int = 0
    ready_at: float = 0.0


@dataclass
class _GroupState:
    name: str
    patterns: list[str] = field(default_factory=list)
    consumers: list[str] = field(default_factory=list)
    partition_owner: dict[int, str] = field(default_factory=dict)
    queues: dict[int, deque[_QueueItem]] = field(default_factory=dict)
    inflight: dict[str, tuple[_QueueItem, Delivery]] = field(default_factory=dict)
    dlq: list[tuple[Event, str, int]] = field(default_factory=list)


class EventBroker:
    """Partitioned pub/sub broker with topic wildcards, consumer groups, visibility timeouts, dedup, and DLQ."""

    def __init__(
        self,
        *,
        num_partitions: int = 4,
        visibility_timeout: float = 10.0,
        max_attempts: int = 3,
        dedup_ttl: float = 60.0,
        dedup_max_entries: int = 1000,
    ) -> None:
        self.num_partitions = num_partitions
        self.visibility_timeout = float(visibility_timeout)
        self.max_attempts = int(max_attempts)
        self.now: float = 0.0
        self.log = PartitionLog(num_partitions=num_partitions)
        self.offsets = OffsetStore()
        self.dedup = Deduplicator(ttl=dedup_ttl, max_entries=dedup_max_entries)
        self._groups: dict[str, _GroupState] = {}
        self._pub_seq = 0
        self._deliv_seq = 0

    def advance_clock(self, delta: float) -> float:
        if delta < 0:
            raise ValueError("Cannot move broker clock backwards")
        self.now += delta
        self._reclaim_expired_inflight()
        return self.now

    def subscribe(self, group: str, pattern: str, consumer_id: str) -> None:
        gs = self._groups.get(group)
        if gs is None:
            gs = _GroupState(name=group)
            for p in range(self.num_partitions):
                gs.queues[p] = deque()
            self._groups[group] = gs
        if pattern not in gs.patterns:
            gs.patterns.append(pattern)
        if consumer_id not in gs.consumers:
            gs.consumers.append(consumer_id)
            self.rebalance(group)

    def remove_consumer(self, group: str, consumer_id: str) -> None:
        gs = self._groups.get(group)
        if gs is None or consumer_id not in gs.consumers:
            return
        # Re-queue any in-flight unacked messages belonging to removed consumer
        for did, (item, deliv) in list(gs.inflight.items()):
            if deliv.consumer_id == consumer_id:
                del gs.inflight[did]
                item.ready_at = self.now
                gs.queues[item.partition].appendleft(item)
        gs.consumers.remove(consumer_id)
        self.rebalance(group)

    def rebalance(self, group: str) -> dict[int, str]:
        """Deterministically assign all partitions across active consumers in `group`."""
        gs = self._groups[group]
        gs.partition_owner.clear()
        if not gs.consumers:
            return {}
        ordered = sorted(gs.consumers)
        for p in range(self.num_partitions):
            gs.partition_owner[p] = ordered[p % len(ordered)]
        # Re-queue any inflight messages whose partition moved to a different consumer
        for did, (item, deliv) in list(gs.inflight.items()):
            new_owner = gs.partition_owner.get(item.partition)
            if new_owner != deliv.consumer_id:
                del gs.inflight[did]
                item.ready_at = self.now
                gs.queues[item.partition].appendleft(item)
        return dict(gs.partition_owner)

    def publish(self, event: Event, *, bypass_dedup: bool = False) -> bool:
        """Publish event to log and fan out to all matching consumer groups."""
        if not bypass_dedup and not self.dedup.check_and_record(event.event_id, self.now):
            return False
        self._pub_seq += 1
        part = partition_for_key(event.key, self.num_partitions, self._pub_seq - 1)
        offset = self.log.append(part, event)

        for gs in self._groups.values():
            if any(topic_matches(pat, event.topic) for pat in gs.patterns):
                gs.queues[part].append(_QueueItem(partition=part, offset=offset, event=event, attempts=0, ready_at=self.now))
        return True

    def _reclaim_expired_inflight(self) -> None:
        for gs in self._groups.values():
            for did, (item, deliv) in list(gs.inflight.items()):
                if self.now >= deliv.visible_after:
                    del gs.inflight[did]
                    if item.attempts >= self.max_attempts:
                        gs.dlq.append((item.event, "visibility_timeout_exceeded", item.attempts))
                    else:
                        item.ready_at = self.now
                        gs.queues[item.partition].appendleft(item)

    def poll(self, group: str, consumer_id: str) -> Delivery | None:
        """Poll the next visible message from partitions owned by `consumer_id` in `group`."""
        self._reclaim_expired_inflight()
        gs = self._groups.get(group)
        if gs is None:
            return None
        owned_parts = [p for p, owner in sorted(gs.partition_owner.items()) if owner == consumer_id]
        for p in owned_parts:
            q = gs.queues[p]
            for idx in range(len(q)):
                item = q[idx]
                if item.ready_at <= self.now:
                    del q[idx]
                    item.attempts += 1
                    self._deliv_seq += 1
                    did = f"deliv-{self._deliv_seq}"
                    deliv = Delivery(
                        delivery_id=did,
                        group=group,
                        consumer_id=consumer_id,
                        partition=item.partition,
                        offset=item.offset,
                        event=item.event,
                        attempt=item.attempts,
                        visible_after=self.now + self.visibility_timeout,
                    )
                    gs.inflight[did] = (item, deliv)
                    return deliv
        return None

    def ack(self, group: str, delivery_id: str) -> bool:
        """Acknowledge an active in-flight delivery; returns False if expired/unknown."""
        self._reclaim_expired_inflight()
        gs = self._groups.get(group)
        if gs is None or delivery_id not in gs.inflight:
            return False
        item, _deliv = gs.inflight.pop(delivery_id)
        cur_off = self.offsets.get(group, item.partition)
        if item.offset + 1 > cur_off:
            self.offsets.set(group, item.partition, item.offset + 1)
        return True

    def nack(self, group: str, delivery_id: str, *, reason: str = "nack", delay: float = 0.0) -> bool:
        """Reject delivery: send to DLQ if attempts >= max_attempts, else requeue after delay."""
        self._reclaim_expired_inflight()
        gs = self._groups.get(group)
        if gs is None or delivery_id not in gs.inflight:
            return False
        item, _deliv = gs.inflight.pop(delivery_id)
        if item.attempts >= self.max_attempts:
            gs.dlq.append((item.event, reason, item.attempts))
        else:
            item.ready_at = self.now + max(0.0, delay)
            gs.queues[item.partition].append(item)
        return True

    def seek(self, group: str, partition: int, offset: int) -> int:
        """Seek a group's partition back/forward to `offset`, re-enqueuing matching events from log."""
        gs = self._groups[group]
        self.offsets.set(group, partition, offset)
        # Drop queued and inflight items for this group/partition before re-populating
        gs.queues[partition].clear()
        for did, (item, _) in list(gs.inflight.items()):
            if item.partition == partition:
                del gs.inflight[did]
        enqueued = 0
        total = self.log.length(partition)
        for off in range(offset, total):
            ev = self.log.read(partition, off)
            if ev is not None and any(topic_matches(pat, ev.topic) for pat in gs.patterns):
                gs.queues[partition].append(_QueueItem(partition=partition, offset=off, event=ev, attempts=0, ready_at=self.now))
                enqueued += 1
        return enqueued

    def dlq_items(self, group: str) -> list[tuple[Event, str, int]]:
        gs = self._groups.get(group)
        return list(gs.dlq) if gs else []

    def replay_dlq(self, group: str, *, max_count: int | None = None) -> int:
        """Move up to `max_count` items from `group`'s DLQ back into active queues with audit headers."""
        gs = self._groups.get(group)
        if gs is None or not gs.dlq:
            return 0
        count = len(gs.dlq) if max_count is None else min(len(gs.dlq), max_count)
        replayed = 0
        for _ in range(count):
            orig_ev, reason, attempts = gs.dlq.pop(0)
            new_headers = dict(orig_ev.headers)
            new_headers["x-dlq-reason"] = reason
            new_headers["x-dlq-attempts"] = attempts
            new_headers["x-replayed-from-dlq"] = True
            new_ev = Event(
                event_id=orig_ev.event_id,
                topic=orig_ev.topic,
                payload=orig_ev.payload,
                key=orig_ev.key,
                headers=new_headers,
                timestamp=self.now,
                vector_clock=orig_ev.vector_clock.copy() if orig_ev.vector_clock else None,
                sender=orig_ev.sender,
            )
            part = partition_for_key(new_ev.key, self.num_partitions, self._pub_seq)
            offset = self.log.append(part, new_ev)
            gs.queues[part].append(_QueueItem(partition=part, offset=offset, event=new_ev, attempts=0, ready_at=self.now))
            replayed += 1
        return replayed
''',
    "flownet/saga.py": '''from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable


class SagaStatus(str, Enum):
    RUNNING = "running"
    WAITING_RETRY = "waiting_retry"
    COMPLETED = "completed"
    COMPENSATING = "compensating"
    COMPENSATED = "compensated"
    COMPENSATION_FAILED = "compensation_failed"


@dataclass(frozen=True)
class SagaStep:
    name: str
    action: Callable[[dict[str, Any]], Any]
    compensate: Callable[[dict[str, Any]], Any] | None = None
    max_retries: int = 0
    retry_backoff: float = 1.0
    comp_max_retries: int = 0


@dataclass
class SagaInstance:
    saga_id: str
    steps: list[SagaStep]
    context: dict[str, Any] = field(default_factory=dict)
    status: SagaStatus = SagaStatus.RUNNING
    completed_steps: list[str] = field(default_factory=list)
    compensated_steps: list[str] = field(default_factory=list)
    current_index: int = 0
    step_attempts: dict[str, int] = field(default_factory=dict)
    comp_attempts: dict[str, int] = field(default_factory=dict)
    next_retry_at: float | None = None
    deadline: float | None = None
    error: str | None = None


class SagaOrchestrator:
    """Crash-recoverable Saga orchestrator with reverse compensation, retry backoff, and deadlines."""

    def __init__(self, *, start_time: float = 0.0) -> None:
        self.now: float = float(start_time)
        self.instances: dict[str, SagaInstance] = {}

    def advance_clock(self, delta: float) -> float:
        if delta < 0:
            raise ValueError("Cannot move saga clock backwards")
        self.now += delta
        return self.now

    def start(
        self,
        saga_id: str,
        steps: list[SagaStep],
        *,
        initial_context: dict[str, Any] | None = None,
        deadline: float | None = None,
    ) -> SagaInstance:
        if saga_id in self.instances:
            raise ValueError(f"Duplicate saga_id: {saga_id}")
        inst = SagaInstance(
            saga_id=saga_id,
            steps=list(steps),
            context=dict(initial_context or {}),
            deadline=deadline,
        )
        self.instances[saga_id] = inst
        return self._drive(inst)

    def resume(self, saga_id: str) -> SagaInstance:
        """Resume a saga waiting on retry backoff or paused after a compensation failure."""
        if saga_id not in self.instances:
            raise KeyError(f"Unknown saga_id: {saga_id}")
        inst = self.instances[saga_id]
        if inst.status in (SagaStatus.COMPLETED, SagaStatus.COMPENSATED):
            return inst
        if inst.status == SagaStatus.WAITING_RETRY:
            if inst.next_retry_at is not None and self.now < inst.next_retry_at:
                return inst
            inst.status = SagaStatus.RUNNING
            inst.next_retry_at = None
        elif inst.status == SagaStatus.COMPENSATION_FAILED:
            inst.status = SagaStatus.COMPENSATING
        return self._drive(inst)

    def _drive(self, inst: SagaInstance) -> SagaInstance:
        if inst.status == SagaStatus.COMPENSATING:
            return self._run_compensations(inst)

        while inst.current_index < len(inst.steps):
            if inst.deadline is not None and self.now > inst.deadline:
                inst.error = "Saga deadline exceeded"
                inst.status = SagaStatus.COMPENSATING
                return self._run_compensations(inst)

            step = inst.steps[inst.current_index]
            if step.name in inst.completed_steps:
                inst.current_index += 1
                continue

            attempt = inst.step_attempts.get(step.name, 0) + 1
            inst.step_attempts[step.name] = attempt
            try:
                res = step.action(inst.context)
                if isinstance(res, dict):
                    inst.context.update(res)
                elif res is not None:
                    inst.context[step.name] = res
                inst.completed_steps.append(step.name)
                inst.current_index += 1
            except Exception as exc:
                inst.error = str(exc)
                if attempt <= step.max_retries:
                    delay = step.retry_backoff * (2 ** (attempt - 1))
                    retry_at = self.now + delay
                    if inst.deadline is not None and retry_at > inst.deadline:
                        inst.error = f"Retry would exceed deadline: {exc}"
                        inst.status = SagaStatus.COMPENSATING
                        return self._run_compensations(inst)
                    inst.next_retry_at = retry_at
                    inst.status = SagaStatus.WAITING_RETRY
                    return inst
                inst.status = SagaStatus.COMPENSATING
                return self._run_compensations(inst)

        inst.status = SagaStatus.COMPLETED
        inst.error = None
        return inst

    def _run_compensations(self, inst: SagaInstance) -> SagaInstance:
        step_by_name = {s.name: s for s in inst.steps}
        # Strict reverse order of COMPLETED steps only, skipping already-compensated steps!
        for sname in reversed(inst.completed_steps):
            if sname in inst.compensated_steps:
                continue
            step = step_by_name[sname]
            if step.compensate is None:
                inst.compensated_steps.append(sname)
                continue
            max_tries = step.comp_max_retries + 1
            succeeded = False
            while inst.comp_attempts.get(sname, 0) < max_tries:
                inst.comp_attempts[sname] = inst.comp_attempts.get(sname, 0) + 1
                try:
                    step.compensate(inst.context)
                    succeeded = True
                    break
                except Exception as exc:
                    inst.error = f"Compensation {sname} failed: {exc}"
            if not succeeded:
                inst.status = SagaStatus.COMPENSATION_FAILED
                return inst
            inst.compensated_steps.append(sname)

        inst.status = SagaStatus.COMPENSATED
        return inst
''',
    "flownet/cluster.py": '''from __future__ import annotations
from .broker import EventBroker
from .messages import Event, VectorClock
from .saga import SagaOrchestrator


class CausalDeliveryBuffer:
    """Delivers events only once all causally preceding events have been delivered."""

    def __init__(self) -> None:
        self.delivered_clock = VectorClock()
        self.pending: list[Event] = []
        self.delivered: list[Event] = []

    def _is_causally_ready(self, ev: Event) -> bool:
        if ev.vector_clock is None or ev.sender is None:
            return True
        vc = ev.vector_clock.clocks
        sender = ev.sender
        # Standard Birman-Schiper-Stephenson causal delivery condition:
        # 1) vc[sender] == local[sender] + 1
        # 2) For all other nodes k != sender: vc[k] <= local[k]
        if vc.get(sender, 0) != self.delivered_clock.clocks.get(sender, 0) + 1:
            return False
        for k, v in vc.items():
            if k != sender and v > self.delivered_clock.clocks.get(k, 0):
                return False
        return True

    def receive(self, ev: Event) -> list[Event]:
        """Accept an incoming event and return all newly causally-deliverable events in order."""
        self.pending.append(ev)
        newly_delivered: list[Event] = []
        progressed = True
        while progressed:
            progressed = False
            for idx, cand in enumerate(list(self.pending)):
                if self._is_causally_ready(cand):
                    self.pending.pop(idx)
                    if cand.vector_clock is not None:
                        self.delivered_clock.merge(cand.vector_clock)
                    self.delivered.append(cand)
                    newly_delivered.append(cand)
                    progressed = True
                    break
        return newly_delivered


class FlowCluster:
    """Unified simulation harness synchronizing clock across EventBroker and SagaOrchestrator."""

    def __init__(
        self,
        *,
        num_partitions: int = 4,
        visibility_timeout: float = 10.0,
        max_attempts: int = 3,
        dedup_ttl: float = 60.0,
        dedup_max_entries: int = 1000,
    ) -> None:
        self.broker = EventBroker(
            num_partitions=num_partitions,
            visibility_timeout=visibility_timeout,
            max_attempts=max_attempts,
            dedup_ttl=dedup_ttl,
            dedup_max_entries=dedup_max_entries,
        )
        self.sagas = SagaOrchestrator(start_time=0.0)
        self.causal = CausalDeliveryBuffer()

    def advance(self, delta: float) -> float:
        self.broker.advance_clock(delta)
        return self.sagas.advance_clock(delta)
''',
    "tests/test_smoke.py": '''from flownet import Event, FlowCluster, SagaStatus, SagaStep


def test_smoke_pubsub_and_happy_saga():
    cl = FlowCluster(num_partitions=2)
    cl.broker.subscribe("g1", "orders.created", "c1")
    assert cl.broker.publish(Event("e1", "orders.created", {"amt": 50}, key="u1")) is True
    d = cl.broker.poll("g1", "c1")
    assert d is not None and d.event.payload == {"amt": 50}
    assert cl.broker.ack("g1", d.delivery_id) is True

    inst = cl.sagas.start(
        "s1",
        [
            SagaStep("reserve", lambda ctx: {"res_id": "r1"}),
            SagaStep("charge", lambda ctx: {"paid": ctx["res_id"]}),
        ],
    )
    assert inst.status == SagaStatus.COMPLETED
    assert inst.context == {"res_id": "r1", "paid": "r1"}
''',
}

_HIDDEN_TESTS: dict[str, str] = {
    "tests/test_hidden.py": '''import pytest
from flownet import (
    CausalDeliveryBuffer,
    Deduplicator,
    Event,
    EventBroker,
    FlowCluster,
    SagaOrchestrator,
    SagaStatus,
    SagaStep,
    VectorClock,
    topic_matches,
)


def test_wildcard_topic_matching_and_multi_group_fanout():
    assert topic_matches("orders.#", "orders") is True
    assert topic_matches("orders.#", "orders.us.paid") is True
    assert topic_matches("a.#.b", "a.b") is True
    assert topic_matches("a.#.b", "a.x.y.b") is True
    assert topic_matches("#", "a.b.c") is True
    assert topic_matches("orders.*", "orders.created") is True
    assert topic_matches("orders.*", "orders") is False
    assert topic_matches("orders.*", "orders.us.created") is False
    assert topic_matches("orders.*", "orders.") is False

    b = EventBroker(num_partitions=2)
    b.subscribe("billing", "orders.#", "b1")
    b.subscribe("audit", "#.created", "a1")
    b.publish(Event("ev1", "orders.created", {"x": 1}, key="k"))
    d1 = b.poll("billing", "b1")
    d2 = b.poll("audit", "a1")
    assert d1 is not None and d2 is not None
    assert d1.event.event_id == "ev1" and d2.event.event_id == "ev1"


def test_saga_reverse_compensation_and_context():
    orch = SagaOrchestrator()
    log = []

    def step1(ctx):
        log.append("do_1")
        return {"tx1": "T1"}

    def comp1(ctx):
        log.append(f"undo_1:{ctx['tx1']}:{ctx['tx2']}")

    def step2(ctx):
        log.append("do_2")
        return {"tx2": "T2"}

    def comp2(ctx):
        log.append(f"undo_2:{ctx['tx2']}")

    def step3(ctx):
        log.append("do_3")
        raise RuntimeError("inventory_empty")

    def comp3(ctx):
        log.append("undo_3_SHOULD_NOT_RUN")

    inst = orch.start(
        "order-1",
        [
            SagaStep("s1", step1, comp1),
            SagaStep("s2", step2, comp2),
            SagaStep("s3", step3, comp3),
        ],
    )
    assert inst.status == SagaStatus.COMPENSATED
    assert log == ["do_1", "do_2", "do_3", "undo_2:T2", "undo_1:T1:T2"]
    assert inst.completed_steps == ["s1", "s2"]
    assert inst.compensated_steps == ["s2", "s1"]


def test_saga_crash_resume_idempotency_and_comp_retries():
    orch = SagaOrchestrator()
    calls = []
    comp1_fails = {"left": 2}

    def s1(ctx):
        calls.append("s1")
        return {"v1": 1}

    def c1(ctx):
        calls.append("c1")
        if comp1_fails["left"] > 0:
            comp1_fails["left"] -= 1
            raise RuntimeError("transient_comp_err")

    def s2(ctx):
        calls.append("s2")
        return {"v2": 2}

    def c2(ctx):
        calls.append("c2")

    def s3(ctx):
        calls.append("s3")
        raise RuntimeError("boom")

    inst = orch.start(
        "crash-1",
        [
            SagaStep("s1", s1, c1, comp_max_retries=0),
            SagaStep("s2", s2, c2),
            SagaStep("s3", s3, None),
        ],
    )
    # c2 succeeded once, c1 failed on attempt 1 -> COMPENSATION_FAILED
    assert inst.status == SagaStatus.COMPENSATION_FAILED
    assert inst.compensated_steps == ["s2"]
    # Resume after fixing/retrying: MUST NOT re-run s1, s2, or c2!
    # Give c1 another retry budget via new resume calls (first fails, second succeeds)
    inst.comp_attempts["s1"] = 0
    inst2 = orch.resume("crash-1")
    assert inst2.status == SagaStatus.COMPENSATION_FAILED
    inst.comp_attempts["s1"] = 0
    inst3 = orch.resume("crash-1")
    assert inst3.status == SagaStatus.COMPENSATED
    assert calls == ["s1", "s2", "s3", "c2", "c1", "c1", "c1"]


def test_visibility_timeout_dlq_and_late_ack():
    b = EventBroker(num_partitions=1, visibility_timeout=5.0, max_attempts=2)
    b.subscribe("g", "jobs.*", "w1")
    b.publish(Event("j1", "jobs.run", 42, key="k"))

    d1 = b.poll("g", "w1")
    assert d1 is not None and d1.attempt == 1
    assert b.poll("g", "w1") is None  # invisible while in-flight

    b.advance_clock(5.0)
    # Late ack for expired delivery d1 MUST return False and NOT kill redelivered message!
    assert b.ack("g", d1.delivery_id) is False

    d2 = b.poll("g", "w1")
    assert d2 is not None and d2.attempt == 2 and d2.delivery_id != d1.delivery_id
    # Advance past timeout again -> attempt 2 exhausted -> moves to DLQ!
    b.advance_clock(5.0)
    assert b.poll("g", "w1") is None
    assert len(b.dlq_items("g")) == 1
    assert b.dlq_items("g")[0][0].event_id == "j1"


def test_deduplicator_window_expiry_and_eviction():
    dedup = Deduplicator(ttl=10.0, max_entries=2)
    assert dedup.check_and_record("e1", 0.0) is True
    assert dedup.check_and_record("e1", 5.0) is False
    assert dedup.check_and_record("e2", 5.0) is True
    # Bounded capacity=2: inserting e3 evicts OLDEST (e1), keeping e2!
    assert dedup.check_and_record("e3", 6.0) is True
    assert dedup.check_and_record("e2", 7.0) is False
    assert dedup.check_and_record("e1", 7.0) is True
    # After TTL expires (now=17.0), e3 is expired and reusable
    assert dedup.check_and_record("e3", 17.0) is True


def test_consumer_group_rebalance_and_seek():
    b = EventBroker(num_partitions=4)
    b.subscribe("g", "t.*", "c1")
    b.subscribe("g", "t.*", "c2")
    for i in range(6):
        b.publish(Event(f"m{i}", "t.ev", i, key=f"k{i}"))

    # Poll one message on c2 without acking, then remove c2 -> must requeue onto c1!
    d_c2 = None
    for _ in range(10):
        cand = b.poll("g", "c2")
        if cand is not None:
            d_c2 = cand
            break
    assert d_c2 is not None
    unacked_id = d_c2.event.event_id
    b.remove_consumer("g", "c2")

    seen = []
    while True:
        d = b.poll("g", "c1")
        if d is None:
            break
        seen.append(d.event.event_id)
        b.ack("g", d.delivery_id)
    assert unacked_id in seen and len(seen) == 6

    # Seek partition 0 back to offset 0 replays ONLY partition 0 events!
    p0_len = b.log.length(0)
    replayed = b.seek("g", 0, 0)
    assert replayed == p0_len


def test_vector_clock_and_causal_delivery_buffer():
    vc1 = VectorClock({"A": 1})
    vc2 = VectorClock({"A": 1, "B": 1})
    vc3 = VectorClock({"A": 2, "B": 0})
    assert vc1.happens_before(vc2) is True
    assert vc2.happens_before(vc1) is False
    assert vc2.is_concurrent(vc3) is True
    assert vc1.is_concurrent(VectorClock({"A": 1, "B": 0})) is False

    buf = CausalDeliveryBuffer()
    e1 = Event("e1", "chat", "hello", sender="A", vector_clock=VectorClock({"A": 1}))
    e2 = Event("e2", "chat", "reply", sender="B", vector_clock=VectorClock({"A": 1, "B": 1}))
    e3 = Event("e3", "chat", "ack", sender="A", vector_clock=VectorClock({"A": 2, "B": 1}))

    # Deliver out of order: e3, then e2, then e1 -> nothing delivered until e1 arrives, then all 3 in causal order!
    assert buf.receive(e3) == []
    assert buf.receive(e2) == []
    out = buf.receive(e1)
    assert [e.event_id for e in out] == ["e1", "e2", "e3"]


def test_partitioned_key_ordering_and_independent_groups():
    b = EventBroker(num_partitions=4)
    b.subscribe("g1", "events.*", "c1")
    b.subscribe("g1", "events.*", "c2")
    b.subscribe("g2", "events.*", "g2_c1")

    for i in range(5):
        b.publish(Event(f"k-{i}", "events.u", i, key="user-42"))

    # All 5 events for key="user-42" MUST go to the SAME single consumer in g1 in FIFO order!
    c1_vals, c2_vals = [], []
    while True:
        d = b.poll("g1", "c1")
        if d is None:
            break
        c1_vals.append(d.event.payload)
        b.ack("g1", d.delivery_id)
    while True:
        d = b.poll("g1", "c2")
        if d is None:
            break
        c2_vals.append(d.event.payload)
        b.ack("g1", d.delivery_id)
    assert (c1_vals == [0, 1, 2, 3, 4] and c2_vals == []) or (c2_vals == [0, 1, 2, 3, 4] and c1_vals == [])

    # Independent group g2 ALSO receives all 5 events!
    g2_vals = []
    while True:
        d = b.poll("g2", "g2_c1")
        if d is None:
            break
        g2_vals.append(d.event.payload)
        b.ack("g2", d.delivery_id)
    assert g2_vals == [0, 1, 2, 3, 4]


def test_saga_retry_exponential_backoff_and_deadline():
    orch = SagaOrchestrator(start_time=0.0)
    tries = {"n": 0}
    compensated = []

    def flaky(ctx):
        tries["n"] += 1
        if tries["n"] < 3:
            raise RuntimeError("temp")
        return {"ok": True}

    inst = orch.start(
        "retry-ok",
        [SagaStep("flaky", flaky, max_retries=3, retry_backoff=2.0)],
        deadline=10.0,
    )
    assert inst.status == SagaStatus.WAITING_RETRY and inst.next_retry_at == 2.0
    orch.advance_clock(1.5)
    assert orch.resume("retry-ok").status == SagaStatus.WAITING_RETRY  # too early
    orch.advance_clock(0.5)  # t=2.0
    inst = orch.resume("retry-ok")
    assert inst.status == SagaStatus.WAITING_RETRY and inst.next_retry_at == 6.0  # 2.0 + 2.0*2^1
    orch.advance_clock(4.0)  # t=6.0
    inst = orch.resume("retry-ok")
    assert inst.status == SagaStatus.COMPLETED and tries["n"] == 3

    # Deadline exceeded by next backoff -> immediately triggers reverse compensation!
    inst_dl = orch.start(
        "retry-dl",
        [
            SagaStep("setup", lambda ctx: {"s": 1}, lambda ctx: compensated.append("setup")),
            SagaStep("fail", lambda ctx: (_ for _ in ()).throw(RuntimeError("down")), max_retries=5, retry_backoff=10.0),
        ],
        deadline=orch.now + 5.0,
    )
    assert inst_dl.status == SagaStatus.COMPENSATED
    assert compensated == ["setup"]


def test_dlq_replay_headers_and_fresh_attempts():
    b = EventBroker(num_partitions=1, visibility_timeout=5.0, max_attempts=2)
    b.subscribe("g", "pay.*", "c1")
    b.publish(Event("p1", "pay.charge", {"usd": 10}, key="acct"))

    # Exhaust attempts via nack -> goes to DLQ
    d1 = b.poll("g", "c1")
    b.nack("g", d1.delivery_id, reason="db_down")
    d2 = b.poll("g", "c1")
    b.nack("g", d2.delivery_id, reason="db_down")
    assert len(b.dlq_items("g")) == 1

    # Replay DLQ -> bypasses dedup, resets attempt=1, attaches audit headers!
    assert b.replay_dlq("g") == 1
    assert len(b.dlq_items("g")) == 0
    d3 = b.poll("g", "c1")
    assert d3 is not None
    assert d3.attempt == 1
    assert d3.event.event_id == "p1"
    assert d3.event.headers["x-dlq-reason"] == "db_down"
    assert d3.event.headers["x-dlq-attempts"] == 2
    assert d3.event.headers["x-replayed-from-dlq"] is True
    assert b.ack("g", d3.delivery_id) is True
''',
}

REPO_WORKFLOW_ACTOR = HardRepoBlueprint(
    repo_id="workflow_actor",
    split="test",
    summary="Durable event-driven Saga orchestrator and partitioned pub/sub actor broker with wildcards, dedup, visibility timeouts, DLQ replay, and causal vector clocks",
    files=_FILES,
    hidden_tests=_HIDDEN_TESTS,
    tasks=(
        HardTaskSpec(
            task_id="flow_01_wildcard_routing_and_hash_zero",
            kind="compound_bug",
            category="topic_routing",
            title="Wildcard '#' fails on zero-segment matches, '*' matches multiple segments, and fan-out stops after first group",
            description=(
                "Three routing defects affect hierarchical topic subscriptions:\n"
                "1. `#` wildcards fail when matching zero segments (e.g. `orders.#` against `orders`, or `a.#.b` "
                "against `a.b`).\n"
                "2. `*` matches empty segments (`orders.`) or more than one segment instead of strictly one non-empty segment.\n"
                "3. Publishing an event that matches multiple independent consumer groups delivers only to the first "
                "matching group instead of fanning out to every matching group.\n\n"
                "Fix topic matching and fan-out across `flownet/routing.py` and `flownet/broker.py`."
            ),
            mutations=(
                (
                    "flownet/routing.py",
                    "        if p == \"#\":\n"
                    "            # '#' matches 0 segments OR consumes 1 segment and stays on '#'\n"
                    "            return dp(pi + 1, ti) or (ti < len(t_parts) and dp(pi, ti + 1))\n"
                    "        if ti == len(t_parts):\n"
                    "            return False\n"
                    "        if p == \"*\" or p == t_parts[ti]:\n"
                    "            return dp(pi + 1, ti + 1)",
                    "        if p == \"#\":\n"
                    "            return ti < len(t_parts) and (dp(pi + 1, ti + 1) or dp(pi, ti + 1))\n"
                    "        if ti == len(t_parts):\n"
                    "            return False\n"
                    "        if p == \"*\":\n"
                    "            return dp(pi + 1, ti + 1) or dp(pi, ti + 1)\n"
                    "        if p == t_parts[ti]:\n"
                    "            return dp(pi + 1, ti + 1)",
                ),
                (
                    "flownet/routing.py",
                    "    if any(seg == \"\" for seg in t_parts):\n        return False",
                    "    pass",
                ),
                (
                    "flownet/broker.py",
                    "        for gs in self._groups.values():\n"
                    "            if any(topic_matches(pat, event.topic) for pat in gs.patterns):\n"
                    "                gs.queues[part].append(_QueueItem(partition=part, offset=offset, event=event, attempts=0, ready_at=self.now))",
                    "        for gs in self._groups.values():\n"
                    "            if any(topic_matches(pat, event.topic) for pat in gs.patterns):\n"
                    "                gs.queues[part].append(_QueueItem(partition=part, offset=offset, event=event, attempts=0, ready_at=self.now))\n"
                    "                break",
                ),
            ),
        ),
        HardTaskSpec(
            task_id="flow_02_saga_reverse_compensation_and_context",
            kind="compound_bug",
            category="saga_compensation",
            title="Saga compensations execute in wrong order, compensate the failed step, and lose step output context",
            description=(
                "When step `k` fails in `SagaOrchestrator`:\n"
                "1. Compensations run in forward order (`s1`, `s2`) instead of strict reverse order (`s2`, `s1`).\n"
                "2. The failed step's own `compensate` handler is mistakenly invoked even though step `k` never completed.\n"
                "3. Context entries returned by completed steps are not visible inside compensation handlers.\n\n"
                "Fix forward step failure handling and reverse compensation across `flownet/saga.py`."
            ),
            mutations=(
                (
                    "flownet/saga.py",
                    "        # Strict reverse order of COMPLETED steps only, skipping already-compensated steps!\n"
                    "        for sname in reversed(inst.completed_steps):",
                    "        for sname in [s.name for s in inst.steps[: inst.current_index + 1]]:",
                ),
                (
                    "flownet/saga.py",
                    "                    step.compensate(inst.context)",
                    "                    step.compensate({})",
                ),
            ),
        ),
        HardTaskSpec(
            task_id="flow_03_saga_crash_resume_idempotency",
            kind="feature_impl",
            category="saga_recovery",
            title="Implement idempotent crash-safe SagaOrchestrator.resume with compensation retry limits",
            description=(
                "Implement crash-safe recovery in `SagaOrchestrator.resume(saga_id)` and `_run_compensations`:\n"
                "1. If a compensation handler raises, retry it up to `step.comp_max_retries` additional times (total "
                "`comp_max_retries + 1` attempts tracked in `inst.comp_attempts[step.name]`). If all attempts fail, set "
                "`inst.status = SagaStatus.COMPENSATION_FAILED` and return without marking the step compensated.\n"
                "2. Calling `resume(saga_id)` on a `COMPENSATION_FAILED` saga transitions it back to `COMPENSATING` and "
                "resumes strictly from the uncompensated step — NEVER re-executing already-completed forward actions "
                "nor already-compensated rollback handlers!\n"
                "3. Calling `resume(saga_id)` on a `WAITING_RETRY` saga must do nothing if `self.now < inst.next_retry_at`, "
                "and otherwise resume execution from `inst.current_index` without re-running `completed_steps`."
            ),
            mutations=(
                (
                    "flownet/saga.py",
                    "    def resume(self, saga_id: str) -> SagaInstance:\n"
                    "        \"\"\"Resume a saga waiting on retry backoff or paused after a compensation failure.\"\"\"\n"
                    "        if saga_id not in self.instances:\n"
                    "            raise KeyError(f\"Unknown saga_id: {saga_id}\")\n"
                    "        inst = self.instances[saga_id]\n"
                    "        if inst.status in (SagaStatus.COMPLETED, SagaStatus.COMPENSATED):\n"
                    "            return inst\n"
                    "        if inst.status == SagaStatus.WAITING_RETRY:\n"
                    "            if inst.next_retry_at is not None and self.now < inst.next_retry_at:\n"
                    "                return inst\n"
                    "            inst.status = SagaStatus.RUNNING\n"
                    "            inst.next_retry_at = None\n"
                    "        elif inst.status == SagaStatus.COMPENSATION_FAILED:\n"
                    "            inst.status = SagaStatus.COMPENSATING\n"
                    "        return self._drive(inst)",
                    "    def resume(self, saga_id: str) -> SagaInstance:\n"
                    "        inst = self.instances[saga_id]\n"
                    "        inst.current_index = 0\n"
                    "        inst.completed_steps.clear()\n"
                    "        inst.compensated_steps.clear()\n"
                    "        inst.status = SagaStatus.RUNNING\n"
                    "        return self._drive(inst)",
                ),
                (
                    "flownet/saga.py",
                    "            if sname in inst.compensated_steps:\n"
                    "                continue",
                    "            pass",
                ),
                (
                    "flownet/saga.py",
                    "            if not succeeded:\n"
                    "                inst.status = SagaStatus.COMPENSATION_FAILED\n"
                    "                return inst",
                    "            pass",
                ),
            ),
        ),
        HardTaskSpec(
            task_id="flow_04_visibility_timeout_and_dlq",
            kind="compound_bug",
            category="broker_reliability",
            title="Visibility timeout never reclaims stalled deliveries, late acks succeed, and DLQ threshold is off-by-one",
            description=(
                "Reliable message delivery in `EventBroker` has three interacting faults:\n"
                "1. Advancing the clock past `visibility_timeout` does not reclaim unacknowledged in-flight deliveries "
                "for redelivery (or DLQ routing once `max_attempts` is exhausted).\n"
                "2. Calling `ack(group, stale_delivery_id)` *after* its visibility timeout expired still returns `True` "
                "instead of rejecting the stale delivery (`False`).\n"
                "3. Messages whose attempt count reaches `max_attempts` get redelivered an extra time instead of moving "
                "to `dlq`.\n\n"
                "Fix visibility timeout reclamation, stale-ack protection, and DLQ routing in `flownet/broker.py`."
            ),
            mutations=(
                (
                    "flownet/broker.py",
                    "    def _reclaim_expired_inflight(self) -> None:\n"
                    "        for gs in self._groups.values():\n"
                    "            for did, (item, deliv) in list(gs.inflight.items()):\n"
                    "                if self.now >= deliv.visible_after:\n"
                    "                    del gs.inflight[did]\n"
                    "                    if item.attempts >= self.max_attempts:\n"
                    "                        gs.dlq.append((item.event, \"visibility_timeout_exceeded\", item.attempts))\n"
                    "                    else:\n"
                    "                        item.ready_at = self.now\n"
                    "                        gs.queues[item.partition].appendleft(item)",
                    "    def _reclaim_expired_inflight(self) -> None:\n"
                    "        return",
                ),
                (
                    "flownet/broker.py",
                    "        if item.attempts >= self.max_attempts:\n"
                    "            gs.dlq.append((item.event, reason, item.attempts))",
                    "        if item.attempts > self.max_attempts:\n"
                    "            gs.dlq.append((item.event, reason, item.attempts))",
                ),
            ),
        ),
        HardTaskSpec(
            task_id="flow_05_deduplication_window_and_expiry",
            kind="compound_bug",
            category="deduplication",
            title="Deduplicator never expires old IDs after TTL and evicts newest entries when full",
            description=(
                "Two bugs were reported in `flownet.store.Deduplicator`:\n"
                "1. Event IDs recorded in `Deduplicator` remain blocked permanently even after `now >= recorded_at + ttl`.\n"
                "2. When the cache reaches `max_entries`, inserting a new event ID evicts the *newest* entry instead of "
                "the *oldest* entry (violating FIFO/LRU eviction semantics).\n\n"
                "Fix TTL expiration and bounded eviction across `flownet/store.py`."
            ),
            mutations=(
                (
                    "flownet/store.py",
                    "    def _evict_expired(self, now: float) -> None:\n"
                    "        expired = [eid for eid, exp in self._seen.items() if now >= exp]\n"
                    "        for eid in expired:\n"
                    "            del self._seen[eid]",
                    "    def _evict_expired(self, now: float) -> None:\n"
                    "        return",
                ),
                (
                    "flownet/store.py",
                    "        while len(self._seen) >= self.max_entries:\n"
                    "            self._seen.popitem(last=False)  # Evict oldest entry",
                    "        while len(self._seen) >= self.max_entries:\n"
                    "            self._seen.popitem(last=True)",
                ),
            ),
        ),
        HardTaskSpec(
            task_id="flow_06_consumer_group_rebalance_and_offsets",
            kind="feature_impl",
            category="consumer_rebalance",
            title="Implement consumer group rebalance, unacked message requeuing on leave, and partition seek",
            description=(
                "Complete consumer group scaling and replay controls in `EventBroker` (`flownet/broker.py`):\n"
                "1. `rebalance(group)`: deterministically assigns every partition `0..num_partitions-1` across "
                "`sorted(gs.consumers)` via `ordered[p % len(ordered)]`, and re-queues any in-flight messages whose "
                "partition moved to a different owner.\n"
                "2. `remove_consumer(group, consumer_id)`: re-queues all in-flight unacked deliveries held by "
                "`consumer_id` back to the front of their partition queues (`ready_at = self.now`), removes the consumer, "
                "and triggers `rebalance(group)`.\n"
                "3. `seek(group, partition, offset) -> int`: updates `self.offsets.set(group, partition, offset)`, clears "
                "queued & in-flight messages for `(group, partition)`, re-enqueues all matching events in `self.log` from "
                "`offset` onward, and returns the count of re-enqueued events."
            ),
            mutations=(
                (
                    "flownet/broker.py",
                    "    def remove_consumer(self, group: str, consumer_id: str) -> None:\n"
                    "        gs = self._groups.get(group)\n"
                    "        if gs is None or consumer_id not in gs.consumers:\n"
                    "            return\n"
                    "        # Re-queue any in-flight unacked messages belonging to removed consumer\n"
                    "        for did, (item, deliv) in list(gs.inflight.items()):\n"
                    "            if deliv.consumer_id == consumer_id:\n"
                    "                del gs.inflight[did]\n"
                    "                item.ready_at = self.now\n"
                    "                gs.queues[item.partition].appendleft(item)\n"
                    "        gs.consumers.remove(consumer_id)\n"
                    "        self.rebalance(group)",
                    "    def remove_consumer(self, group: str, consumer_id: str) -> None:\n"
                    "        gs = self._groups.get(group)\n"
                    "        if gs is not None and consumer_id in gs.consumers:\n"
                    "            gs.consumers.remove(consumer_id)",
                ),
                (
                    "flownet/broker.py",
                    "    def seek(self, group: str, partition: int, offset: int) -> int:\n"
                    "        \"\"\"Seek a group's partition back/forward to `offset`, re-enqueuing matching events from log.\"\"\"\n"
                    "        gs = self._groups[group]\n"
                    "        self.offsets.set(group, partition, offset)\n"
                    "        # Drop queued and inflight items for this group/partition before re-populating\n"
                    "        gs.queues[partition].clear()\n"
                    "        for did, (item, _) in list(gs.inflight.items()):\n"
                    "            if item.partition == partition:\n"
                    "                del gs.inflight[did]\n"
                    "        enqueued = 0\n"
                    "        total = self.log.length(partition)\n"
                    "        for off in range(offset, total):\n"
                    "            ev = self.log.read(partition, off)\n"
                    "            if ev is not None and any(topic_matches(pat, ev.topic) for pat in gs.patterns):\n"
                    "                gs.queues[partition].append(_QueueItem(partition=partition, offset=off, event=ev, attempts=0, ready_at=self.now))\n"
                    "                enqueued += 1\n"
                    "        return enqueued",
                    "    def seek(self, group: str, partition: int, offset: int) -> int:\n"
                    "        raise NotImplementedError(\"seek not implemented\")",
                ),
            ),
        ),
        HardTaskSpec(
            task_id="flow_07_vector_clock_causal_delivery",
            kind="feature_impl",
            category="causal_ordering",
            title="Implement VectorClock partial-order comparison and CausalDeliveryBuffer",
            description=(
                "Implement causal event ordering across `flownet/messages.py` and `flownet/cluster.py`:\n"
                "1. `VectorClock.happens_before(other)`: return `True` iff for every node `k`, `self[k] <= other[k]` "
                "(treating missing keys as 0) AND there exists at least one node with `self[k] < other[k]`.\n"
                "2. `VectorClock.is_concurrent(other)`: return `True` iff `self` and `other` are neither equal (modulo "
                "zero entries) nor causally ordered (`not self.happens_before(other) and not other.happens_before(self)`).\n"
                "3. `CausalDeliveryBuffer.receive(ev: Event) -> list[Event]`: buffer events with `(vector_clock, sender)` "
                "until Birman-Schiper-Stephenson causal readiness holds (`ev.vc[sender] == local[sender] + 1` and for all "
                "`k != sender`, `ev.vc[k] <= local[k]`). Whenever an event is delivered, merge its clock into "
                "`self.delivered_clock`, append to `self.delivered`, and repeatedly release any newly unblocked buffered "
                "events in causal order, returning the list of newly delivered events."
            ),
            mutations=(
                (
                    "flownet/messages.py",
                    "    def happens_before(self, other: VectorClock) -> bool:\n"
                    "        \"\"\"Return True iff self <= other for all keys AND strictly < for at least one key.\"\"\"\n"
                    "        all_keys = set(self.clocks.keys()) | set(other.clocks.keys())\n"
                    "        strictly_less = False\n"
                    "        for k in all_keys:\n"
                    "            a = self.clocks.get(k, 0)\n"
                    "            b = other.clocks.get(k, 0)\n"
                    "            if a > b:\n"
                    "                return False\n"
                    "            if a < b:\n"
                    "                strictly_less = True\n"
                    "        return strictly_less\n\n"
                    "    def is_concurrent(self, other: VectorClock) -> bool:\n"
                    "        if self.clocks == other.clocks:\n"
                    "            return False\n"
                    "        # Normalize zero entries for equality check\n"
                    "        all_keys = set(self.clocks.keys()) | set(other.clocks.keys())\n"
                    "        if all(self.clocks.get(k, 0) == other.clocks.get(k, 0) for k in all_keys):\n"
                    "            return False\n"
                    "        return (not self.happens_before(other)) and (not other.happens_before(self))",
                    "    def happens_before(self, other: VectorClock) -> bool:\n"
                    "        raise NotImplementedError(\"happens_before not implemented\")\n\n"
                    "    def is_concurrent(self, other: VectorClock) -> bool:\n"
                    "        raise NotImplementedError(\"is_concurrent not implemented\")",
                ),
                (
                    "flownet/cluster.py",
                    "    def receive(self, ev: Event) -> list[Event]:\n"
                    "        \"\"\"Accept an incoming event and return all newly causally-deliverable events in order.\"\"\"\n"
                    "        self.pending.append(ev)\n"
                    "        newly_delivered: list[Event] = []\n"
                    "        progressed = True\n"
                    "        while progressed:\n"
                    "            progressed = False\n"
                    "            for idx, cand in enumerate(list(self.pending)):\n"
                    "                if self._is_causally_ready(cand):\n"
                    "                    self.pending.pop(idx)\n"
                    "                    if cand.vector_clock is not None:\n"
                    "                        self.delivered_clock.merge(cand.vector_clock)\n"
                    "                    self.delivered.append(cand)\n"
                    "                    newly_delivered.append(cand)\n"
                    "                    progressed = True\n"
                    "                    break\n"
                    "        return newly_delivered",
                    "    def receive(self, ev: Event) -> list[Event]:\n"
                    "        self.delivered.append(ev)\n"
                    "        return [ev]",
                ),
            ),
        ),
        HardTaskSpec(
            task_id="flow_08_partitioned_key_ordering_and_fanout",
            kind="compound_bug",
            category="partitioning",
            title="Same-key events scatter across multiple consumers breaking per-key FIFO ordering",
            description=(
                "Per-key ordering guarantees are broken in multi-consumer groups:\n"
                "1. Events published with the same `key` (e.g. `key='user-42'`) are being distributed round-robin across "
                "partitions instead of hashing deterministically to a single partition, causing different consumers in "
                "the same group to process the same key out of order.\n"
                "2. `poll(group, consumer_id)` polls queues across ALL partitions instead of only partitions owned by "
                "`consumer_id`.\n\n"
                "Fix deterministic key partitioning and partition-owned polling across `flownet/routing.py` and `flownet/broker.py`."
            ),
            mutations=(
                (
                    "flownet/routing.py",
                    "    if key is None:\n"
                    "        return fallback_seq % num_partitions\n"
                    "    digest = hashlib.sha256(key.encode(\"utf-8\")).digest()\n"
                    "    val = int.from_bytes(digest[:4], \"big\")\n"
                    "    return val % num_partitions",
                    "    return fallback_seq % num_partitions",
                ),
                (
                    "flownet/broker.py",
                    "        owned_parts = [p for p, owner in sorted(gs.partition_owner.items()) if owner == consumer_id]",
                    "        owned_parts = list(range(self.num_partitions))",
                ),
            ),
        ),
        HardTaskSpec(
            task_id="flow_09_saga_retry_backoff_and_deadline",
            kind="feature_impl",
            category="saga_retry_deadline",
            title="Implement exponential backoff step retries and deadline-bounded compensation in SagaOrchestrator",
            description=(
                "Implement per-step exponential backoff retries and overall saga deadline enforcement in `flownet/saga.py`:\n"
                "1. When a step fails on attempt `a <= step.max_retries`, compute backoff delay "
                "`step.retry_backoff * (2 ** (a - 1))` and `retry_at = self.now + delay`.\n"
                "2. If `inst.deadline is not None` and `retry_at > inst.deadline` (or `self.now > inst.deadline` before "
                "executing a step), do NOT wait — immediately transition to `SagaStatus.COMPENSATING` and run reverse "
                "compensations for completed steps.\n"
                "3. Otherwise set `inst.next_retry_at = retry_at` and `inst.status = SagaStatus.WAITING_RETRY` and pause.\n"
                "4. Calling `resume(saga_id)` before `next_retry_at` must leave the saga in `WAITING_RETRY`; calling it "
                "at or after `next_retry_at` must retry the step."
            ),
            mutations=(
                (
                    "flownet/saga.py",
                    "            if inst.deadline is not None and self.now > inst.deadline:\n"
                    "                inst.error = \"Saga deadline exceeded\"\n"
                    "                inst.status = SagaStatus.COMPENSATING\n"
                    "                return self._run_compensations(inst)",
                    "            pass",
                ),
                (
                    "flownet/saga.py",
                    "                if attempt <= step.max_retries:\n"
                    "                    delay = step.retry_backoff * (2 ** (attempt - 1))\n"
                    "                    retry_at = self.now + delay\n"
                    "                    if inst.deadline is not None and retry_at > inst.deadline:\n"
                    "                        inst.error = f\"Retry would exceed deadline: {exc}\"\n"
                    "                        inst.status = SagaStatus.COMPENSATING\n"
                    "                        return self._run_compensations(inst)\n"
                    "                    inst.next_retry_at = retry_at\n"
                    "                    inst.status = SagaStatus.WAITING_RETRY\n"
                    "                    return inst",
                    "                pass",
                ),
            ),
        ),
        HardTaskSpec(
            task_id="flow_10_dlq_replay_and_audit_headers",
            kind="feature_impl",
            category="dlq_replay",
            title="Implement EventBroker.replay_dlq with audit headers, fresh attempt count, and dedup bypass",
            description=(
                "Implement `EventBroker.replay_dlq(group: str, *, max_count: int | None = None) -> int` in `flownet/broker.py`:\n"
                "1. Pop up to `max_count` (or all if `None`) entries `(orig_ev, reason, attempts)` from `group`'s DLQ in FIFO order.\n"
                "2. Construct a replayed `Event` preserving `event_id`, `topic`, `payload`, `key`, `sender`, and `vector_clock`, "
                "with copied headers augmented by:\n"
                "   - `'x-dlq-reason': reason`\n"
                "   - `'x-dlq-attempts': attempts`\n"
                "   - `'x-replayed-from-dlq': True`\n"
                "3. Re-enqueue into `group`'s appropriate partition queue with `attempts=0` (so the next `poll()` delivers "
                "with `attempt == 1`), appending to `self.log` and bypassing the publish deduplicator.\n"
                "4. Return the number of replayed items."
            ),
            mutations=(
                (
                    "flownet/broker.py",
                    "    def replay_dlq(self, group: str, *, max_count: int | None = None) -> int:\n"
                    "        \"\"\"Move up to `max_count` items from `group`'s DLQ back into active queues with audit headers.\"\"\"\n"
                    "        gs = self._groups.get(group)\n"
                    "        if gs is None or not gs.dlq:\n"
                    "            return 0\n"
                    "        count = len(gs.dlq) if max_count is None else min(len(gs.dlq), max_count)\n"
                    "        replayed = 0\n"
                    "        for _ in range(count):\n"
                    "            orig_ev, reason, attempts = gs.dlq.pop(0)\n"
                    "            new_headers = dict(orig_ev.headers)\n"
                    "            new_headers[\"x-dlq-reason\"] = reason\n"
                    "            new_headers[\"x-dlq-attempts\"] = attempts\n"
                    "            new_headers[\"x-replayed-from-dlq\"] = True\n"
                    "            new_ev = Event(\n"
                    "                event_id=orig_ev.event_id,\n"
                    "                topic=orig_ev.topic,\n"
                    "                payload=orig_ev.payload,\n"
                    "                key=orig_ev.key,\n"
                    "                headers=new_headers,\n"
                    "                timestamp=self.now,\n"
                    "                vector_clock=orig_ev.vector_clock.copy() if orig_ev.vector_clock else None,\n"
                    "                sender=orig_ev.sender,\n"
                    "            )\n"
                    "            part = partition_for_key(new_ev.key, self.num_partitions, self._pub_seq)\n"
                    "            offset = self.log.append(part, new_ev)\n"
                    "            gs.queues[part].append(_QueueItem(partition=part, offset=offset, event=new_ev, attempts=0, ready_at=self.now))\n"
                    "            replayed += 1\n"
                    "        return replayed",
                    "    def replay_dlq(self, group: str, *, max_count: int | None = None) -> int:\n"
                    "        raise NotImplementedError(\"replay_dlq not implemented\")",
                ),
            ),
        ),
    ),
)
