"""Held-Out Hard SWE Repo 1: `hard_mvcc_db` — Transactional MVCC KV & Secondary-Index Database.

7 interconnected source modules (~650 LOC) + passing `tests/test_smoke.py` + 10 genuinely hard
multi-file tasks (5 compound cross-module bugs + 5 multi-file feature specs).
"""

from __future__ import annotations

from swe_hard.schema import HardRepoBlueprint, HardTaskSpec

_FILES: dict[str, str] = {
    "mvccdb/__init__.py": (
        "from .types import (\n"
        "    ConflictError,\n"
        "    TransactionError,\n"
        "    WALCorruptionError,\n"
        "    TxnState,\n"
        "    VersionEntry,\n"
        "    CompactionStats,\n"
        "    IndexSpec,\n"
        ")\n"
        "from .wal import WALCodec, WALLog\n"
        "from .mvcc import VersionStore\n"
        "from .index import SecondaryIndexManager\n"
        "from .compactor import MVCCCompactor\n"
        "from .engine import MVCCDatabase, Transaction\n\n"
        "__all__ = [\n"
        "    'ConflictError', 'TransactionError', 'WALCorruptionError',\n"
        "    'TxnState', 'VersionEntry', 'CompactionStats', 'IndexSpec',\n"
        "    'WALCodec', 'WALLog', 'VersionStore', 'SecondaryIndexManager',\n"
        "    'MVCCCompactor', 'MVCCDatabase', 'Transaction',\n"
        "]\n"
    ),
    "mvccdb/types.py": '''from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable


class TransactionError(Exception):
    """Raised when an operation is invalid for the current transaction state."""


class ConflictError(TransactionError):
    """Raised on write-write conflict or lock contention."""


class WALCorruptionError(Exception):
    """Raised when a non-tail WAL frame fails checksum or structural validation."""


class TxnState(str, Enum):
    ACTIVE = "active"
    COMMITTED = "committed"
    ABORTED = "aborted"


@dataclass
class VersionEntry:
    value: Any
    tx_id: int
    commit_ts: int
    deleted: bool = False
    expires_at: float | None = None

    def is_expired(self, now: float) -> bool:
        return self.expires_at is not None and now >= self.expires_at


@dataclass(frozen=True)
class CompactionStats:
    keys_scanned: int
    versions_removed: int
    tombstones_removed: int
    watermark_ts: int


@dataclass(frozen=True)
class IndexSpec:
    name: str
    extractor: Callable[[Any], Any]
''',
    "mvccdb/wal.py": '''from __future__ import annotations
import json
import struct
import zlib
from typing import Any
from .types import WALCorruptionError

_HEADER_FMT = ">II"  # payload_len (uint32), crc32 (uint32)
_HEADER_SIZE = struct.calcsize(_HEADER_FMT)


class WALCodec:
    """Length-prefixed CRC32-protected JSON frame encoder/decoder."""

    @staticmethod
    def encode(record: dict[str, Any]) -> bytes:
        payload = json.dumps(record, sort_keys=True, separators=(",", ":")).encode("utf-8")
        crc = zlib.crc32(payload) & 0xFFFFFFFF
        return struct.pack(_HEADER_FMT, len(payload), crc) + payload

    @staticmethod
    def decode_stream(raw: bytes) -> tuple[list[dict[str, Any]], int]:
        """Decode all complete valid frames.

        Returns `(records, valid_bytes_len)`.
        - A truncated trailing frame (crash mid-append) is ignored and stopped at last valid offset.
        - A corrupted CRC or malformed JSON in the middle (or a full-length frame with bad CRC)
          raises `WALCorruptionError`.
        """
        records: list[dict[str, Any]] = []
        pos = 0
        total = len(raw)
        while pos < total:
            remaining = total - pos
            if remaining < _HEADER_SIZE:
                # Truncated header at very end -> torn tail
                break
            payload_len, expected_crc = struct.unpack(_HEADER_FMT, raw[pos : pos + _HEADER_SIZE])
            if payload_len == 0 or payload_len > 16 * 1024 * 1024:
                raise WALCorruptionError(f"Invalid WAL payload length {payload_len} at offset {pos}")
            frame_end = pos + _HEADER_SIZE + payload_len
            if frame_end > total:
                # Truncated payload at tail -> torn write from crash
                break
            payload = raw[pos + _HEADER_SIZE : frame_end]
            actual_crc = zlib.crc32(payload) & 0xFFFFFFFF
            if actual_crc != expected_crc:
                raise WALCorruptionError(
                    f"WAL CRC mismatch at offset {pos}: expected {expected_crc:#x}, got {actual_crc:#x}"
                )
            try:
                rec = json.loads(payload.decode("utf-8"))
            except Exception as exc:
                raise WALCorruptionError(f"Malformed WAL JSON at offset {pos}: {exc}") from exc
            if not isinstance(rec, dict):
                raise WALCorruptionError(f"WAL record must be dict at offset {pos}")
            records.append(rec)
            pos = frame_end
        return records, pos


class WALLog:
    """In-memory / byte-buffer WAL supporting atomic transaction frames and truncation."""

    def __init__(self, initial_bytes: bytes = b"") -> None:
        self._buf = bytearray(initial_bytes)

    def append(self, record: dict[str, Any]) -> int:
        frame = WALCodec.encode(record)
        self._buf.extend(frame)
        return len(frame)

    def raw_bytes(self) -> bytes:
        return bytes(self._buf)

    def replace_bytes(self, data: bytes) -> None:
        self._buf = bytearray(data)

    def read_committed_transactions(self) -> tuple[list[dict[str, Any]], int, int]:
        """Replay WAL frames and return `(committed_txns, max_tx_id, max_commit_ts)`.

        Only transactions with a matching COMMIT frame are returned, ordered by `commit_ts`.
        Torn trailing bytes are truncated cleanly.
        """
        records, valid_len = WALCodec.decode_stream(bytes(self._buf))
        if valid_len < len(self._buf):
            self._buf = bytearray(self._buf[:valid_len])

        pending: dict[int, list[dict[str, Any]]] = {}
        committed: list[dict[str, Any]] = []
        max_tx_id = 0
        max_commit_ts = 0

        for rec in records:
            op = rec.get("op")
            tx_id = int(rec.get("tx_id", 0))
            if tx_id > max_tx_id:
                max_tx_id = tx_id
            if op == "CHECKPOINT":
                cts = int(rec.get("commit_ts", 0))
                if cts > max_commit_ts:
                    max_commit_ts = cts
                committed.append(rec)
            elif op == "BEGIN":
                pending[tx_id] = []
            elif op in ("PUT", "DEL"):
                if tx_id in pending:
                    pending[tx_id].append(rec)
            elif op == "ABORT":
                pending.pop(tx_id, None)
            elif op == "COMMIT":
                cts = int(rec.get("commit_ts", 0))
                if cts > max_commit_ts:
                    max_commit_ts = cts
                ops = pending.pop(tx_id, None)
                if ops is not None:
                    committed.append({"op": "TXN", "tx_id": tx_id, "commit_ts": cts, "ops": ops})
        committed.sort(key=lambda item: int(item.get("commit_ts", 0)))
        return committed, max_tx_id, max_commit_ts
''',
    "mvccdb/mvcc.py": '''from __future__ import annotations
from typing import Any
from .types import VersionEntry


class VersionStore:
    """Multi-version key-value store keeping per-key version chains sorted newest-first."""

    def __init__(self) -> None:
        # key -> list of VersionEntry ordered by descending commit_ts
        self._chains: dict[str, list[VersionEntry]] = {}

    def all_keys(self) -> list[str]:
        return sorted(self._chains.keys())

    def get_chain(self, key: str) -> list[VersionEntry]:
        return self._chains.get(key, [])

    def set_chain(self, key: str, chain: list[VersionEntry]) -> None:
        if chain:
            self._chains[key] = chain
        else:
            self._chains.pop(key, None)

    def clear(self) -> None:
        self._chains.clear()

    def add_version(self, key: str, entry: VersionEntry) -> None:
        chain = self._chains.setdefault(key, [])
        chain.insert(0, entry)
        chain.sort(key=lambda v: v.commit_ts, reverse=True)

    def latest_commit_ts(self, key: str) -> int:
        chain = self._chains.get(key)
        if not chain:
            return 0
        return chain[0].commit_ts

    def get_visible(self, key: str, snapshot_ts: int, now: float) -> tuple[bool, Any]:
        """Return `(found, value)` for the newest committed version with `commit_ts <= snapshot_ts`."""
        chain = self._chains.get(key)
        if not chain:
            return False, None
        for ver in chain:
            if ver.commit_ts <= snapshot_ts:
                if ver.deleted or ver.is_expired(now):
                    return False, None
                return True, ver.value
        return False, None

    def get_visible_entry(self, key: str, snapshot_ts: int) -> VersionEntry | None:
        chain = self._chains.get(key)
        if not chain:
            return None
        for ver in chain:
            if ver.commit_ts <= snapshot_ts:
                return ver
        return None
''',
    "mvccdb/index.py": '''from __future__ import annotations
from typing import Any
from .mvcc import VersionStore
from .types import IndexSpec

_MISSING = object()


class SecondaryIndexManager:
    """MVCC-aware secondary index manager supporting snapshot-consistent lookups.

    Maintains inverted candidate sets `index_name -> indexed_val -> set[key]` across all
    committed historical/current versions, and filters candidates through the caller's
    MVCC snapshot + transaction write buffer so concurrent uncommitted writes never leak
    and same-transaction read-your-own-writes are always accurate.
    """

    def __init__(self) -> None:
        self._specs: dict[str, IndexSpec] = {}
        self._postings: dict[str, dict[Any, set[str]]] = {}

    def register_index(self, spec: IndexSpec, store: VersionStore) -> None:
        self._specs[spec.name] = spec
        postings: dict[Any, set[str]] = {}
        for key in store.all_keys():
            for ver in store.get_chain(key):
                if not ver.deleted:
                    idx_val = self._extract(spec, ver.value)
                    if idx_val is not _MISSING and idx_val is not None:
                        postings.setdefault(idx_val, set()).add(key)
        self._postings[spec.name] = postings

    def _extract(self, spec: IndexSpec, value: Any) -> Any:
        try:
            return spec.extractor(value)
        except Exception:
            return _MISSING

    def on_commit_write(self, key: str, value: Any, deleted: bool) -> None:
        if deleted:
            return
        for name, spec in self._specs.items():
            idx_val = self._extract(spec, value)
            if idx_val is not _MISSING and idx_val is not None:
                self._postings.setdefault(name, {}).setdefault(idx_val, set()).add(key)

    def rebuild(self, store: VersionStore) -> None:
        for name, spec in list(self._specs.items()):
            self.register_index(spec, store)

    def query(
        self,
        index_name: str,
        target_value: Any,
        *,
        store: VersionStore,
        snapshot_ts: int,
        now: float,
        write_buf: dict[str, tuple[Any, float | None]],
        delete_buf: set[str],
    ) -> list[str]:
        if index_name not in self._specs:
            raise KeyError(f"Unknown secondary index: {index_name}")
        spec = self._specs[index_name]
        candidates: set[str] = set(self._postings.get(index_name, {}).get(target_value, set()))
        # Also include keys modified in the current transaction's local write buffer
        for k, (val, exp) in write_buf.items():
            if exp is not None and now >= exp:
                continue
            if self._extract(spec, val) == target_value:
                candidates.add(k)

        matched: list[str] = []
        for key in sorted(candidates):
            if key in delete_buf:
                continue
            if key in write_buf:
                val, exp = write_buf[key]
                if exp is not None and now >= exp:
                    continue
                if self._extract(spec, val) == target_value:
                    matched.append(key)
            else:
                found, val = store.get_visible(key, snapshot_ts, now)
                if found and self._extract(spec, val) == target_value:
                    matched.append(key)
        return matched
''',
    "mvccdb/compactor.py": '''from __future__ import annotations
from .mvcc import VersionStore
from .types import CompactionStats, VersionEntry


class MVCCCompactor:
    """Garbage-collects shadowed MVCC versions and obsolete tombstones safely below watermark."""

    def compact(
        self,
        store: VersionStore,
        *,
        active_snapshot_ts: list[int],
        latest_commit_ts: int,
        now: float,
    ) -> CompactionStats:
        watermark = min(active_snapshot_ts) if active_snapshot_ts else latest_commit_ts
        keys = store.all_keys()
        versions_removed = 0
        tombstones_removed = 0

        for key in keys:
            chain = store.get_chain(key)
            if not chain:
                continue
            # Partition into versions strictly newer than watermark (must keep all)
            # and versions at or below watermark.
            above: list[VersionEntry] = []
            at_or_below: list[VersionEntry] = []
            for ver in chain:
                if ver.commit_ts > watermark:
                    above.append(ver)
                else:
                    at_or_below.append(ver)

            if not at_or_below:
                continue

            # Newest version <= watermark is the anchor visible to the oldest active snapshot.
            anchor = at_or_below[0]
            dropped_older = at_or_below[1:]
            versions_removed += len(dropped_older)
            tombstones_removed += sum(1 for v in dropped_older if v.deleted)

            if anchor.deleted or anchor.is_expired(now):
                # No snapshot <= watermark exists older than watermark (watermark IS the minimum
                # active snapshot), so nobody needs older versions AND anchor itself says absent!
                if not active_snapshot_ts or not above:
                    # Drop tombstone/expired anchor completely when safe
                    if anchor.deleted:
                        tombstones_removed += 1
                    versions_removed += 1
                    new_chain = above
                else:
                    # Wait: even if `above` exists, active snapshots >= watermark see either
                    # an entry in `above` (if their ts >= entry.commit_ts) or `anchor` (absent).
                    # Dropping `anchor` leaves no version <= watermark, which ALSO evaluates to absent!
                    if anchor.deleted:
                        tombstones_removed += 1
                    versions_removed += 1
                    new_chain = above
            else:
                new_chain = above + [anchor]

            store.set_chain(key, new_chain)

        return CompactionStats(
            keys_scanned=len(keys),
            versions_removed=versions_removed,
            tombstones_removed=tombstones_removed,
            watermark_ts=watermark,
        )
''',
    "mvccdb/engine.py": '''from __future__ import annotations
import copy
from typing import Any, Callable
from .compactor import MVCCCompactor
from .index import SecondaryIndexManager
from .mvcc import VersionStore
from .types import (
    CompactionStats,
    ConflictError,
    IndexSpec,
    TransactionError,
    TxnState,
    VersionEntry,
)
from .wal import WALLog


class Transaction:
    """Snapshot-isolated MVCC transaction with savepoints and pessimistic row locks."""

    def __init__(self, db: MVCCDatabase, tx_id: int, snapshot_ts: int, start_time: float) -> None:
        self._db = db
        self.tx_id = tx_id
        self.snapshot_ts = snapshot_ts
        self.start_time = start_time
        self.state = TxnState.ACTIVE
        self._write_buf: dict[str, tuple[Any, float | None]] = {}
        self._delete_buf: set[str] = set()
        self._locks: set[str] = set()
        self._savepoints: list[tuple[str, dict[str, tuple[Any, float | None]], set[str], set[str]]] = []

    def _ensure_active(self) -> None:
        if self.state != TxnState.ACTIVE:
            raise TransactionError(f"Transaction {self.tx_id} is {self.state.value}, not active")

    def get(self, key: str, default: Any = None) -> Any:
        self._ensure_active()
        now = self._db.now
        if key in self._delete_buf:
            return default
        if key in self._write_buf:
            val, exp = self._write_buf[key]
            if exp is not None and now >= exp:
                return default
            return copy.deepcopy(val)
        found, val = self._db._store.get_visible(key, self.snapshot_ts, now)
        return copy.deepcopy(val) if found else default

    def exists(self, key: str) -> bool:
        self._ensure_active()
        now = self._db.now
        if key in self._delete_buf:
            return False
        if key in self._write_buf:
            _, exp = self._write_buf[key]
            return exp is None or now < exp
        found, _ = self._db._store.get_visible(key, self.snapshot_ts, now)
        return found

    def put(self, key: str, value: Any, *, ttl: float | None = None) -> None:
        self._ensure_active()
        if ttl is not None and ttl <= 0:
            raise ValueError("ttl must be positive")
        self._db._check_lock_not_held_by_other(key, self.tx_id)
        exp = (self._db.now + ttl) if ttl is not None else None
        self._delete_buf.discard(key)
        self._write_buf[key] = (copy.deepcopy(value), exp)

    def delete(self, key: str) -> None:
        self._ensure_active()
        self._db._check_lock_not_held_by_other(key, self.tx_id)
        self._write_buf.pop(key, None)
        self._delete_buf.add(key)

    def select_for_update(self, key: str, default: Any = None) -> Any:
        """Acquire exclusive row lock on `key` (preventing write skew) and return current value."""
        self._ensure_active()
        self._db._acquire_row_lock(key, self.tx_id, self.snapshot_ts)
        self._locks.add(key)
        return self.get(key, default=default)

    def savepoint(self, name: str) -> None:
        self._ensure_active()
        if not name:
            raise ValueError("Savepoint name must be non-empty")
        snap_writes = copy.deepcopy(self._write_buf)
        snap_deletes = set(self._delete_buf)
        snap_locks = set(self._locks)
        self._savepoints.append((name, snap_writes, snap_deletes, snap_locks))

    def rollback_to(self, name: str) -> None:
        self._ensure_active()
        idx = -1
        for i in range(len(self._savepoints) - 1, -1, -1):
            if self._savepoints[i][0] == name:
                idx = i
                break
        if idx < 0:
            raise TransactionError(f"Unknown savepoint: {name}")
        _, snap_writes, snap_deletes, snap_locks = self._savepoints[idx]
        # Release any row locks acquired AFTER this savepoint
        acquired_after = self._locks - snap_locks
        for k in acquired_after:
            self._db._release_single_lock(k, self.tx_id)
        self._write_buf = copy.deepcopy(snap_writes)
        self._delete_buf = set(snap_deletes)
        self._locks = set(snap_locks)
        # Keep the named savepoint itself (SQL SAVEPOINT semantics) while discarding inner ones
        self._savepoints = self._savepoints[: idx + 1]

    def scan(
        self,
        *,
        prefix: str = "",
        start: str | None = None,
        end: str | None = None,
        limit: int | None = None,
    ) -> list[tuple[str, Any]]:
        """Return sorted `(key, value)` pairs visible to this transaction.

        Bounds: `start <= key < end`, filtered by `prefix`, excluding deleted & expired entries.
        """
        self._ensure_active()
        if limit is not None and limit < 0:
            raise ValueError("limit must be non-negative")
        now = self._db.now
        all_keys = sorted(set(self._db._store.all_keys()) | set(self._write_buf.keys()))
        results: list[tuple[str, Any]] = []
        for k in all_keys:
            if prefix and not k.startswith(prefix):
                continue
            if start is not None and k < start:
                continue
            if end is not None and k >= end:
                continue
            if k in self._delete_buf:
                continue
            if k in self._write_buf:
                val, exp = self._write_buf[k]
                if exp is not None and now >= exp:
                    continue
                results.append((k, copy.deepcopy(val)))
            else:
                found, val = self._db._store.get_visible(k, self.snapshot_ts, now)
                if found:
                    results.append((k, copy.deepcopy(val)))
            if limit is not None and len(results) >= limit:
                break
        return results

    def query_index(self, index_name: str, target_value: Any) -> list[str]:
        self._ensure_active()
        return self._db._indexes.query(
            index_name,
            target_value,
            store=self._db._store,
            snapshot_ts=self.snapshot_ts,
            now=self._db.now,
            write_buf=self._write_buf,
            delete_buf=self._delete_buf,
        )

    def commit(self) -> int:
        self._ensure_active()
        return self._db._commit_txn(self)

    def rollback(self) -> None:
        self._ensure_active()
        self._db._abort_txn(self)


class MVCCDatabase:
    """In-memory transactional MVCC KV store with CRC WAL, secondary indexes, and GC."""

    def __init__(self, *, start_time: float = 0.0, wal: WALLog | None = None) -> None:
        self.now: float = float(start_time)
        self._store = VersionStore()
        self._indexes = SecondaryIndexManager()
        self._compactor = MVCCCompactor()
        self._wal = wal if wal is not None else WALLog()
        self._commit_ts: int = 0
        self._next_tx_id: int = 1
        self._active_txns: dict[int, Transaction] = {}
        self._row_locks: dict[str, int] = {}

    @property
    def wal(self) -> WALLog:
        return self._wal

    @property
    def current_commit_ts(self) -> int:
        return self._commit_ts

    def advance_clock(self, delta: float) -> float:
        if delta < 0:
            raise ValueError("Cannot advance clock backwards")
        self.now += delta
        return self.now

    def create_index(self, name: str, extractor: Callable[[Any], Any]) -> None:
        self._indexes.register_index(IndexSpec(name=name, extractor=extractor), self._store)

    def begin(self) -> Transaction:
        tx_id = self._next_tx_id
        self._next_tx_id += 1
        tx = Transaction(self, tx_id=tx_id, snapshot_ts=self._commit_ts, start_time=self.now)
        self._active_txns[tx_id] = tx
        return tx

    def _check_lock_not_held_by_other(self, key: str, tx_id: int) -> None:
        owner = self._row_locks.get(key)
        if owner is not None and owner != tx_id:
            raise ConflictError(f"Key {key!r} is exclusively locked by tx {owner}")

    def _acquire_row_lock(self, key: str, tx_id: int, snapshot_ts: int) -> None:
        self._check_lock_not_held_by_other(key, tx_id)
        if self._store.latest_commit_ts(key) > snapshot_ts:
            raise ConflictError(f"Key {key!r} was modified concurrently after snapshot {snapshot_ts}")
        self._row_locks[key] = tx_id

    def _release_single_lock(self, key: str, tx_id: int) -> None:
        if self._row_locks.get(key) == tx_id:
            del self._row_locks[key]

    def _release_all_locks(self, tx: Transaction) -> None:
        for k in list(tx._locks):
            self._release_single_lock(k, tx.tx_id)
        tx._locks.clear()

    def _abort_txn(self, tx: Transaction) -> None:
        tx.state = TxnState.ABORTED
        self._active_txns.pop(tx.tx_id, None)
        self._release_all_locks(tx)
        tx._write_buf.clear()
        tx._delete_buf.clear()
        tx._savepoints.clear()

    def _commit_txn(self, tx: Transaction) -> int:
        dirty_keys = set(tx._write_buf.keys()) | set(tx._delete_buf)
        # First-Committer-Wins check for every written or deleted key
        for k in dirty_keys:
            owner = self._row_locks.get(k)
            if owner is not None and owner != tx.tx_id:
                self._abort_txn(tx)
                raise ConflictError(f"Key {k!r} locked by tx {owner}")
            if self._store.latest_commit_ts(k) > tx.snapshot_ts:
                self._abort_txn(tx)
                raise ConflictError(f"Write-write conflict on key {k!r}")

        if not dirty_keys:
            tx.state = TxnState.COMMITTED
            self._active_txns.pop(tx.tx_id, None)
            self._release_all_locks(tx)
            return self._commit_ts

        new_ts = self._commit_ts + 1
        # Append atomic WAL frames
        self._wal.append({"op": "BEGIN", "tx_id": tx.tx_id})
        for k in sorted(tx._write_buf.keys()):
            val, exp = tx._write_buf[k]
            self._wal.append({"op": "PUT", "tx_id": tx.tx_id, "key": k, "value": val, "expires_at": exp})
        for k in sorted(tx._delete_buf):
            self._wal.append({"op": "DEL", "tx_id": tx.tx_id, "key": k})
        self._wal.append({"op": "COMMIT", "tx_id": tx.tx_id, "commit_ts": new_ts})

        # Apply to MVCC version store and secondary indexes
        for k, (val, exp) in tx._write_buf.items():
            self._store.add_version(
                k,
                VersionEntry(value=copy.deepcopy(val), tx_id=tx.tx_id, commit_ts=new_ts, deleted=False, expires_at=exp),
            )
            self._indexes.on_commit_write(k, val, deleted=False)
        for k in tx._delete_buf:
            self._store.add_version(
                k,
                VersionEntry(value=None, tx_id=tx.tx_id, commit_ts=new_ts, deleted=True, expires_at=None),
            )
            self._indexes.on_commit_write(k, None, deleted=True)

        self._commit_ts = new_ts
        tx.state = TxnState.COMMITTED
        self._active_txns.pop(tx.tx_id, None)
        self._release_all_locks(tx)
        return new_ts

    def compact(self) -> CompactionStats:
        active_snaps = [t.snapshot_ts for t in self._active_txns.values()]
        return self._compactor.compact(
            self._store,
            active_snapshot_ts=active_snaps,
            latest_commit_ts=self._commit_ts,
            now=self.now,
        )

    def checkpoint(self) -> int:
        """Compact WAL into a single CHECKPOINT record of live committed state preserving commit_ts."""
        if self._active_txns:
            raise TransactionError("Cannot checkpoint while transactions are active")
        snapshot_items: dict[str, dict[str, Any]] = {}
        for k in self._store.all_keys():
            ver = self._store.get_visible_entry(k, self._commit_ts)
            if ver is not None and not ver.deleted and not ver.is_expired(self.now):
                snapshot_items[k] = {"value": ver.value, "expires_at": ver.expires_at, "commit_ts": ver.commit_ts}
        new_wal = WALLog()
        new_wal.append(
            {
                "op": "CHECKPOINT",
                "tx_id": self._next_tx_id - 1,
                "commit_ts": self._commit_ts,
                "items": snapshot_items,
            }
        )
        self._wal.replace_bytes(new_wal.raw_bytes())
        return len(snapshot_items)

    def recover_from_wal(self) -> int:
        """Rebuild database state & secondary indexes strictly from committed WAL frames."""
        if self._active_txns:
            raise TransactionError("Cannot recover while transactions are active")
        committed, max_tx_id, max_commit_ts = self._wal.read_committed_transactions()
        self._store.clear()
        self._row_locks.clear()
        replayed = 0
        for item in committed:
            if item["op"] == "CHECKPOINT":
                self._store.clear()
                for k, meta in item.get("items", {}).items():
                    self._store.add_version(
                        k,
                        VersionEntry(
                            value=copy.deepcopy(meta["value"]),
                            tx_id=int(item.get("tx_id", 0)),
                            commit_ts=int(meta.get("commit_ts", item["commit_ts"])),
                            deleted=False,
                            expires_at=meta.get("expires_at"),
                        ),
                    )
                replayed += 1
            elif item["op"] == "TXN":
                cts = int(item["commit_ts"])
                tx_id = int(item["tx_id"])
                for op in item["ops"]:
                    if op["op"] == "PUT":
                        self._store.add_version(
                            op["key"],
                            VersionEntry(
                                value=copy.deepcopy(op["value"]),
                                tx_id=tx_id,
                                commit_ts=cts,
                                deleted=False,
                                expires_at=op.get("expires_at"),
                            ),
                        )
                    elif op["op"] == "DEL":
                        self._store.add_version(
                            op["key"],
                            VersionEntry(value=None, tx_id=tx_id, commit_ts=cts, deleted=True, expires_at=None),
                        )
                replayed += 1
        self._commit_ts = max_commit_ts
        self._next_tx_id = max(self._next_tx_id, max_tx_id + 1)
        self._indexes.rebuild(self._store)
        return replayed

    def compare_and_swap(
        self,
        key: str,
        expected: Any,
        new_value: Any,
        *,
        ttl: float | None = None,
    ) -> bool:
        """Atomically set `key` to `new_value` iff current visible value equals `expected`."""
        tx = self.begin()
        cur = tx.get(key, default=None)
        if cur != expected:
            tx.rollback()
            return False
        tx.put(key, new_value, ttl=ttl)
        tx.commit()
        return True

    def batch_apply(self, ops: list[tuple[Any, ...]]) -> int:
        """Atomically execute a batch of ('put', k, v[, ttl]) / ('delete', k) / ('assert_eq', k, expected) ops.

        If any op fails or an assertion mismatches, roll back the entire batch and raise `ValueError`.
        """
        tx = self.begin()
        try:
            for op in ops:
                kind = op[0]
                if kind == "put":
                    ttl = op[3] if len(op) > 3 else None
                    tx.put(op[1], op[2], ttl=ttl)
                elif kind == "delete":
                    tx.delete(op[1])
                elif kind == "assert_eq":
                    cur = tx.get(op[1], default=None)
                    if cur != op[2]:
                        raise ValueError(f"Batch assertion failed for {op[1]!r}: expected {op[2]!r}, got {cur!r}")
                else:
                    raise ValueError(f"Unsupported batch op: {kind!r}")
            return tx.commit()
        except Exception:
            if tx.state == TxnState.ACTIVE:
                tx.rollback()
            raise
''',
    "tests/test_smoke.py": '''from mvccdb import MVCCDatabase


def test_smoke_basic_put_get_commit_rollback():
    db = MVCCDatabase()
    t1 = db.begin()
    t1.put("k1", {"name": "alice", "age": 30})
    assert t1.get("k1")["name"] == "alice"
    t1.commit()

    t2 = db.begin()
    assert t2.get("k1") == {"name": "alice", "age": 30}
    t2.put("k1", {"name": "bob", "age": 40})
    t2.rollback()

    t3 = db.begin()
    assert t3.get("k1") == {"name": "alice", "age": 30}
    t3.commit()
''',
}

_HIDDEN_TESTS: dict[str, str] = {
    "tests/test_hidden.py": '''import copy
import pytest
from mvccdb import (
    ConflictError,
    MVCCDatabase,
    TransactionError,
    TxnState,
    WALCodec,
    WALCorruptionError,
    WALLog,
)


def test_snapshot_isolation_and_ryow():
    db = MVCCDatabase()
    t0 = db.begin()
    t0.put("a", 1)
    t0.put("b", 2)
    t0.commit()

    r1 = db.begin()
    w1 = db.begin()
    w1.put("a", 10)
    w1.put("c", 30)
    # r1 must NOT see uncommitted writes
    assert r1.get("a") == 1 and r1.get("c") is None
    w1.commit()
    # r1 STILL must see its snapshot (snapshot isolation!)
    assert r1.get("a") == 1 and r1.get("c") is None
    assert r1.scan() == [("a", 1), ("b", 2)]

    # Read-your-own-writes across delete -> put -> delete -> scan
    r1.delete("b")
    assert r1.get("b") is None and not r1.exists("b")
    assert r1.scan() == [("a", 1)]
    r1.put("b", 200)
    assert r1.get("b") == 200 and r1.exists("b")
    assert r1.scan() == [("a", 1), ("b", 200)]
    r1.rollback()


def test_first_committer_wins_and_lock_cleanup():
    db = MVCCDatabase()
    t0 = db.begin()
    t0.put("x", 1)
    t0.put("y", 2)
    t0.commit()

    # Concurrent put vs put conflict
    t1 = db.begin()
    t2 = db.begin()
    t1.put("x", 10)
    t2.put("x", 20)
    t1.commit()
    wal_len_before = len(db.wal.raw_bytes())
    with pytest.raises(ConflictError):
        t2.commit()
    assert t2.state == TxnState.ABORTED
    assert len(db.wal.raw_bytes()) == wal_len_before

    # Concurrent delete vs put conflict
    t3 = db.begin()
    t4 = db.begin()
    t3.delete("y")
    t4.put("y", 99)
    t3.commit()
    with pytest.raises(ConflictError):
        t4.commit()
    assert t4.state == TxnState.ABORTED

    # Non-conflicting disjoint keys succeed
    t5 = db.begin()
    t6 = db.begin()
    t5.put("p", 1)
    t6.put("q", 2)
    t5.commit()
    t6.commit()
    assert db.begin().scan(prefix="p") == [("p", 1)]


def test_wal_atomic_recovery_crc_and_torn_tail():
    db = MVCCDatabase()
    db.create_index("by_role", lambda v: v.get("role") if isinstance(v, dict) else None)
    t1 = db.begin()
    t1.put("u1", {"role": "admin"})
    t1.put("u2", {"role": "user"})
    t1.commit()

    # Append uncommitted transaction + torn tail bytes to WAL
    raw = bytearray(db.wal.raw_bytes())
    raw.extend(WALCodec.encode({"op": "BEGIN", "tx_id": 99}))
    raw.extend(WALCodec.encode({"op": "PUT", "tx_id": 99, "key": "u3", "value": {"role": "admin"}, "expires_at": None}))
    # Simulate partial crash write of next frame
    partial = WALCodec.encode({"op": "COMMIT", "tx_id": 99, "commit_ts": 99})
    raw.extend(partial[:-5])

    db2 = MVCCDatabase(wal=WALLog(bytes(raw)))
    db2.create_index("by_role", lambda v: v.get("role") if isinstance(v, dict) else None)
    db2.recover_from_wal()
    r = db2.begin()
    assert r.get("u1") == {"role": "admin"}
    assert r.get("u3") is None
    assert r.query_index("by_role", "admin") == ["u1"]
    r.rollback()

    # Mid-stream CRC corruption MUST raise WALCorruptionError
    corrupt = bytearray(db.wal.raw_bytes())
    corrupt[12] ^= 0xFF
    db_bad = MVCCDatabase(wal=WALLog(bytes(corrupt)))
    with pytest.raises(WALCorruptionError):
        db_bad.recover_from_wal()


def test_compaction_watermark_and_tombstones():
    db = MVCCDatabase()
    t1 = db.begin()
    t1.put("k", "v1")
    t1.put("d", "old")
    t1.commit()  # ts=1

    snap_old = db.begin()  # sees ts=1

    t2 = db.begin()
    t2.put("k", "v2")
    t2.delete("d")
    t2.commit()  # ts=2

    t3 = db.begin()
    t3.put("k", "v3")
    t3.commit()  # ts=3

    # Compact while snap_old (ts=1) is open -> watermark MUST be 1, snap_old still sees v1 and "old"!
    st1 = db.compact()
    assert st1.watermark_ts == 1
    assert snap_old.get("k") == "v1"
    assert snap_old.get("d") == "old"
    snap_old.rollback()

    # Now no active snapshots -> compact drops v1, v2 and tombstone for d!
    st2 = db.compact()
    assert st2.watermark_ts == 3
    assert st2.versions_removed >= 3
    assert st2.tombstones_removed >= 1
    r = db.begin()
    assert r.get("k") == "v3"
    assert r.get("d") is None
    r.rollback()


def test_nested_savepoints_and_lock_rollback():
    db = MVCCDatabase()
    t0 = db.begin()
    t0.put("a", 1)
    t0.put("b", 2)
    t0.commit()

    tx = db.begin()
    tx.put("a", 10)
    tx.select_for_update("a")
    tx.savepoint("sp1")
    tx.put("a", 20)
    tx.delete("b")
    tx.select_for_update("b")
    tx.savepoint("sp2")
    tx.put("c", 30)
    tx.rollback_to("sp1")

    # Writes/deletes after sp1 undone; sp1's own writes & lock on 'a' preserved; lock on 'b' released!
    assert tx.get("a") == 10
    assert tx.get("b") == 2
    assert tx.get("c") is None

    # Another tx can now lock 'b' because tx released 'b's lock on rollback_to('sp1'),
    # while 'a' is STILL locked by tx!
    other = db.begin()
    assert other.select_for_update("b") == 2
    with pytest.raises(ConflictError):
        other.select_for_update("a")
    other.rollback()

    # sp2 was discarded when rolling back to sp1
    with pytest.raises(TransactionError):
        tx.rollback_to("sp2")
    tx.commit()
    assert db.begin().get("a") == 10


def test_secondary_index_mvcc_consistency():
    db = MVCCDatabase()
    db.create_index("dept", lambda v: v.get("dept") if isinstance(v, dict) else None)
    t0 = db.begin()
    t0.put("e1", {"dept": "eng"})
    t0.put("e2", {"dept": "hr"})
    t0.commit()

    r_snap = db.begin()
    w = db.begin()
    w.put("e1", {"dept": "sales"})
    w.put("e3", {"dept": "eng"})
    w.delete("e2")

    # Within writer: sees its own buffered changes
    assert w.query_index("dept", "eng") == ["e3"]
    assert w.query_index("dept", "sales") == ["e1"]
    assert w.query_index("dept", "hr") == []

    # Concurrent reader before commit: sees original snapshot only
    assert r_snap.query_index("dept", "eng") == ["e1"]
    assert r_snap.query_index("dept", "sales") == []
    assert r_snap.query_index("dept", "hr") == ["e2"]

    w.commit()
    # Old snapshot STILL sees original index state!
    assert r_snap.query_index("dept", "eng") == ["e1"]
    assert r_snap.query_index("dept", "hr") == ["e2"]
    r_snap.rollback()

    # New snapshot sees committed changes cleanly (no stale e1 under eng!)
    r_new = db.begin()
    assert r_new.query_index("dept", "eng") == ["e3"]
    assert r_new.query_index("dept", "sales") == ["e1"]
    assert r_new.query_index("dept", "hr") == []
    r_new.rollback()


def test_pessimistic_select_for_update_prevents_write_skew():
    db = MVCCDatabase()
    t0 = db.begin()
    t0.put("acct_a", 100)
    t0.put("acct_b", 100)
    t0.commit()

    t1 = db.begin()
    t2 = db.begin()
    assert t1.select_for_update("acct_a") == 100
    # t2 cannot lock or write acct_a while t1 holds the lock
    with pytest.raises(ConflictError):
        t2.select_for_update("acct_a")
    with pytest.raises(ConflictError):
        t2.put("acct_a", 50)
    t1.put("acct_a", 80)
    t1.commit()

    # Even after t1 commits, t2's snapshot is stale relative to acct_a -> select_for_update MUST fail!
    with pytest.raises(ConflictError):
        t2.select_for_update("acct_a")
    t2.rollback()


def test_scan_range_prefix_ttl_and_limit():
    db = MVCCDatabase(start_time=10.0)
    t0 = db.begin()
    t0.put("u:01", "a", ttl=5.0)   # expires at 15
    t0.put("u:02", "b", ttl=20.0)  # expires at 30
    t0.put("u:03", "c")
    t0.put("u:04", "d")
    t0.put("z:01", "z")
    t0.commit()

    db.advance_clock(6.0)  # now = 16.0 -> u:01 expired
    tx = db.begin()
    tx.delete("u:03")
    tx.put("u:02", "b_new")
    tx.put("u:05", "e")
    # Exclusive end bound ("u:05" excluded), expired u:01 and deleted u:03 excluded!
    assert tx.scan(prefix="u:", start="u:01", end="u:05") == [("u:02", "b_new"), ("u:04", "d")]
    # Limit must count ONLY live returned rows, not skipped expired/deleted rows!
    assert tx.scan(prefix="u:", limit=2) == [("u:02", "b_new"), ("u:04", "d")]
    assert tx.scan(prefix="u:", limit=3) == [("u:02", "b_new"), ("u:04", "d"), ("u:05", "e")]
    tx.rollback()


def test_wal_checkpoint_and_post_recovery_conflicts():
    db = MVCCDatabase(start_time=0.0)
    for i in range(5):
        t = db.begin()
        t.put("k", i)
        t.put(f"tmp_{i}", i)
        if i > 0:
            t.delete(f"tmp_{i - 1}")
        t.commit()

    old_wal_size = len(db.wal.raw_bytes())
    kept = db.checkpoint()
    assert kept == 2  # "k" and "tmp_4"
    assert len(db.wal.raw_bytes()) < old_wal_size

    # Write one more txn AFTER checkpoint
    t_after = db.begin()
    t_after.put("post", "ok")
    t_after.commit()
    ts_before_crash = db.current_commit_ts

    # Recover into fresh DB
    db2 = MVCCDatabase(wal=WALLog(db.wal.raw_bytes()))
    db2.recover_from_wal()
    assert db2.current_commit_ts == ts_before_crash
    r1 = db2.begin()
    r2 = db2.begin()
    assert r1.get("k") == 4 and r1.get("tmp_0") is None and r1.get("post") == "ok"
    # Conflict detection still works after recovery!
    r1.put("k", 99)
    r2.put("k", 100)
    r1.commit()
    with pytest.raises(ConflictError):
        r2.commit()


def test_cas_and_atomic_batch_apply():
    db = MVCCDatabase()
    db.create_index("tag", lambda v: v.get("tag") if isinstance(v, dict) else None)
    assert db.compare_and_swap("cfg", None, {"tag": "v1"}) is True
    assert db.compare_and_swap("cfg", None, {"tag": "v2"}) is False
    assert db.compare_and_swap("cfg", {"tag": "v1"}, {"tag": "v2"}) is True

    # Atomic batch fails on assert_eq -> NONE of earlier puts/deletes persist!
    with pytest.raises(ValueError):
        db.batch_apply([
            ("put", "new_k", {"tag": "x"}),
            ("delete", "cfg"),
            ("assert_eq", "missing", 42),
        ])
    r = db.begin()
    assert r.get("new_k") is None
    assert r.get("cfg") == {"tag": "v2"}
    assert r.query_index("tag", "x") == []
    r.rollback()

    # Valid batch commits atomically in one commit_ts
    ts0 = db.current_commit_ts
    ts1 = db.batch_apply([
        ("assert_eq", "cfg", {"tag": "v2"}),
        ("put", "cfg", {"tag": "v3"}),
        ("put", "extra", {"tag": "v3"}),
    ])
    assert ts1 == ts0 + 1
    r2 = db.begin()
    assert r2.query_index("tag", "v3") == ["cfg", "extra"]
    r2.rollback()
''',
}

REPO_MVCC_DB = HardRepoBlueprint(
    repo_id="mvcc_db",
    split="test",
    summary="Transactional MVCC KV & secondary-index database with CRC WAL, snapshot isolation, savepoints, row locks, and compaction",
    files=_FILES,
    hidden_tests=_HIDDEN_TESTS,
    tasks=(
        HardTaskSpec(
            task_id="mvcc_01_snapshot_isolation_and_ryow",
            kind="compound_bug",
            category="concurrency_isolation",
            title="Concurrent snapshots observe later commits and read-your-own-writes breaks after delete+put",
            description=(
                "Several isolation anomalies were reported in production under concurrent transactions:\n"
                "1. Long-running read transactions started before a concurrent writer commits are observing "
                "the newly committed values on subsequent `get()` and `scan()` calls instead of their original snapshot.\n"
                "2. Within a single transaction, calling `delete(k)` followed by `put(k, new_val)` still causes "
                "`get(k)`, `exists(k)`, and `scan()` to treat the key as deleted.\n"
                "3. `scan()` misses keys inserted solely in the current transaction's local write buffer.\n\n"
                "Fix the snapshot visibility and read-your-own-writes behavior across all affected modules without breaking existing tests."
            ),
            mutations=(
                (
                    "mvccdb/mvcc.py",
                    "        for ver in chain:\n            if ver.commit_ts <= snapshot_ts:\n                if ver.deleted or ver.is_expired(now):",
                    "        for ver in chain:\n            if ver.commit_ts >= 0:\n                if ver.deleted or ver.is_expired(now):",
                ),
                (
                    "mvccdb/engine.py",
                    "        self._delete_buf.discard(key)\n        self._write_buf[key] = (copy.deepcopy(value), exp)",
                    "        self._write_buf[key] = (copy.deepcopy(value), exp)",
                ),
                (
                    "mvccdb/engine.py",
                    "        all_keys = sorted(set(self._db._store.all_keys()) | set(self._write_buf.keys()))",
                    "        all_keys = sorted(set(self._db._store.all_keys()))",
                ),
            ),
        ),
        HardTaskSpec(
            task_id="mvcc_02_fcw_conflict_and_lock_cleanup",
            kind="compound_bug",
            category="conflict_detection",
            title="First-committer-wins misses concurrent delete conflicts and leaks WAL/txn state on ConflictError",
            description=(
                "Under concurrent write workloads we observed three related transaction commit defects:\n"
                "1. When Tx1 deletes a key and commits while Tx2 concurrently updates the same key (or vice versa), "
                "Tx2's `commit()` succeeds instead of raising `ConflictError`.\n"
                "2. When `commit()` fails with `ConflictError`, the transaction remains in `TxnState.ACTIVE` (and retains "
                "its active registration / locks) instead of transitioning to `TxnState.ABORTED` and releasing resources.\n"
                "3. Even when a conflict is detected, WAL bytes are still appended prior to aborting.\n\n"
                "Ensure strict first-committer-wins conflict detection over all written and deleted keys with atomic abort cleanup."
            ),
            mutations=(
                (
                    "mvccdb/engine.py",
                    "        dirty_keys = set(tx._write_buf.keys()) | set(tx._delete_buf)\n"
                    "        # First-Committer-Wins check for every written or deleted key\n"
                    "        for k in dirty_keys:\n"
                    "            owner = self._row_locks.get(k)\n"
                    "            if owner is not None and owner != tx.tx_id:\n"
                    "                self._abort_txn(tx)\n"
                    "                raise ConflictError(f\"Key {k!r} locked by tx {owner}\")\n"
                    "            if self._store.latest_commit_ts(k) > tx.snapshot_ts:\n"
                    "                self._abort_txn(tx)\n"
                    "                raise ConflictError(f\"Write-write conflict on key {k!r}\")",
                    "        dirty_keys = set(tx._write_buf.keys()) | set(tx._delete_buf)\n"
                    "        self._wal.append({\"op\": \"BEGIN\", \"tx_id\": tx.tx_id})\n"
                    "        for k in tx._write_buf:\n"
                    "            ver = self._store.get_visible_entry(k, self._commit_ts)\n"
                    "            if ver is not None and not ver.deleted and ver.commit_ts > tx.snapshot_ts:\n"
                    "                raise ConflictError(f\"Write-write conflict on key {k!r}\")",
                ),
                (
                    "mvccdb/engine.py",
                    "        # Append atomic WAL frames\n        self._wal.append({\"op\": \"BEGIN\", \"tx_id\": tx.tx_id})",
                    "        # Append atomic WAL frames",
                ),
            ),
        ),
        HardTaskSpec(
            task_id="mvcc_03_wal_atomic_recovery_and_crc",
            kind="compound_bug",
            category="durability_recovery",
            title="WAL recovery replays uncommitted frames, misclassifies CRC corruption, and leaves secondary indexes empty",
            description=(
                "Crash-recovery testing uncovered three durability bugs:\n"
                "1. If the process crashes after writing `BEGIN` + `PUT` frames without a matching `COMMIT` frame "
                "(possibly followed by a truncated partial frame at the tail), `recover_from_wal()` still applies "
                "those uncommitted writes instead of ignoring uncommitted transactions and truncating the torn tail.\n"
                "2. Corrupted bytes inside a complete WAL frame (CRC32 mismatch) are silently ignored instead of raising "
                "`WALCorruptionError`.\n"
                "3. Registered secondary indexes return empty results after `recover_from_wal()` until rebuilt manually.\n\n"
                "Fix WAL decoding, atomic transaction replay, and secondary index reconstruction across the codebase."
            ),
            mutations=(
                (
                    "mvccdb/wal.py",
                    "            if actual_crc != expected_crc:\n"
                    "                raise WALCorruptionError(\n"
                    "                    f\"WAL CRC mismatch at offset {pos}: expected {expected_crc:#x}, got {actual_crc:#x}\"\n"
                    "                )",
                    "            if actual_crc != expected_crc:\n"
                    "                break",
                ),
                (
                    "mvccdb/wal.py",
                    "            elif op == \"COMMIT\":\n"
                    "                cts = int(rec.get(\"commit_ts\", 0))\n"
                    "                if cts > max_commit_ts:\n"
                    "                    max_commit_ts = cts\n"
                    "                ops = pending.pop(tx_id, None)\n"
                    "                if ops is not None:\n"
                    "                    committed.append({\"op\": \"TXN\", \"tx_id\": tx_id, \"commit_ts\": cts, \"ops\": ops})",
                    "            elif op == \"COMMIT\":\n"
                    "                cts = int(rec.get(\"commit_ts\", 0))\n"
                    "                if cts > max_commit_ts:\n"
                    "                    max_commit_ts = cts\n"
                    "                ops = pending.pop(tx_id, None)\n"
                    "                if ops is not None:\n"
                    "                    committed.append({\"op\": \"TXN\", \"tx_id\": tx_id, \"commit_ts\": cts, \"ops\": ops})\n"
                    "        for tx_id, ops in pending.items():\n"
                    "            committed.append({\"op\": \"TXN\", \"tx_id\": tx_id, \"commit_ts\": max_commit_ts + 1, \"ops\": ops})",
                ),
                (
                    "mvccdb/engine.py",
                    "        self._indexes.rebuild(self._store)\n        return replayed",
                    "        return replayed",
                ),
            ),
        ),
        HardTaskSpec(
            task_id="mvcc_04_compaction_watermark_and_tombstones",
            kind="compound_bug",
            category="garbage_collection",
            title="MVCC compaction breaks open snapshots and misreports removed versions/tombstones",
            description=(
                "Running `db.compact()` while a long-running snapshot transaction is open corrupts snapshot reads "
                "and returns inaccurate `CompactionStats`:\n"
                "1. When an active transaction holds an older `snapshot_ts`, `compact()` calculates the GC watermark "
                "incorrectly (evicting versions needed by the open snapshot, causing it to read newer values or miss keys "
                "that were deleted only in newer transactions).\n"
                "2. When no active snapshots remain, `compact()` leaves obsolete delete tombstones behind instead of "
                "removing them and recording them in `CompactionStats(keys_scanned, versions_removed, tombstones_removed, watermark_ts)`.\n\n"
                "Fix the MVCC GC watermark computation, version retention, tombstone pruning, and stats accounting."
            ),
            mutations=(
                (
                    "mvccdb/compactor.py",
                    "        watermark = min(active_snapshot_ts) if active_snapshot_ts else latest_commit_ts",
                    "        watermark = max(active_snapshot_ts) if active_snapshot_ts else latest_commit_ts",
                ),
                (
                    "mvccdb/compactor.py",
                    "            if anchor.deleted or anchor.is_expired(now):\n"
                    "                # No snapshot <= watermark exists older than watermark (watermark IS the minimum\n"
                    "                # active snapshot), so nobody needs older versions AND anchor itself says absent!\n"
                    "                if not active_snapshot_ts or not above:\n"
                    "                    # Drop tombstone/expired anchor completely when safe\n"
                    "                    if anchor.deleted:\n"
                    "                        tombstones_removed += 1\n"
                    "                    versions_removed += 1\n"
                    "                    new_chain = above\n"
                    "                else:\n"
                    "                    # Wait: even if `above` exists, active snapshots >= watermark see either\n"
                    "                    # an entry in `above` (if their ts >= entry.commit_ts) or `anchor` (absent).\n"
                    "                    # Dropping `anchor` leaves no version <= watermark, which ALSO evaluates to absent!\n"
                    "                    if anchor.deleted:\n"
                    "                        tombstones_removed += 1\n"
                    "                    versions_removed += 1\n"
                    "                    new_chain = above\n"
                    "            else:\n"
                    "                new_chain = above + [anchor]",
                    "            new_chain = [chain[0]]",
                ),
                (
                    "mvccdb/engine.py",
                    "        active_snaps = [t.snapshot_ts for t in self._active_txns.values()]",
                    "        active_snaps = []",
                ),
            ),
        ),
        HardTaskSpec(
            task_id="mvcc_05_savepoints_and_nested_rollback",
            kind="feature_impl",
            category="transaction_savepoints",
            title="Implement nested transaction savepoints with write-buffer and row-lock rollback",
            description=(
                "Add full SQL-style nested savepoint support to `Transaction` (`savepoint(name)` and `rollback_to(name)`):\n"
                "Requirements:\n"
                "1. `tx.savepoint(name)` validates non-empty `name` (raising `ValueError` if empty) and snapshots the "
                "transaction's current write buffer (deep-copied), delete buffer, and held row locks.\n"
                "2. `tx.rollback_to(name)` rolls back to the most recent savepoint matching `name` (raising "
                "`TransactionError` if no such savepoint exists):\n"
                "   - Restores the write buffer and delete buffer to the savepoint snapshot (discarding subsequent puts/deletes).\n"
                "   - Releases any exclusive row locks (`select_for_update`) acquired *after* the savepoint, while keeping "
                "locks acquired *before* the savepoint intact.\n"
                "   - Keeps the target savepoint itself active (so rolling back to it again works) while discarding any "
                "nested savepoints created after it (rolling back to a discarded inner savepoint must raise `TransactionError`).\n"
                "3. Both methods must check that the transaction is active (raising `TransactionError` otherwise) and "
                "clean up savepoint state on abort."
            ),
            mutations=(
                (
                    "mvccdb/engine.py",
                    "    def savepoint(self, name: str) -> None:\n"
                    "        self._ensure_active()\n"
                    "        if not name:\n"
                    "            raise ValueError(\"Savepoint name must be non-empty\")\n"
                    "        snap_writes = copy.deepcopy(self._write_buf)\n"
                    "        snap_deletes = set(self._delete_buf)\n"
                    "        snap_locks = set(self._locks)\n"
                    "        self._savepoints.append((name, snap_writes, snap_deletes, snap_locks))\n\n"
                    "    def rollback_to(self, name: str) -> None:\n"
                    "        self._ensure_active()\n"
                    "        idx = -1\n"
                    "        for i in range(len(self._savepoints) - 1, -1, -1):\n"
                    "            if self._savepoints[i][0] == name:\n"
                    "                idx = i\n"
                    "                break\n"
                    "        if idx < 0:\n"
                    "            raise TransactionError(f\"Unknown savepoint: {name}\")\n"
                    "        _, snap_writes, snap_deletes, snap_locks = self._savepoints[idx]\n"
                    "        # Release any row locks acquired AFTER this savepoint\n"
                    "        acquired_after = self._locks - snap_locks\n"
                    "        for k in acquired_after:\n"
                    "            self._db._release_single_lock(k, self.tx_id)\n"
                    "        self._write_buf = copy.deepcopy(snap_writes)\n"
                    "        self._delete_buf = set(snap_deletes)\n"
                    "        self._locks = set(snap_locks)\n"
                    "        # Keep the named savepoint itself (SQL SAVEPOINT semantics) while discarding inner ones\n"
                    "        self._savepoints = self._savepoints[: idx + 1]",
                    "    def savepoint(self, name: str) -> None:\n"
                    "        self._ensure_active()\n"
                    "        raise NotImplementedError(\"savepoint not implemented\")\n\n"
                    "    def rollback_to(self, name: str) -> None:\n"
                    "        self._ensure_active()\n"
                    "        raise NotImplementedError(\"rollback_to not implemented\")",
                ),
                (
                    "mvccdb/engine.py",
                    "    def _release_single_lock(self, key: str, tx_id: int) -> None:\n"
                    "        if self._row_locks.get(key) == tx_id:\n"
                    "            del self._row_locks[key]",
                    "    def _release_single_lock(self, key: str, tx_id: int) -> None:\n"
                    "        pass",
                ),
            ),
        ),
        HardTaskSpec(
            task_id="mvcc_06_secondary_index_mvcc_consistency",
            kind="compound_bug",
            category="indexing_mvcc",
            title="Secondary index queries return stale/uncommitted keys and ignore local write buffer",
            description=(
                "Secondary index lookups (`tx.query_index(index_name, target_value)`) violate MVCC isolation:\n"
                "1. When a transaction inserts, updates, or deletes an indexed document in its own buffer, "
                "`tx.query_index(...)` does not reflect those uncommitted local changes (missing newly indexed keys "
                "and still returning locally deleted/modified keys).\n"
                "2. When a key's indexed field is updated from value A to value B and committed, new snapshots querying "
                "value A still receive the key as a stale hit, and older open snapshots incorrectly see the new value B.\n\n"
                "Ensure `SecondaryIndexManager` and `MVCCDatabase` maintain snapshot-consistent, RYOW-accurate secondary index queries."
            ),
            mutations=(
                (
                    "mvccdb/index.py",
                    "        # Also include keys modified in the current transaction's local write buffer\n"
                    "        for k, (val, exp) in write_buf.items():\n"
                    "            if exp is not None and now >= exp:\n"
                    "                continue\n"
                    "            if self._extract(spec, val) == target_value:\n"
                    "                candidates.add(k)\n\n"
                    "        matched: list[str] = []\n"
                    "        for key in sorted(candidates):\n"
                    "            if key in delete_buf:\n"
                    "                continue\n"
                    "            if key in write_buf:\n"
                    "                val, exp = write_buf[key]\n"
                    "                if exp is not None and now >= exp:\n"
                    "                    continue\n"
                    "                if self._extract(spec, val) == target_value:\n"
                    "                    matched.append(key)\n"
                    "            else:\n"
                    "                found, val = store.get_visible(key, snapshot_ts, now)\n"
                    "                if found and self._extract(spec, val) == target_value:\n"
                    "                    matched.append(key)\n"
                    "        return matched",
                    "        return sorted(candidates)",
                ),
                (
                    "mvccdb/engine.py",
                    "            self._indexes.on_commit_write(k, val, deleted=False)",
                    "            pass",
                ),
            ),
        ),
        HardTaskSpec(
            task_id="mvcc_07_write_skew_pessimistic_locks",
            kind="feature_impl",
            category="concurrency_locking",
            title="Implement pessimistic row locking via select_for_update to prevent write skew",
            description=(
                "Snapshot isolation alone allows write-skew anomalies across multiple keys. Implement pessimistic "
                "exclusive row locking via `Transaction.select_for_update(key, default=None)` and enforce lock checks "
                "across writes/commits:\n"
                "Requirements:\n"
                "1. `tx.select_for_update(key, default=None)` acquires an exclusive lock on `key` for `tx` and returns "
                "`tx.get(key, default=default)`.\n"
                "2. If `key` is already locked by another active transaction, raise `ConflictError`.\n"
                "3. If `key` has a committed version newer than `tx.snapshot_ts` (`latest_commit_ts(key) > tx.snapshot_ts`), "
                "raise `ConflictError` (stale snapshot cannot lock a concurrently modified row).\n"
                "4. Concurrent `put(key, ...)` or `delete(key)` by another transaction on a locked key must immediately "
                "raise `ConflictError`.\n"
                "5. All locks held by a transaction must be released on `commit()` and `rollback()` (and locks acquired "
                "after a savepoint released on `rollback_to`)."
            ),
            mutations=(
                (
                    "mvccdb/engine.py",
                    "    def select_for_update(self, key: str, default: Any = None) -> Any:\n"
                    "        \"\"\"Acquire exclusive row lock on `key` (preventing write skew) and return current value.\"\"\"\n"
                    "        self._ensure_active()\n"
                    "        self._db._acquire_row_lock(key, self.tx_id, self.snapshot_ts)\n"
                    "        self._locks.add(key)\n"
                    "        return self.get(key, default=default)",
                    "    def select_for_update(self, key: str, default: Any = None) -> Any:\n"
                    "        \"\"\"Acquire exclusive row lock on `key` (preventing write skew) and return current value.\"\"\"\n"
                    "        self._ensure_active()\n"
                    "        return self.get(key, default=default)",
                ),
                (
                    "mvccdb/engine.py",
                    "    def _check_lock_not_held_by_other(self, key: str, tx_id: int) -> None:\n"
                    "        owner = self._row_locks.get(key)\n"
                    "        if owner is not None and owner != tx_id:\n"
                    "            raise ConflictError(f\"Key {key!r} is exclusively locked by tx {owner}\")\n\n"
                    "    def _acquire_row_lock(self, key: str, tx_id: int, snapshot_ts: int) -> None:\n"
                    "        self._check_lock_not_held_by_other(key, tx_id)\n"
                    "        if self._store.latest_commit_ts(key) > snapshot_ts:\n"
                    "            raise ConflictError(f\"Key {key!r} was modified concurrently after snapshot {snapshot_ts}\")\n"
                    "        self._row_locks[key] = tx_id",
                    "    def _check_lock_not_held_by_other(self, key: str, tx_id: int) -> None:\n"
                    "        pass\n\n"
                    "    def _acquire_row_lock(self, key: str, tx_id: int, snapshot_ts: int) -> None:\n"
                    "        pass",
                ),
            ),
        ),
        HardTaskSpec(
            task_id="mvcc_08_scan_range_pagination_and_ttl",
            kind="compound_bug",
            category="range_queries_ttl",
            title="Range scan includes expired keys, treats end bound inclusively, and under-returns on limit",
            description=(
                "Multiple bugs affect `Transaction.scan(prefix=..., start=..., end=..., limit=...)` and TTL expiration:\n"
                "1. Keys whose TTL has elapsed (`now >= expires_at`) are still returned by `get()`/`scan()`.\n"
                "2. `end` bound is evaluated inclusively (`<= end`) instead of half-open `[start, end)`.\n"
                "3. When `limit` is provided, expired or locally-deleted keys within the range consume the limit budget, "
                "causing fewer than `limit` live rows to be returned even when more live keys exist.\n\n"
                "Fix TTL expiration checks and range scan pagination across `types.py`, `mvcc.py`, and `engine.py`."
            ),
            mutations=(
                (
                    "mvccdb/types.py",
                    "    def is_expired(self, now: float) -> bool:\n        return self.expires_at is not None and now >= self.expires_at",
                    "    def is_expired(self, now: float) -> bool:\n        return False",
                ),
                (
                    "mvccdb/engine.py",
                    "            if end is not None and k >= end:\n                continue",
                    "            if end is not None and k > end:\n                continue",
                ),
                (
                    "mvccdb/engine.py",
                    "        for k in all_keys:\n"
                    "            if prefix and not k.startswith(prefix):\n"
                    "                continue\n"
                    "            if start is not None and k < start:\n"
                    "                continue\n"
                    "            if end is not None and k > end:\n"
                    "                continue\n"
                    "            if k in self._delete_buf:\n"
                    "                continue\n"
                    "            if k in self._write_buf:\n"
                    "                val, exp = self._write_buf[k]\n"
                    "                if exp is not None and now >= exp:\n"
                    "                    continue\n"
                    "                results.append((k, copy.deepcopy(val)))\n"
                    "            else:\n"
                    "                found, val = self._db._store.get_visible(k, self.snapshot_ts, now)\n"
                    "                if found:\n"
                    "                    results.append((k, copy.deepcopy(val)))\n"
                    "            if limit is not None and len(results) >= limit:\n"
                    "                break",
                    "        seen = 0\n"
                    "        for k in all_keys:\n"
                    "            if prefix and not k.startswith(prefix):\n"
                    "                continue\n"
                    "            if start is not None and k < start:\n"
                    "                continue\n"
                    "            if end is not None and k > end:\n"
                    "                continue\n"
                    "            seen += 1\n"
                    "            if k not in self._delete_buf:\n"
                    "                if k in self._write_buf:\n"
                    "                    val, exp = self._write_buf[k]\n"
                    "                    if exp is None or now < exp:\n"
                    "                        results.append((k, copy.deepcopy(val)))\n"
                    "                else:\n"
                    "                    found, val = self._db._store.get_visible(k, self.snapshot_ts, now)\n"
                    "                    if found:\n"
                    "                        results.append((k, copy.deepcopy(val)))\n"
                    "            if limit is not None and seen >= limit:\n"
                    "                break",
                ),
            ),
        ),
        HardTaskSpec(
            task_id="mvcc_09_wal_checkpoint_and_replay_order",
            kind="feature_impl",
            category="wal_checkpoint",
            title="Implement WAL checkpointing with monotonic commit_ts preservation across recovery",
            description=(
                "Implement `MVCCDatabase.checkpoint() -> int` and full `CHECKPOINT` frame replay support across "
                "`wal.py` and `engine.py`:\n"
                "Requirements:\n"
                "1. `checkpoint()` must raise `TransactionError` if any transactions are currently active.\n"
                "2. It replaces the WAL buffer with a single compact `CHECKPOINT` frame containing all currently live "
                "(non-deleted, non-expired) committed keys along with their `value`, `expires_at`, and `commit_ts`, "
                "plus the database's current `commit_ts` and latest `tx_id`, returning the count of live keys kept.\n"
                "3. Transactions committed *after* a checkpoint append normal `BEGIN`/`PUT`/`DEL`/`COMMIT` frames after "
                "the `CHECKPOINT` frame.\n"
                "4. `recover_from_wal()` must replay the `CHECKPOINT` frame followed by any subsequent committed "
                "transactions in `commit_ts` order, restoring `current_commit_ts` and `_next_tx_id` so that "
                "first-committer-wins conflict detection and new commits work seamlessly after recovery."
            ),
            mutations=(
                (
                    "mvccdb/wal.py",
                    "            if op == \"CHECKPOINT\":\n"
                    "                cts = int(rec.get(\"commit_ts\", 0))\n"
                    "                if cts > max_commit_ts:\n"
                    "                    max_commit_ts = cts\n"
                    "                committed.append(rec)\n"
                    "            elif op == \"BEGIN\":",
                    "            if op == \"BEGIN\":",
                ),
                (
                    "mvccdb/engine.py",
                    "    def checkpoint(self) -> int:\n"
                    "        \"\"\"Compact WAL into a single CHECKPOINT record of live committed state preserving commit_ts.\"\"\"\n"
                    "        if self._active_txns:\n"
                    "            raise TransactionError(\"Cannot checkpoint while transactions are active\")\n"
                    "        snapshot_items: dict[str, dict[str, Any]] = {}\n"
                    "        for k in self._store.all_keys():\n"
                    "            ver = self._store.get_visible_entry(k, self._commit_ts)\n"
                    "            if ver is not None and not ver.deleted and not ver.is_expired(self.now):\n"
                    "                snapshot_items[k] = {\"value\": ver.value, \"expires_at\": ver.expires_at, \"commit_ts\": ver.commit_ts}\n"
                    "        new_wal = WALLog()\n"
                    "        new_wal.append(\n"
                    "            {\n"
                    "                \"op\": \"CHECKPOINT\",\n"
                    "                \"tx_id\": self._next_tx_id - 1,\n"
                    "                \"commit_ts\": self._commit_ts,\n"
                    "                \"items\": snapshot_items,\n"
                    "            }\n"
                    "        )\n"
                    "        self._wal.replace_bytes(new_wal.raw_bytes())\n"
                    "        return len(snapshot_items)",
                    "    def checkpoint(self) -> int:\n"
                    "        raise NotImplementedError(\"checkpoint not implemented\")",
                ),
                (
                    "mvccdb/engine.py",
                    "            if item[\"op\"] == \"CHECKPOINT\":\n"
                    "                self._store.clear()\n"
                    "                for k, meta in item.get(\"items\", {}).items():\n"
                    "                    self._store.add_version(\n"
                    "                        k,\n"
                    "                        VersionEntry(\n"
                    "                            value=copy.deepcopy(meta[\"value\"]),\n"
                    "                            tx_id=int(item.get(\"tx_id\", 0)),\n"
                    "                            commit_ts=int(meta.get(\"commit_ts\", item[\"commit_ts\"])),\n"
                    "                            deleted=False,\n"
                    "                            expires_at=meta.get(\"expires_at\"),\n"
                    "                        ),\n"
                    "                    )\n"
                    "                replayed += 1\n"
                    "            elif item[\"op\"] == \"TXN\":",
                    "            if item[\"op\"] == \"TXN\":",
                ),
            ),
        ),
        HardTaskSpec(
            task_id="mvcc_10_batch_atomic_upsert_and_cas",
            kind="feature_impl",
            category="atomic_operations",
            title="Implement atomic compare_and_swap and transactional batch_apply with assertion rollback",
            description=(
                "Add two high-level atomic helpers to `MVCCDatabase`:\n"
                "1. `compare_and_swap(key, expected, new_value, *, ttl=None) -> bool`: starts a transaction, reads the "
                "current visible value of `key` (default `None`), and if it equals `expected`, writes `new_value` (with "
                "optional `ttl`), commits, and returns `True`; otherwise rolls back cleanly and returns `False`.\n"
                "2. `batch_apply(ops: list[tuple[...]]) -> int`: executes a list of operations inside a single atomic "
                "transaction and returns the resulting `commit_ts`:\n"
                "   - `('put', key, value)` or `('put', key, value, ttl)`\n"
                "   - `('delete', key)`\n"
                "   - `('assert_eq', key, expected)` — checks current value (including prior ops in the same batch!), "
                "raising `ValueError` on mismatch.\n"
                "   - Any unknown op kind must raise `ValueError`.\n"
                "   - On ANY exception, the entire batch must roll back cleanly (leaving no partial writes, active txns, "
                "or secondary index pollution)."
            ),
            mutations=(
                (
                    "mvccdb/engine.py",
                    "    def compare_and_swap(\n"
                    "        self,\n"
                    "        key: str,\n"
                    "        expected: Any,\n"
                    "        new_value: Any,\n"
                    "        *,\n"
                    "        ttl: float | None = None,\n"
                    "    ) -> bool:\n"
                    "        \"\"\"Atomically set `key` to `new_value` iff current visible value equals `expected`.\"\"\"\n"
                    "        tx = self.begin()\n"
                    "        cur = tx.get(key, default=None)\n"
                    "        if cur != expected:\n"
                    "            tx.rollback()\n"
                    "            return False\n"
                    "        tx.put(key, new_value, ttl=ttl)\n"
                    "        tx.commit()\n"
                    "        return True\n\n"
                    "    def batch_apply(self, ops: list[tuple[Any, ...]]) -> int:\n"
                    "        \"\"\"Atomically execute a batch of ('put', k, v[, ttl]) / ('delete', k) / ('assert_eq', k, expected) ops.\n\n"
                    "        If any op fails or an assertion mismatches, roll back the entire batch and raise `ValueError`.\n"
                    "        \"\"\"\n"
                    "        tx = self.begin()\n"
                    "        try:\n"
                    "            for op in ops:\n"
                    "                kind = op[0]\n"
                    "                if kind == \"put\":\n"
                    "                    ttl = op[3] if len(op) > 3 else None\n"
                    "                    tx.put(op[1], op[2], ttl=ttl)\n"
                    "                elif kind == \"delete\":\n"
                    "                    tx.delete(op[1])\n"
                    "                elif kind == \"assert_eq\":\n"
                    "                    cur = tx.get(op[1], default=None)\n"
                    "                    if cur != op[2]:\n"
                    "                        raise ValueError(f\"Batch assertion failed for {op[1]!r}: expected {op[2]!r}, got {cur!r}\")\n"
                    "                else:\n"
                    "                    raise ValueError(f\"Unsupported batch op: {kind!r}\")\n"
                    "            return tx.commit()\n"
                    "        except Exception:\n"
                    "            if tx.state == TxnState.ACTIVE:\n"
                    "                tx.rollback()\n"
                    "            raise",
                    "    def compare_and_swap(\n"
                    "        self,\n"
                    "        key: str,\n"
                    "        expected: Any,\n"
                    "        new_value: Any,\n"
                    "        *,\n"
                    "        ttl: float | None = None,\n"
                    "    ) -> bool:\n"
                    "        raise NotImplementedError(\"compare_and_swap not implemented\")\n\n"
                    "    def batch_apply(self, ops: list[tuple[Any, ...]]) -> int:\n"
                    "        raise NotImplementedError(\"batch_apply not implemented\")",
                ),
            ),
        ),
    ),
)
