"""Held-Out Hard SWE Repo 2: `hard_git_vcs` — Content-Addressed VCS with 3-Way Merge, Diff & History.

7 interconnected source modules (~750 LOC) + passing `tests/test_smoke.py` + 10 genuinely hard
multi-file tasks (5 compound cross-module bugs + 5 multi-file feature specs).
"""

from __future__ import annotations

from swe_hard.schema import HardRepoBlueprint, HardTaskSpec

_FILES: dict[str, str] = {
    "minigit/__init__.py": (
        "from .objects import Blob, Tree, Commit, ObjectStore\n"
        "from .diff import DiffOp, PatchError, diff_lines, unified_diff, apply_patch\n"
        "from .merge import MergeResult, merge3\n"
        "from .refs import AmbiguousRefError, RefError, RefStore\n"
        "from .history import find_lca, is_ancestor, commit_log\n"
        "from .repo import DirtyWorktreeError, MergeConflictError, Repository\n\n"
        "__all__ = [\n"
        "    'Blob', 'Tree', 'Commit', 'ObjectStore',\n"
        "    'DiffOp', 'PatchError', 'diff_lines', 'unified_diff', 'apply_patch',\n"
        "    'MergeResult', 'merge3', 'AmbiguousRefError', 'RefError', 'RefStore',\n"
        "    'find_lca', 'is_ancestor', 'commit_log',\n"
        "    'DirtyWorktreeError', 'MergeConflictError', 'Repository',\n"
        "]\n"
    ),
    "minigit/objects.py": '''from __future__ import annotations
from dataclasses import dataclass
import hashlib
import json
from typing import Any


def _sha256(kind: str, payload: bytes) -> str:
    h = hashlib.sha256()
    h.update(f"{kind} {len(payload)}\\0".encode("utf-8"))
    h.update(payload)
    return h.hexdigest()


@dataclass(frozen=True)
class Blob:
    content: str
    oid: str = ""

    def __post_init__(self) -> None:
        if not self.oid:
            object.__setattr__(self, "oid", _sha256("blob", self.content.encode("utf-8")))


@dataclass(frozen=True)
class Tree:
    entries: tuple[tuple[str, str], ...]  # sorted (path, blob_oid)
    oid: str = ""

    def __post_init__(self) -> None:
        norm = tuple(sorted(self.entries))
        object.__setattr__(self, "entries", norm)
        if not self.oid:
            raw = json.dumps(norm, separators=(",", ":")).encode("utf-8")
            object.__setattr__(self, "oid", _sha256("tree", raw))

    def to_dict(self) -> dict[str, str]:
        return dict(self.entries)


@dataclass(frozen=True)
class Commit:
    tree_oid: str
    parents: tuple[str, ...]
    message: str
    author: str = "dev"
    timestamp: int = 0
    oid: str = ""

    def __post_init__(self) -> None:
        if not self.oid:
            body = json.dumps(
                {
                    "tree": self.tree_oid,
                    "parents": list(self.parents),
                    "message": self.message,
                    "author": self.author,
                    "timestamp": self.timestamp,
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
            object.__setattr__(self, "oid", _sha256("commit", body))


class ObjectStore:
    """In-memory content-addressed store for Blobs, Trees, and Commits."""

    def __init__(self) -> None:
        self._objects: dict[str, Any] = {}

    def put(self, obj: Blob | Tree | Commit) -> str:
        self._objects[obj.oid] = obj
        return obj.oid

    def get(self, oid: str) -> Blob | Tree | Commit:
        if oid not in self._objects:
            raise KeyError(f"Unknown object id: {oid}")
        return self._objects[oid]

    def has(self, oid: str) -> bool:
        return oid in self._objects

    def matching_prefix(self, prefix: str, *, kind: type | None = None) -> list[str]:
        out: list[str] = []
        for oid, obj in self._objects.items():
            if oid.startswith(prefix) and (kind is None or isinstance(obj, kind)):
                out.append(oid)
        return sorted(out)

    def read_tree_files(self, tree_oid: str) -> dict[str, str]:
        tree = self.get(tree_oid)
        assert isinstance(tree, Tree)
        out: dict[str, str] = {}
        for path, blob_oid in tree.entries:
            blob = self.get(blob_oid)
            assert isinstance(blob, Blob)
            out[path] = blob.content
        return out
''',
    "minigit/diff.py": r'''from __future__ import annotations
from dataclasses import dataclass
import re


class PatchError(Exception):
    """Raised when a unified diff patch cannot be applied cleanly."""


@dataclass(frozen=True)
class DiffOp:
    tag: str  # "equal" | "delete" | "insert"
    line: str
    old_idx: int | None
    new_idx: int | None


def _lcs_table(a: list[str], b: list[str]) -> list[list[int]]:
    n, m = len(a), len(b)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        row_i = dp[i]
        row_next = dp[i + 1]
        ai = a[i]
        for j in range(m - 1, -1, -1):
            if ai == b[j]:
                row_i[j] = row_next[j + 1] + 1
            else:
                v1 = row_next[j]
                v2 = row_i[j + 1]
                row_i[j] = v1 if v1 >= v2 else v2
    return dp


def diff_lines(old_lines: list[str], new_lines: list[str]) -> list[DiffOp]:
    """Compute minimal LCS line-level diff script between old_lines and new_lines."""
    dp = _lcs_table(old_lines, new_lines)
    ops: list[DiffOp] = []
    i = j = 0
    n, m = len(old_lines), len(new_lines)
    while i < n and j < m:
        if old_lines[i] == new_lines[j]:
            ops.append(DiffOp("equal", old_lines[i], i, j))
            i += 1
            j += 1
        elif dp[i + 1][j] >= dp[i][j + 1]:
            ops.append(DiffOp("delete", old_lines[i], i, None))
            i += 1
        else:
            ops.append(DiffOp("insert", new_lines[j], None, j))
            j += 1
    while i < n:
        ops.append(DiffOp("delete", old_lines[i], i, None))
        i += 1
    while j < m:
        ops.append(DiffOp("insert", new_lines[j], None, j))
        j += 1
    return ops


def unified_diff(
    old_text: str,
    new_text: str,
    *,
    fromfile: str = "a/file",
    tofile: str = "b/file",
    context: int = 3,
) -> str:
    """Produce standard unified diff output with @@ -old_start,old_len +new_start,new_len @@ headers."""
    old_lines = old_text.splitlines()
    new_lines = new_text.splitlines()
    ops = diff_lines(old_lines, new_lines)
    change_indices = [idx for idx, op in enumerate(ops) if op.tag != "equal"]
    if not change_indices:
        return ""

    # Group nearby changes into hunks within 2 * context
    groups: list[tuple[int, int]] = []
    g_start = max(0, change_indices[0] - context)
    g_end = min(len(ops) - 1, change_indices[0] + context)
    for ci in change_indices[1:]:
        lo = max(0, ci - context)
        hi = min(len(ops) - 1, ci + context)
        if lo <= g_end + 1:
            g_end = max(g_end, hi)
        else:
            groups.append((g_start, g_end))
            g_start, g_end = lo, hi
    groups.append((g_start, g_end))

    out: list[str] = [f"--- {fromfile}", f"+++ {tofile}"]
    for s, e in groups:
        chunk = ops[s : e + 1]
        old_count = sum(1 for op in chunk if op.tag in ("equal", "delete"))
        new_count = sum(1 for op in chunk if op.tag in ("equal", "insert"))
        # Determine 1-based start line numbers (0 if count == 0 and inserted at start)
        first_old = next((op.old_idx for op in chunk if op.old_idx is not None), None)
        first_new = next((op.new_idx for op in chunk if op.new_idx is not None), None)
        if first_old is not None:
            old_start = first_old + 1
        else:
            prev_old = next((ops[k].old_idx for k in range(s - 1, -1, -1) if ops[k].old_idx is not None), -1)
            old_start = prev_old + 1
        if first_new is not None:
            new_start = first_new + 1
        else:
            prev_new = next((ops[k].new_idx for k in range(s - 1, -1, -1) if ops[k].new_idx is not None), -1)
            new_start = prev_new + 1

        out.append(f"@@ -{old_start},{old_count} +{new_start},{new_count} @@")
        for op in chunk:
            prefix = " " if op.tag == "equal" else ("-" if op.tag == "delete" else "+")
            out.append(f"{prefix}{op.line}")
    return "\n".join(out) + "\n"


_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def apply_patch(original_text: str, patch_text: str) -> str:
    """Apply a unified diff patch strictly validating context and deleted lines across multiple hunks."""
    if not patch_text.strip():
        return original_text
    orig_lines = original_text.splitlines()
    patch_lines = patch_text.splitlines()
    had_trailing_nl = original_text.endswith("\n")

    hunks: list[tuple[int, int, int, int, list[str]]] = []
    i = 0
    while i < len(patch_lines):
        ln = patch_lines[i]
        m = _HUNK_RE.match(ln)
        if not m:
            i += 1
            continue
        old_s = int(m.group(1))
        old_c = int(m.group(2)) if m.group(2) is not None else 1
        new_s = int(m.group(3))
        new_c = int(m.group(4)) if m.group(4) is not None else 1
        i += 1
        body: list[str] = []
        while i < len(patch_lines) and not _HUNK_RE.match(patch_lines[i]):
            if patch_lines[i].startswith((" ", "-", "+")):
                body.append(patch_lines[i])
            i += 1
        hunks.append((old_s, old_c, new_s, new_c, body))

    if not hunks:
        raise PatchError("No valid unified diff hunks found")

    result: list[str] = []
    cursor = 0  # 0-based index in orig_lines
    for old_s, old_c, _new_s, _new_c, body in hunks:
        # Target 0-based start index in orig_lines
        target_idx = old_s if old_c == 0 else old_s - 1
        if target_idx < cursor or target_idx > len(orig_lines):
            raise PatchError(f"Hunk out of range at line {old_s}")
        result.extend(orig_lines[cursor:target_idx])
        cursor = target_idx
        for bl in body:
            tag, text = bl[0], bl[1:]
            if tag == " ":
                if cursor >= len(orig_lines) or orig_lines[cursor] != text:
                    raise PatchError(f"Context mismatch at line {cursor + 1}: expected {text!r}")
                result.append(orig_lines[cursor])
                cursor += 1
            elif tag == "-":
                if cursor >= len(orig_lines) or orig_lines[cursor] != text:
                    raise PatchError(f"Deletion mismatch at line {cursor + 1}: expected {text!r}")
                cursor += 1
            elif tag == "+":
                result.append(text)
    result.extend(orig_lines[cursor:])
    if not result:
        return ""
    return "\n".join(result) + ("\n" if had_trailing_nl or original_text == "" else "")
''',
    "minigit/merge.py": r'''from __future__ import annotations
from dataclasses import dataclass
from .diff import diff_lines


@dataclass(frozen=True)
class MergeResult:
    content: str
    has_conflicts: bool
    conflict_count: int


def _extract_changes(base: list[str], side: list[str]) -> list[tuple[int, int, list[str]]]:
    """Extract sorted non-overlapping change blocks `(b_start, b_end, replacement_lines)` relative to base."""
    ops = diff_lines(base, side)
    changes: list[tuple[int, int, list[str]]] = []
    b_pos = 0
    idx = 0
    n = len(ops)
    while idx < n:
        if ops[idx].tag == "equal":
            b_pos += 1
            idx += 1
            continue
        b_start = b_pos
        repl: list[str] = []
        while idx < n and ops[idx].tag != "equal":
            if ops[idx].tag == "delete":
                b_pos += 1
            else:
                repl.append(ops[idx].line)
            idx += 1
        changes.append((b_start, b_pos, repl))
    return changes


def _apply_region(
    base: list[str],
    changes: list[tuple[int, int, list[str]]],
    r_start: int,
    r_end: int,
) -> list[str]:
    """Reconstruct what a branch produces for base slice `[r_start, r_end)`."""
    out: list[str] = []
    pos = r_start
    for cs, ce, repl in changes:
        if cs > pos:
            out.extend(base[pos:cs])
        out.extend(repl)
        pos = ce
    if pos < r_end:
        out.extend(base[pos:r_end])
    return out


def merge3(
    base_text: str,
    ours_text: str,
    theirs_text: str,
    *,
    label_ours: str = "HEAD",
    label_theirs: str = "MERGE",
) -> MergeResult:
    """Perform a 3-way line merge of `ours_text` and `theirs_text` against `base_text`.

    - Non-overlapping edits merge cleanly.
    - Overlapping edits that produce identical lines resolve cleanly without conflict.
    - Differing overlapping/same-point edits produce Git conflict markers:
      `<<<<<<< {label_ours}`, `=======`, `>>>>>>> {label_theirs}`.
    """
    if ours_text == theirs_text:
        return MergeResult(content=ours_text, has_conflicts=False, conflict_count=0)
    if ours_text == base_text:
        return MergeResult(content=theirs_text, has_conflicts=False, conflict_count=0)
    if theirs_text == base_text:
        return MergeResult(content=ours_text, has_conflicts=False, conflict_count=0)

    base = base_text.splitlines()
    ours = ours_text.splitlines()
    theirs = theirs_text.splitlines()
    trailing_nl = (
        ours_text.endswith("\n") or theirs_text.endswith("\n") or base_text.endswith("\n")
    )

    ours_ch = _extract_changes(base, ours)
    theirs_ch = _extract_changes(base, theirs)

    # Merge overlapping intervals from both sides into unified conflict/clean clusters
    tagged: list[tuple[int, int, str, list[str]]] = []
    for s, e, r in ours_ch:
        tagged.append((s, e, "ours", r))
    for s, e, r in theirs_ch:
        tagged.append((s, e, "theirs", r))
    tagged.sort(key=lambda x: (x[0], x[1], 0 if x[2] == "ours" else 1))

    clusters: list[tuple[int, int, list[tuple[int, int, list[str]]], list[tuple[int, int, list[str]]]]] = []
    for s, e, side, repl in tagged:
        if not clusters:
            clusters.append((s, e, [(s, e, repl)] if side == "ours" else [], [(s, e, repl)] if side == "theirs" else []))
            continue
        cs, ce, oc, tc = clusters[-1]
        # Pure insertions at the exact same point (s == e == cs == ce) or overlapping spans overlap!
        overlaps = (s < ce) or (s == ce and (s == e or cs == ce))
        if overlaps:
            new_e = max(ce, e)
            if side == "ours":
                oc.append((s, e, repl))
            else:
                tc.append((s, e, repl))
            clusters[-1] = (cs, new_e, oc, tc)
        else:
            clusters.append((s, e, [(s, e, repl)] if side == "ours" else [], [(s, e, repl)] if side == "theirs" else []))

    out_lines: list[str] = []
    conflicts = 0
    pos = 0
    for cs, ce, oc, tc in clusters:
        if cs > pos:
            out_lines.extend(base[pos:cs])
        if oc and not tc:
            out_lines.extend(_apply_region(base, oc, cs, ce))
        elif tc and not oc:
            out_lines.extend(_apply_region(base, tc, cs, ce))
        else:
            o_lines = _apply_region(base, oc, cs, ce)
            t_lines = _apply_region(base, tc, cs, ce)
            if o_lines == t_lines:
                out_lines.extend(o_lines)
            else:
                conflicts += 1
                out_lines.append(f"<<<<<<< {label_ours}")
                out_lines.extend(o_lines)
                out_lines.append("=======")
                out_lines.extend(t_lines)
                out_lines.append(f">>>>>>> {label_theirs}")
        pos = ce

    if pos < len(base):
        out_lines.extend(base[pos:])

    if not out_lines:
        content = ""
    else:
        content = "\n".join(out_lines) + ("\n" if trailing_nl else "")
    return MergeResult(content=content, has_conflicts=conflicts > 0, conflict_count=conflicts)
''',
    "minigit/refs.py": '''from __future__ import annotations
import re
from .objects import Commit, ObjectStore


class RefError(Exception):
    """Raised when a branch, tag, or commit reference cannot be resolved."""


class AmbiguousRefError(RefError):
    """Raised when an abbreviated commit hash matches multiple commits."""


_TILDE_RE = re.compile(r"^(.+?)~(\\d+)$")


class RefStore:
    """Manages symbolic HEAD (branch or detached), local branches, and ref resolution."""

    def __init__(self, default_branch: str = "main") -> None:
        self.branches: dict[str, str | None] = {default_branch: None}
        self.head_branch: str | None = default_branch
        self.detached_oid: str | None = None

    @property
    def is_detached(self) -> bool:
        return self.head_branch is None

    def head_oid(self) -> str | None:
        if self.head_branch is not None:
            return self.branches.get(self.head_branch)
        return self.detached_oid

    def update_head(self, oid: str) -> None:
        if self.head_branch is not None:
            self.branches[self.head_branch] = oid
        else:
            self.detached_oid = oid

    def create_branch(self, name: str, target_oid: str) -> None:
        if name in self.branches:
            raise RefError(f"Branch already exists: {name}")
        self.branches[name] = target_oid

    def checkout_branch(self, name: str) -> str | None:
        if name not in self.branches:
            raise RefError(f"Unknown branch: {name}")
        self.head_branch = name
        self.detached_oid = None
        return self.branches[name]

    def checkout_detached(self, oid: str) -> None:
        self.head_branch = None
        self.detached_oid = oid

    def resolve(self, ref: str, store: ObjectStore) -> str:
        """Resolve 'HEAD', branch names, 'ref~N' first-parent ancestry, or unique commit hash prefix."""
        steps = 0
        base_ref = ref.strip()
        while True:
            m = _TILDE_RE.match(base_ref)
            if not m:
                break
            base_ref = m.group(1)
            steps += int(m.group(2))

        if base_ref == "HEAD":
            oid = self.head_oid()
            if oid is None:
                raise RefError("HEAD does not point to any commit yet")
        elif base_ref in self.branches:
            oid = self.branches[base_ref]
            if oid is None:
                raise RefError(f"Branch {base_ref!r} has no commits yet")
        else:
            matches = store.matching_prefix(base_ref, kind=Commit)
            if not matches:
                raise RefError(f"Unknown reference: {ref!r}")
            if len(matches) > 1:
                raise AmbiguousRefError(f"Ambiguous commit prefix {base_ref!r}: {matches[:3]}")
            oid = matches[0]

        cur = oid
        for _ in range(steps):
            commit = store.get(cur)
            assert isinstance(commit, Commit)
            if not commit.parents:
                raise RefError(f"Cannot step past root commit resolving {ref!r}")
            cur = commit.parents[0]  # Always follow first-parent for ~N
        return cur
''',
    "minigit/history.py": '''from __future__ import annotations
from collections import deque
from .objects import Commit, ObjectStore


def ancestors_with_depth(oid: str, store: ObjectStore) -> dict[str, int]:
    """Return mapping `ancestor_oid -> shortest distance from oid` following ALL parents."""
    dist: dict[str, int] = {oid: 0}
    q: deque[str] = deque([oid])
    while q:
        cur = q.popleft()
        d = dist[cur]
        commit = store.get(cur)
        assert isinstance(commit, Commit)
        for p in commit.parents:
            if p not in dist:
                dist[p] = d + 1
                q.append(p)
    return dist


def is_ancestor(maybe_anc: str, desc: str, store: ObjectStore) -> bool:
    """Return True iff `maybe_anc` is an ancestor of (or equal to) `desc`."""
    return maybe_anc in ancestors_with_depth(desc, store)


def find_lca(oid_a: str, oid_b: str, store: ObjectStore) -> str | None:
    """Find the lowest (most recent) common ancestor of two commits in a DAG.

    Filters out common ancestors that are strictly ancestors of another common ancestor,
    breaking criss-cross ties by smallest combined distance then commit timestamp.
    """
    anc_a = ancestors_with_depth(oid_a, store)
    anc_b = ancestors_with_depth(oid_b, store)
    common = set(anc_a.keys()) & set(anc_b.keys())
    if not common:
        return None

    # Exclude any common ancestor `x` that is an ancestor of another common ancestor `y`
    maximal: list[str] = []
    for c in common:
        shadowed = False
        for other in common:
            if other != c and is_ancestor(c, other, store):
                shadowed = True
                break
        if not shadowed:
            maximal.append(c)

    maximal.sort(
        key=lambda cid: (
            anc_a[cid] + anc_b[cid],
            -store.get(cid).timestamp,  # type: ignore[union-attr]
            cid,
        )
    )
    return maximal[0]


def commit_log(start_oid: str | None, store: ObjectStore) -> list[Commit]:
    """Return deduplicated commits reachable from start_oid in reverse chronological / topological order."""
    if start_oid is None:
        return []
    visited: set[str] = set()
    q: deque[str] = deque([start_oid])
    commits: list[Commit] = []
    while q:
        cid = q.popleft()
        if cid in visited:
            continue
        visited.add(cid)
        c = store.get(cid)
        assert isinstance(c, Commit)
        commits.append(c)
        for p in c.parents:
            if p not in visited:
                q.append(p)
    commits.sort(key=lambda c: (-c.timestamp, c.oid))
    return commits
''',
    "minigit/repo.py": '''from __future__ import annotations
from typing import Any
from .history import commit_log, find_lca, is_ancestor
from .merge import merge3
from .objects import Blob, Commit, ObjectStore, Tree
from .refs import RefError, RefStore


class DirtyWorktreeError(Exception):
    """Raised when checkout would overwrite uncommitted changes."""


class MergeConflictError(Exception):
    """Raised when a merge, cherry-pick, or revert produces unresolved conflicts."""

    def __init__(self, message: str, conflicted_paths: list[str]) -> None:
        super().__init__(message)
        self.conflicted_paths = sorted(conflicted_paths)


class Repository:
    """In-memory Git-like repository supporting index, branches, 3-way merge, cherry-pick, revert, reset."""

    def __init__(self, default_branch: str = "main") -> None:
        self.store = ObjectStore()
        self.refs = RefStore(default_branch=default_branch)
        self.working: dict[str, str] = {}
        self.index: dict[str, str] = {}  # path -> blob_oid
        self._clock = 0

    def _next_ts(self) -> int:
        self._clock += 1
        return self._clock

    def _head_tree_dict(self) -> dict[str, str]:
        hid = self.refs.head_oid()
        if hid is None:
            return {}
        commit = self.store.get(hid)
        assert isinstance(commit, Commit)
        tree = self.store.get(commit.tree_oid)
        assert isinstance(tree, Tree)
        return tree.to_dict()

    def _commit_files(self, oid: str) -> dict[str, str]:
        commit = self.store.get(oid)
        assert isinstance(commit, Commit)
        return self.store.read_tree_files(commit.tree_oid)

    def write_file(self, path: str, content: str) -> None:
        self.working[path] = content

    def remove_file(self, path: str, *, cached: bool = False) -> None:
        self.index.pop(path, None)
        if not cached:
            self.working.pop(path, None)

    def add(self, path: str) -> str:
        if path in self.working:
            oid = self.store.put(Blob(self.working[path]))
            self.index[path] = oid
            return oid
        if path in self.index:
            del self.index[path]
            return ""
        raise FileNotFoundError(f"Path not in working tree: {path}")

    def status(self) -> dict[str, list[str]]:
        """Classify files across HEAD vs Index (staged) and Index vs Working Tree (unstaged/untracked)."""
        head_tree = self._head_tree_dict()
        staged_added: list[str] = []
        staged_modified: list[str] = []
        staged_deleted: list[str] = []
        unstaged_modified: list[str] = []
        unstaged_deleted: list[str] = []
        untracked: list[str] = []

        # Compare HEAD vs Index
        for path in sorted(set(head_tree.keys()) | set(self.index.keys())):
            h_oid = head_tree.get(path)
            i_oid = self.index.get(path)
            if h_oid is None and i_oid is not None:
                staged_added.append(path)
            elif h_oid is not None and i_oid is None:
                staged_deleted.append(path)
            elif h_oid != i_oid:
                staged_modified.append(path)

        # Compare Index vs Working Tree
        for path in sorted(set(self.index.keys()) | set(self.working.keys())):
            i_oid = self.index.get(path)
            if i_oid is None:
                untracked.append(path)
            elif path not in self.working:
                unstaged_deleted.append(path)
            else:
                w_oid = Blob(self.working[path]).oid
                if w_oid != i_oid:
                    unstaged_modified.append(path)

        return {
            "staged_added": staged_added,
            "staged_modified": staged_modified,
            "staged_deleted": staged_deleted,
            "unstaged_modified": unstaged_modified,
            "unstaged_deleted": unstaged_deleted,
            "untracked": untracked,
        }

    def commit(self, message: str, *, author: str = "dev", extra_parents: tuple[str, ...] = ()) -> str:
        tree_oid = self.store.put(Tree(tuple(self.index.items())))
        hid = self.refs.head_oid()
        parents = ((hid,) if hid is not None else ()) + extra_parents
        cid = self.store.put(
            Commit(tree_oid=tree_oid, parents=parents, message=message, author=author, timestamp=self._next_ts())
        )
        self.refs.update_head(cid)
        return cid

    def branch(self, name: str, start_ref: str = "HEAD") -> str:
        target = self.refs.resolve(start_ref, self.store)
        self.refs.create_branch(name, target)
        return target

    def checkout(self, target: str, *, force: bool = False) -> str:
        """Switch to a branch name or detached commit ref, guarding against clobbering dirty files."""
        is_branch = target in self.refs.branches
        target_oid = self.refs.resolve(target, self.store)
        target_files = self._commit_files(target_oid)
        cur_tree = self._head_tree_dict()

        if not force:
            st = self.status()
            dirty = (
                set(st["staged_added"])
                | set(st["staged_modified"])
                | set(st["staged_deleted"])
                | set(st["unstaged_modified"])
                | set(st["unstaged_deleted"])
            )
            # Any dirty path that differs between current HEAD and target commit would be clobbered!
            for p in dirty:
                cur_oid = cur_tree.get(p)
                tgt_oid = Blob(target_files[p]).oid if p in target_files else None
                if cur_oid != tgt_oid:
                    raise DirtyWorktreeError(f"Local changes to {p!r} would be overwritten by checkout")
            # Untracked file that would be overwritten by target commit
            for p in st["untracked"]:
                if p in target_files:
                    raise DirtyWorktreeError(f"Untracked file {p!r} would be overwritten by checkout")

        # Remove tracked files not in target commit, preserve untracked files
        for p in list(cur_tree.keys()):
            if p not in target_files:
                self.working.pop(p, None)
        new_index: dict[str, str] = {}
        for p, content in target_files.items():
            self.working[p] = content
            new_index[p] = self.store.put(Blob(content))
        self.index = new_index

        if is_branch:
            self.refs.checkout_branch(target)
        else:
            self.refs.checkout_detached(target_oid)
        return target_oid

    def _three_way_tree_merge(
        self,
        base_files: dict[str, str],
        ours_files: dict[str, str],
        theirs_files: dict[str, str],
        *,
        label_ours: str,
        label_theirs: str,
    ) -> tuple[dict[str, str], list[str]]:
        merged: dict[str, str] = {}
        conflicts: list[str] = []
        all_paths = sorted(set(base_files) | set(ours_files) | set(theirs_files))
        for p in all_paths:
            b = base_files.get(p)
            o = ours_files.get(p)
            t = theirs_files.get(p)
            if o == t:
                if o is not None:
                    merged[p] = o
            elif o == b:
                if t is not None:
                    merged[p] = t
            elif t == b:
                if o is not None:
                    merged[p] = o
            elif b is None:
                # Add/add conflict (both added same path with different contents)
                assert o is not None and t is not None
                res = merge3("", o, t, label_ours=label_ours, label_theirs=label_theirs)
                merged[p] = res.content
                conflicts.append(p)
            elif o is None or t is None:
                # Delete/modify conflict: keep the modified version AND flag conflict!
                kept = o if o is not None else t
                assert kept is not None
                merged[p] = kept
                conflicts.append(p)
            else:
                res = merge3(b, o, t, label_ours=label_ours, label_theirs=label_theirs)
                merged[p] = res.content
                if res.has_conflicts:
                    conflicts.append(p)
        return merged, conflicts

    def _apply_merged_files(self, merged: dict[str, str], prev_paths: set[str]) -> None:
        for p in prev_paths:
            if p not in merged:
                self.working.pop(p, None)
                self.index.pop(p, None)
        for p, content in merged.items():
            self.working[p] = content
            self.index[p] = self.store.put(Blob(content))

    def merge(self, other_ref: str, *, message: str | None = None) -> str:
        """Merge `other_ref` into current HEAD (fast-forward if possible, else 3-way merge)."""
        ours_oid = self.refs.head_oid()
        if ours_oid is None:
            raise RefError("Cannot merge with no HEAD commit")
        theirs_oid = self.refs.resolve(other_ref, self.store)

        if ours_oid == theirs_oid or is_ancestor(theirs_oid, ours_oid, self.store):
            return ours_oid

        # Fast-forward when ours is an ancestor of theirs
        if is_ancestor(ours_oid, theirs_oid, self.store):
            target_files = self._commit_files(theirs_oid)
            self._apply_merged_files(target_files, set(self._head_tree_dict().keys()))
            self.refs.update_head(theirs_oid)
            return theirs_oid

        lca_oid = find_lca(ours_oid, theirs_oid, self.store)
        base_files = self._commit_files(lca_oid) if lca_oid else {}
        ours_files = self._commit_files(ours_oid)
        theirs_files = self._commit_files(theirs_oid)

        merged, conflicts = self._three_way_tree_merge(
            base_files,
            ours_files,
            theirs_files,
            label_ours=self.refs.head_branch or "HEAD",
            label_theirs=other_ref,
        )
        self._apply_merged_files(merged, set(ours_files.keys()))
        if conflicts:
            raise MergeConflictError(f"Merge conflict in {conflicts}", conflicts)
        msg = message or f"Merge {other_ref}"
        return self.commit(msg, extra_parents=(theirs_oid,))

    def cherry_pick(self, ref: str) -> str:
        """Apply changes introduced by single-parent commit `ref` onto current HEAD."""
        ours_oid = self.refs.head_oid()
        if ours_oid is None:
            raise RefError("Cannot cherry-pick with no HEAD commit")
        target_oid = self.refs.resolve(ref, self.store)
        target_commit = self.store.get(target_oid)
        assert isinstance(target_commit, Commit)
        if len(target_commit.parents) != 1:
            raise ValueError("cherry_pick requires a commit with exactly one parent")
        parent_oid = target_commit.parents[0]

        base_files = self._commit_files(parent_oid)
        ours_files = self._commit_files(ours_oid)
        theirs_files = self._commit_files(target_oid)

        merged, conflicts = self._three_way_tree_merge(
            base_files,
            ours_files,
            theirs_files,
            label_ours=self.refs.head_branch or "HEAD",
            label_theirs=target_oid[:8],
        )
        self._apply_merged_files(merged, set(ours_files.keys()))
        if conflicts:
            raise MergeConflictError(f"Cherry-pick conflict in {conflicts}", conflicts)
        return self.commit(target_commit.message)

    def revert(self, ref: str) -> str:
        """Create a new commit that reverses the changes introduced by single-parent commit `ref`."""
        ours_oid = self.refs.head_oid()
        if ours_oid is None:
            raise RefError("Cannot revert with no HEAD commit")
        target_oid = self.refs.resolve(ref, self.store)
        target_commit = self.store.get(target_oid)
        assert isinstance(target_commit, Commit)
        if len(target_commit.parents) != 1:
            raise ValueError("revert requires a commit with exactly one parent")
        parent_oid = target_commit.parents[0]

        # Inverse 3-way merge: base = target, ours = HEAD, theirs = target's parent!
        base_files = self._commit_files(target_oid)
        ours_files = self._commit_files(ours_oid)
        theirs_files = self._commit_files(parent_oid)

        merged, conflicts = self._three_way_tree_merge(
            base_files,
            ours_files,
            theirs_files,
            label_ours=self.refs.head_branch or "HEAD",
            label_theirs=f"parent of {target_oid[:8]}",
        )
        self._apply_merged_files(merged, set(ours_files.keys()))
        if conflicts:
            raise MergeConflictError(f"Revert conflict in {conflicts}", conflicts)
        return self.commit(f'Revert "{target_commit.message}"')

    def reset(self, ref: str, *, mode: str = "mixed") -> str:
        """Reset current HEAD to `ref` using 'soft', 'mixed', or 'hard' mode."""
        if mode not in ("soft", "mixed", "hard"):
            raise ValueError(f"Unsupported reset mode: {mode!r}")
        target_oid = self.refs.resolve(ref, self.store)
        old_tracked = set(self._head_tree_dict().keys()) | set(self.index.keys())
        target_files = self._commit_files(target_oid)
        self.refs.update_head(target_oid)

        if mode in ("mixed", "hard"):
            self.index = {p: self.store.put(Blob(c)) for p, c in target_files.items()}
        if mode == "hard":
            for p in old_tracked:
                if p not in target_files:
                    self.working.pop(p, None)
            for p, c in target_files.items():
                self.working[p] = c
        return target_oid

    def log(self, ref: str = "HEAD") -> list[Commit]:
        oid = self.refs.resolve(ref, self.store)
        return commit_log(oid, self.store)
''',
    "tests/test_smoke.py": '''from minigit import Repository


def test_smoke_init_add_commit_log():
    repo = Repository()
    repo.write_file("README.md", "hello\\n")
    repo.add("README.md")
    c1 = repo.commit("initial commit")
    assert len(repo.log()) == 1
    assert repo.log()[0].oid == c1
    assert repo.working["README.md"] == "hello\\n"
''',
}

_HIDDEN_TESTS: dict[str, str] = {
    "tests/test_hidden.py": r'''import pytest
from minigit import (
    AmbiguousRefError,
    DirtyWorktreeError,
    MergeConflictError,
    PatchError,
    Repository,
    apply_patch,
    find_lca,
    is_ancestor,
    merge3,
    unified_diff,
)


def test_merge3_nonoverlapping_identical_and_conflicts():
    base = "a\nb\nc\nd\ne\n"
    ours = "A\nb\nc\nd\ne\n"
    theirs = "a\nb\nc\nd\nE\n"
    r1 = merge3(base, ours, theirs)
    assert not r1.has_conflicts and r1.content == "A\nb\nc\nd\nE\n"

    # Identical overlapping edits resolve cleanly without conflict!
    r2 = merge3("x\ny\n", "X\ny\n", "X\ny\n")
    assert not r2.has_conflicts and r2.content == "X\ny\n"

    # Identical edit in one hunk + different non-overlapping edit in another
    r3 = merge3("1\n2\n3\n4\n", "ONE\n2\n3\n4\n", "ONE\n2\n3\nFOUR\n")
    assert not r3.has_conflicts and r3.content == "ONE\n2\n3\nFOUR\n"

    # True conflict + non-overlapping change after conflict must BOTH be preserved!
    r4 = merge3(
        "h1\nmid\ntail\nend\n",
        "h1\nOURS\ntail\nend\n",
        "h1\nTHEIRS\ntail\nEND2\n",
        label_ours="main",
        label_theirs="feat",
    )
    assert r4.has_conflicts and r4.conflict_count == 1
    assert r4.content == "h1\n<<<<<<< main\nOURS\n=======\nTHEIRS\n>>>>>>> feat\ntail\nEND2\n"

    # Concurrent insertions at EOF conflict cleanly
    r5 = merge3("a\n", "a\nours_eof\n", "a\ntheirs_eof\n")
    assert r5.has_conflicts and "ours_eof" in r5.content and "theirs_eof" in r5.content


def test_lca_repeated_diamond_merges_and_is_ancestor():
    repo = Repository()
    repo.write_file("f.txt", "1\n2\n3\n")
    repo.add("f.txt")
    c0 = repo.commit("c0")
    repo.branch("feat")

    # main edits line 1
    repo.write_file("f.txt", "1M\n2\n3\n")
    repo.add("f.txt")
    c1 = repo.commit("m1")

    # feat edits line 3
    repo.checkout("feat")
    repo.write_file("f.txt", "1\n2\n3F\n")
    repo.add("f.txt")
    c2 = repo.commit("f1")

    # Merge feat into main -> M1
    repo.checkout("main")
    m1 = repo.merge("feat")
    assert is_ancestor(c2, m1, repo.store) is True
    assert is_ancestor(c1, m1, repo.store) is True

    # Both advance again; LCA(main, feat) MUST be c2 (NOT c0!)
    repo.write_file("f.txt", "1M2\n2\n3F\n")
    repo.add("f.txt")
    m2 = repo.commit("m2")

    repo.checkout("feat")
    repo.write_file("f.txt", "1\n2F\n3F\n")
    repo.add("f.txt")
    f2 = repo.commit("f2")

    assert find_lca(m2, f2, repo.store) == c2
    repo.checkout("main")
    m3 = repo.merge("feat")
    assert repo.working["f.txt"] == "1M2\n2F\n3F\n"
    assert len(repo.store.get(m3).parents) == 2


def test_tree_merge_delete_modify_and_add_add_conflicts():
    repo = Repository()
    repo.write_file("a.txt", "base\n")
    repo.add("a.txt")
    repo.commit("init")
    repo.branch("side")

    # main deletes a.txt, adds same.txt and dup.txt
    repo.remove_file("a.txt")
    repo.write_file("same.txt", "identical\n")
    repo.add("same.txt")
    repo.write_file("dup.txt", "from_main\n")
    repo.add("dup.txt")
    repo.commit("main changes")

    # side modifies a.txt, adds same.txt identically and dup.txt differently
    repo.checkout("side")
    repo.write_file("a.txt", "modified_on_side\n")
    repo.add("a.txt")
    repo.write_file("same.txt", "identical\n")
    repo.add("same.txt")
    repo.write_file("dup.txt", "from_side\n")
    repo.add("dup.txt")
    repo.commit("side changes")

    repo.checkout("main")
    with pytest.raises(MergeConflictError) as exc_info:
        repo.merge("side")
    assert set(exc_info.value.conflicted_paths) == {"a.txt", "dup.txt"}
    assert repo.working["a.txt"] == "modified_on_side\n"
    assert repo.working["same.txt"] == "identical\n"
    assert "<<<<<<< main" in repo.working["dup.txt"]


def test_checkout_dirty_guard_and_detached_head():
    repo = Repository()
    repo.write_file("a.txt", "v1\n")
    repo.add("a.txt")
    c1 = repo.commit("c1")
    repo.branch("dev")
    repo.write_file("a.txt", "v2\n")
    repo.write_file("only_main.txt", "m\n")
    repo.add("a.txt")
    repo.add("only_main.txt")
    c2 = repo.commit("c2")

    # Dirty change to a.txt blocks checkout to dev
    repo.write_file("a.txt", "dirty\n")
    with pytest.raises(DirtyWorktreeError):
        repo.checkout("dev")
    assert repo.working["a.txt"] == "dirty\n"

    # Force checkout removes only_main.txt and restores v1
    repo.checkout("dev", force=True)
    assert "only_main.txt" not in repo.working and repo.working["a.txt"] == "v1\n"

    # Detached HEAD commit must NOT advance 'main' or 'dev'
    repo.checkout(c1)
    assert repo.refs.is_detached is True
    repo.write_file("a.txt", "detached\n")
    repo.add("a.txt")
    c_det = repo.commit("detached commit")
    assert repo.refs.branches["main"] == c2
    assert repo.refs.branches["dev"] == c1
    assert repo.refs.head_oid() == c_det


def test_status_staged_and_unstaged_simultaneously():
    repo = Repository()
    repo.write_file("a.txt", "v1\n")
    repo.write_file("b.txt", "b1\n")
    repo.add("a.txt")
    repo.add("b.txt")
    repo.commit("init")

    # Modify & stage a.txt, then modify a.txt AGAIN in working tree
    repo.write_file("a.txt", "v2\n")
    repo.add("a.txt")
    repo.write_file("a.txt", "v3\n")
    # Stage deletion of b.txt
    repo.remove_file("b.txt")
    # Add new untracked c.txt and staged d.txt
    repo.write_file("c.txt", "u\n")
    repo.write_file("d.txt", "d\n")
    repo.add("d.txt")

    st = repo.status()
    assert st["staged_modified"] == ["a.txt"]
    assert st["unstaged_modified"] == ["a.txt"]
    assert st["staged_deleted"] == ["b.txt"]
    assert st["staged_added"] == ["d.txt"]
    assert st["untracked"] == ["c.txt"]


def test_cherry_pick_clean_and_conflict():
    repo = Repository()
    repo.write_file("app.py", "l1\nl2\nl3\n")
    repo.add("app.py")
    repo.commit("init")
    repo.branch("feat")

    repo.checkout("feat")
    repo.write_file("app.py", "l1\nl2\nl3_feat\n")
    repo.add("app.py")
    c_good = repo.commit("feat tweak line 3")
    repo.write_file("app.py", "l1_feat\nl2\nl3_feat\n")
    repo.add("app.py")
    c_conf = repo.commit("feat tweak line 1")

    repo.checkout("main")
    repo.write_file("app.py", "l1_main\nl2\nl3\n")
    repo.add("app.py")
    head_before = repo.commit("main tweak line 1")

    # Cherry-pick c_good merges cleanly onto main
    cp1 = repo.cherry_pick(c_good)
    assert repo.working["app.py"] == "l1_main\nl2\nl3_feat\n"
    assert repo.store.get(cp1).message == "feat tweak line 3"

    # Cherry-pick c_conf conflicts on line 1 without advancing HEAD
    with pytest.raises(MergeConflictError) as ei:
        repo.cherry_pick(c_conf)
    assert ei.value.conflicted_paths == ["app.py"]
    assert repo.refs.head_oid() == cp1
    assert "<<<<<<< main" in repo.working["app.py"]


def test_revert_adds_deletes_and_conflicts():
    repo = Repository()
    repo.write_file("a.txt", "one\ntwo\nthree\n")
    repo.write_file("drop.txt", "keepme\n")
    repo.add("a.txt")
    repo.add("drop.txt")
    repo.commit("base")

    repo.write_file("a.txt", "ONE\ntwo\nthree\n")
    repo.write_file("added.txt", "temp\n")
    repo.add("a.txt")
    repo.add("added.txt")
    repo.remove_file("drop.txt")
    c_bad = repo.commit("bad change")

    repo.write_file("a.txt", "ONE\ntwo\nTHREE\n")
    repo.add("a.txt")
    repo.commit("unrelated line 3")

    # Reverting c_bad restores line 1 + drop.txt, deletes added.txt, keeps line 3!
    rev = repo.revert(c_bad)
    assert repo.working["a.txt"] == "one\ntwo\nTHREE\n"
    assert repo.working["drop.txt"] == "keepme\n"
    assert "added.txt" not in repo.working
    assert repo.store.get(rev).message == 'Revert "bad change"'


def test_reset_soft_mixed_hard():
    repo = Repository()
    repo.write_file("a.txt", "v1\n")
    repo.add("a.txt")
    c1 = repo.commit("c1")

    repo.write_file("a.txt", "v2\n")
    repo.write_file("b.txt", "new\n")
    repo.add("a.txt")
    repo.add("b.txt")
    c2 = repo.commit("c2")
    repo.write_file("untracked.txt", "stay\n")

    # soft: moves HEAD to c1, keeps index & working at c2
    repo.reset(c1, mode="soft")
    assert repo.refs.head_oid() == c1
    assert repo.status()["staged_modified"] == ["a.txt"]
    assert repo.status()["staged_added"] == ["b.txt"]

    # mixed: moves HEAD to c1, resets index to c1, keeps working files!
    repo.reset(c2, mode="soft")
    repo.reset(c1, mode="mixed")
    assert repo.refs.head_oid() == c1
    assert repo.status()["staged_modified"] == []
    assert repo.status()["unstaged_modified"] == ["a.txt"]
    assert "b.txt" in repo.status()["untracked"]

    # hard: moves HEAD, index, and working tree to c1 (removing tracked b.txt), preserving untracked.txt!
    repo.reset(c2, mode="hard")
    assert repo.working["a.txt"] == "v2\n" and "b.txt" in repo.working
    repo.reset(c1, mode="hard")
    assert repo.working["a.txt"] == "v1\n"
    assert "b.txt" not in repo.working
    assert repo.working["untracked.txt"] == "stay\n"


def test_unified_diff_and_multi_hunk_patch_apply():
    old = "\n".join(f"line{i}" for i in range(1, 21)) + "\n"
    new_lines = [f"line{i}" for i in range(1, 21)]
    new_lines[1] = "LINE2_CHANGED"
    new_lines.insert(2, "INSERTED_2B")
    del new_lines[17]
    new_lines[17] = "LINE19_CHANGED"
    new = "\n".join(new_lines) + "\n"

    patch = unified_diff(old, new, context=2)
    assert patch.count("@@ ") == 2
    assert apply_patch(old, patch) == new

    # Applying mismatched patch must raise PatchError
    with pytest.raises(PatchError):
        apply_patch(old.replace("line1\n", "WRONG\n"), patch)


def test_ref_tilde_prefix_ambiguity_and_dedup_log():
    repo = Repository()
    repo.write_file("x", "0\n")
    repo.add("x")
    c0 = repo.commit("c0")
    repo.branch("b")
    repo.write_file("x", "1\n")
    repo.add("x")
    c1 = repo.commit("c1")
    repo.checkout("b")
    repo.write_file("y", "2\n")
    repo.add("y")
    c2 = repo.commit("c2")
    repo.checkout("main")
    m = repo.merge("b")

    assert repo.refs.resolve("HEAD~1", repo.store) == c1
    assert repo.refs.resolve("HEAD~2", repo.store) == c0
    assert repo.refs.resolve(c2[:10], repo.store) == c2
    # Diamond history log must contain each commit exactly once (4 total: m, c2, c1, c0)
    log_oids = [c.oid for c in repo.log()]
    assert len(log_oids) == 4 and len(set(log_oids)) == 4

    # Ambiguous empty prefix matches multiple commits -> AmbiguousRefError
    with pytest.raises(AmbiguousRefError):
        repo.refs.resolve("", repo.store)
''',
}

REPO_GIT_VCS = HardRepoBlueprint(
    repo_id="git_vcs",
    split="test",
    summary="Content-addressed Git-like VCS with LCS unified diff/patch, 3-way line merge, DAG LCA, branches, cherry-pick, revert, and reset",
    files=_FILES,
    hidden_tests=_HIDDEN_TESTS,
    tasks=(
        HardTaskSpec(
            task_id="git_01_merge3_overlapping_and_identical",
            kind="compound_bug",
            category="three_way_merge",
            title="3-way line merge emits false conflicts on identical edits, drops post-conflict edits, and misses EOF insertions",
            description=(
                "Three issues were discovered in `minigit.merge.merge3`:\n"
                "1. When both branches apply the exact same change to an overlapping region (while also making "
                "separate non-overlapping edits elsewhere in the file), `merge3` emits conflict markers instead of "
                "resolving the identical edit cleanly.\n"
                "2. When two branches both insert different lines at the exact same position (e.g., both append "
                "different lines at EOF), they are treated as non-overlapping instead of a conflict.\n"
                "3. When a conflict hunk occurs earlier in the file, subsequent non-overlapping edits or trailing "
                "lines are corrupted/dropped.\n\n"
                "Fix 3-way merge clustering and hunk reconstruction across `minigit/merge.py` and `minigit/diff.py`."
            ),
            mutations=(
                (
                    "minigit/merge.py",
                    "        # Pure insertions at the exact same point (s == e == cs == ce) or overlapping spans overlap!\n"
                    "        overlaps = (s < ce) or (s == ce and (s == e or cs == ce))",
                    "        overlaps = s < ce",
                ),
                (
                    "minigit/merge.py",
                    "            if o_lines == t_lines:\n"
                    "                out_lines.extend(o_lines)\n"
                    "            else:\n"
                    "                conflicts += 1\n"
                    "                out_lines.append(f\"<<<<<<< {label_ours}\")\n"
                    "                out_lines.extend(o_lines)\n"
                    "                out_lines.append(\"=======\")\n"
                    "                out_lines.extend(t_lines)\n"
                    "                out_lines.append(f\">>>>>>> {label_theirs}\")",
                    "            conflicts += 1\n"
                    "            out_lines.append(f\"<<<<<<< {label_ours}\")\n"
                    "            out_lines.extend(o_lines)\n"
                    "            out_lines.append(\"=======\")\n"
                    "            out_lines.extend(t_lines)\n"
                    "            out_lines.append(f\">>>>>>> {label_theirs}\")",
                ),
                (
                    "minigit/merge.py",
                    "        elif tc and not oc:\n            out_lines.extend(_apply_region(base, tc, cs, ce))",
                    "        elif tc and not oc:\n            out_lines.extend(base[cs:ce] if conflicts else _apply_region(base, tc, cs, ce))",
                ),
            ),
        ),
        HardTaskSpec(
            task_id="git_02_lca_diamond_and_merge_base",
            kind="compound_bug",
            category="commit_dag_lca",
            title="Repeated branch merges compute wrong merge base and fail ancestor checks across merge commits",
            description=(
                "In repositories with repeated merges between long-lived branches:\n"
                "1. `is_ancestor(a, b, store)` returns `False` when `a` is reachable only via the second parent of a merge commit.\n"
                "2. `find_lca(a, b, store)` selects an ancient root ancestor instead of the most recent (maximal) "
                "common ancestor in diamond merge histories, causing subsequent `repo.merge()` calls to re-introduce "
                "old lines or report false conflicts.\n\n"
                "Fix commit DAG traversal and merge-base selection across `history.py` and `repo.py`."
            ),
            mutations=(
                (
                    "minigit/history.py",
                    "        for p in commit.parents:\n            if p not in dist:\n                dist[p] = d + 1\n                q.append(p)",
                    "        if commit.parents:\n            p = commit.parents[0]\n            if p not in dist:\n                dist[p] = d + 1\n                q.append(p)",
                ),
                (
                    "minigit/history.py",
                    "    # Exclude any common ancestor `x` that is an ancestor of another common ancestor `y`\n"
                    "    maximal: list[str] = []\n"
                    "    for c in common:\n"
                    "        shadowed = False\n"
                    "        for other in common:\n"
                    "            if other != c and is_ancestor(c, other, store):\n"
                    "                shadowed = True\n"
                    "                break\n"
                    "        if not shadowed:\n"
                    "            maximal.append(c)\n\n"
                    "    maximal.sort(\n"
                    "        key=lambda cid: (\n"
                    "            anc_a[cid] + anc_b[cid],\n"
                    "            -store.get(cid).timestamp,  # type: ignore[union-attr]\n"
                    "            cid,\n"
                    "        )\n"
                    "    )\n"
                    "    return maximal[0]",
                    "    ordered = sorted(common, key=lambda cid: -(anc_a[cid] + anc_b[cid]))\n    return ordered[0]",
                ),
            ),
        ),
        HardTaskSpec(
            task_id="git_03_tree_merge_delete_modify_conflicts",
            kind="feature_impl",
            category="tree_merge",
            title="Handle tree-level delete/modify and add/add conflicts in Repository.merge",
            description=(
                "Tree-level 3-way merging in `Repository._three_way_tree_merge` / `merge` currently only handles "
                "modifications to files present in all three trees. Implement full tree-level merge conflict semantics:\n"
                "1. **Delete/Modify conflict**: If a file existed in the merge base, was deleted on one branch, and was "
                "modified on the other branch, keep the modified file content in working tree/index AND record the path "
                "as a conflict (raising `MergeConflictError` with `conflicted_paths`).\n"
                "2. **Add/Add conflict**: If a file did NOT exist in the merge base and was added by BOTH branches:\n"
                "   - If both added identical content, merge cleanly without conflict.\n"
                "   - If contents differ, write 3-way conflict markers (`merge3('', ours, theirs, ...)`) into the file "
                "AND record the path as a conflict.\n"
                "3. Ensure clean files (including identical additions) are still applied to working tree/index."
            ),
            mutations=(
                (
                    "minigit/repo.py",
                    "            elif b is None:\n"
                    "                # Add/add conflict (both added same path with different contents)\n"
                    "                assert o is not None and t is not None\n"
                    "                res = merge3(\"\", o, t, label_ours=label_ours, label_theirs=label_theirs)\n"
                    "                merged[p] = res.content\n"
                    "                conflicts.append(p)\n"
                    "            elif o is None or t is None:\n"
                    "                # Delete/modify conflict: keep the modified version AND flag conflict!\n"
                    "                kept = o if o is not None else t\n"
                    "                assert kept is not None\n"
                    "                merged[p] = kept\n"
                    "                conflicts.append(p)",
                    "            elif b is None:\n"
                    "                merged[p] = o if o is not None else t\n"
                    "            elif o is None or t is None:\n"
                    "                pass",
                ),
            ),
        ),
        HardTaskSpec(
            task_id="git_04_checkout_dirty_guard_and_detached_head",
            kind="compound_bug",
            category="checkout_refs",
            title="checkout clobbers dirty working files, leaves stale tracked files, and corrupts branches in detached HEAD",
            description=(
                "Users hit three data-loss bugs around `checkout` and detached HEAD:\n"
                "1. Running `repo.checkout(target)` without `force=True` silently overwrites uncommitted edits or "
                "untracked files that collide with target commit paths instead of raising `DirtyWorktreeError`.\n"
                "2. Switching to a commit that does not contain a previously tracked file leaves the stale file behind "
                "in `repo.working`.\n"
                "3. Checking out a raw commit hash (detached HEAD) and creating a new commit advances the previously "
                "checked-out branch pointer instead of advancing only detached HEAD.\n\n"
                "Fix checkout guards, working-tree cleanup, and detached HEAD handling across `repo.py` and `refs.py`."
            ),
            mutations=(
                (
                    "minigit/repo.py",
                    "        if not force:\n"
                    "            st = self.status()\n"
                    "            dirty = (\n"
                    "                set(st[\"staged_added\"])\n"
                    "                | set(st[\"staged_modified\"])\n"
                    "                | set(st[\"staged_deleted\"])\n"
                    "                | set(st[\"unstaged_modified\"])\n"
                    "                | set(st[\"unstaged_deleted\"])\n"
                    "            )\n"
                    "            # Any dirty path that differs between current HEAD and target commit would be clobbered!\n"
                    "            for p in dirty:\n"
                    "                cur_oid = cur_tree.get(p)\n"
                    "                tgt_oid = Blob(target_files[p]).oid if p in target_files else None\n"
                    "                if cur_oid != tgt_oid:\n"
                    "                    raise DirtyWorktreeError(f\"Local changes to {p!r} would be overwritten by checkout\")\n"
                    "            # Untracked file that would be overwritten by target commit\n"
                    "            for p in st[\"untracked\"]:\n"
                    "                if p in target_files:\n"
                    "                    raise DirtyWorktreeError(f\"Untracked file {p!r} would be overwritten by checkout\")\n\n"
                    "        # Remove tracked files not in target commit, preserve untracked files\n"
                    "        for p in list(cur_tree.keys()):\n"
                    "            if p not in target_files:\n"
                    "                self.working.pop(p, None)",
                    "        pass",
                ),
                (
                    "minigit/refs.py",
                    "    def checkout_detached(self, oid: str) -> None:\n"
                    "        self.head_branch = None\n"
                    "        self.detached_oid = oid",
                    "    def checkout_detached(self, oid: str) -> None:\n"
                    "        self.detached_oid = oid",
                ),
            ),
        ),
        HardTaskSpec(
            task_id="git_05_status_three_way_classification",
            kind="compound_bug",
            category="index_status",
            title="Repository.status misclassifies files that are both staged and modified, and misses staged deletions",
            description=(
                "`Repository.status()` is returning inaccurate change buckets compared to Git's 3-tree (HEAD / Index / Worktree) model:\n"
                "1. When a file is modified and staged (`add`), then modified *again* in the working tree, it only "
                "appears in one bucket instead of BOTH `staged_modified` and `unstaged_modified`.\n"
                "2. Files removed from the index (`remove_file`) are missing from `staged_deleted`.\n"
                "3. Newly staged files that are not yet in HEAD are misclassified as `staged_modified` instead of `staged_added`.\n\n"
                "Fix the HEAD-vs-Index and Index-vs-Worktree comparisons in `minigit/repo.py`."
            ),
            mutations=(
                (
                    "minigit/repo.py",
                    "        # Compare HEAD vs Index\n"
                    "        for path in sorted(set(head_tree.keys()) | set(self.index.keys())):\n"
                    "            h_oid = head_tree.get(path)\n"
                    "            i_oid = self.index.get(path)\n"
                    "            if h_oid is None and i_oid is not None:\n"
                    "                staged_added.append(path)\n"
                    "            elif h_oid is not None and i_oid is None:\n"
                    "                staged_deleted.append(path)\n"
                    "            elif h_oid != i_oid:\n"
                    "                staged_modified.append(path)\n\n"
                    "        # Compare Index vs Working Tree\n"
                    "        for path in sorted(set(self.index.keys()) | set(self.working.keys())):\n"
                    "            i_oid = self.index.get(path)\n"
                    "            if i_oid is None:\n"
                    "                untracked.append(path)\n"
                    "            elif path not in self.working:\n"
                    "                unstaged_deleted.append(path)\n"
                    "            else:\n"
                    "                w_oid = Blob(self.working[path]).oid\n"
                    "                if w_oid != i_oid:\n"
                    "                    unstaged_modified.append(path)",
                    "        for path in sorted(set(head_tree.keys()) | set(self.index.keys()) | set(self.working.keys())):\n"
                    "            h_oid = head_tree.get(path)\n"
                    "            i_oid = self.index.get(path)\n"
                    "            if i_oid is None:\n"
                    "                if path in self.working:\n"
                    "                    untracked.append(path)\n"
                    "            elif path not in self.working:\n"
                    "                unstaged_deleted.append(path)\n"
                    "            elif Blob(self.working[path]).oid != i_oid:\n"
                    "                unstaged_modified.append(path)\n"
                    "            elif h_oid != i_oid:\n"
                    "                staged_modified.append(path)",
                ),
            ),
        ),
        HardTaskSpec(
            task_id="git_06_cherry_pick_and_conflict_abort",
            kind="feature_impl",
            category="cherry_pick",
            title="Implement Repository.cherry_pick(ref) with 3-way merge and conflict handling",
            description=(
                "Implement `Repository.cherry_pick(ref: str) -> str`:\n"
                "Requirements:\n"
                "1. Resolve `ref` to a commit; raise `RefError` if HEAD has no commit, and raise `ValueError` if the "
                "target commit does not have exactly one parent (root or merge commits).\n"
                "2. Apply the delta introduced by `target` relative to `target.parents[0]` onto current `HEAD` using "
                "3-way tree/file merge (`base = parent`, `ours = HEAD`, `theirs = target`).\n"
                "3. Update working tree & index with the merged result (including removing files deleted by the commit).\n"
                "4. If any conflicts occur, leave conflict markers in working tree/index, do NOT advance HEAD, and raise "
                "`MergeConflictError(msg, conflicted_paths)`.\n"
                "5. If conflict-free, create a new commit on current HEAD preserving `target_commit.message` and return its oid."
            ),
            mutations=(
                (
                    "minigit/repo.py",
                    "    def cherry_pick(self, ref: str) -> str:\n"
                    "        \"\"\"Apply changes introduced by single-parent commit `ref` onto current HEAD.\"\"\"\n"
                    "        ours_oid = self.refs.head_oid()\n"
                    "        if ours_oid is None:\n"
                    "            raise RefError(\"Cannot cherry-pick with no HEAD commit\")\n"
                    "        target_oid = self.refs.resolve(ref, self.store)\n"
                    "        target_commit = self.store.get(target_oid)\n"
                    "        assert isinstance(target_commit, Commit)\n"
                    "        if len(target_commit.parents) != 1:\n"
                    "            raise ValueError(\"cherry_pick requires a commit with exactly one parent\")\n"
                    "        parent_oid = target_commit.parents[0]\n\n"
                    "        base_files = self._commit_files(parent_oid)\n"
                    "        ours_files = self._commit_files(ours_oid)\n"
                    "        theirs_files = self._commit_files(target_oid)\n\n"
                    "        merged, conflicts = self._three_way_tree_merge(\n"
                    "            base_files,\n"
                    "            ours_files,\n"
                    "            theirs_files,\n"
                    "            label_ours=self.refs.head_branch or \"HEAD\",\n"
                    "            label_theirs=target_oid[:8],\n"
                    "        )\n"
                    "        self._apply_merged_files(merged, set(ours_files.keys()))\n"
                    "        if conflicts:\n"
                    "            raise MergeConflictError(f\"Cherry-pick conflict in {conflicts}\", conflicts)\n"
                    "        return self.commit(target_commit.message)",
                    "    def cherry_pick(self, ref: str) -> str:\n"
                    "        raise NotImplementedError(\"cherry_pick not implemented\")",
                ),
            ),
        ),
        HardTaskSpec(
            task_id="git_07_revert_commit_and_history",
            kind="feature_impl",
            category="revert_commit",
            title="Implement Repository.revert(ref) using inverse 3-way merge",
            description=(
                "Implement `Repository.revert(ref: str) -> str`:\n"
                "Requirements:\n"
                "1. Resolve `ref` to a commit; raise `RefError` if HEAD has no commit, and raise `ValueError` if target "
                "does not have exactly one parent.\n"
                "2. Compute the inverse 3-way merge (`base = target_commit`, `ours = HEAD`, `theirs = target.parents[0]`):\n"
                "   - Lines changed by `target` are reverted while preserving non-overlapping changes from later commits.\n"
                "   - Files added by `target` are deleted (unless modified later -> conflict).\n"
                "   - Files deleted by `target` are restored.\n"
                "3. On conflicts, update working tree/index with conflict markers, do NOT create a commit, and raise "
                "`MergeConflictError(msg, conflicted_paths)`.\n"
                "4. On clean revert, create a new commit with message `Revert \"<original message>\"` and return its oid."
            ),
            mutations=(
                (
                    "minigit/repo.py",
                    "    def revert(self, ref: str) -> str:\n"
                    "        \"\"\"Create a new commit that reverses the changes introduced by single-parent commit `ref`.\"\"\"\n"
                    "        ours_oid = self.refs.head_oid()\n"
                    "        if ours_oid is None:\n"
                    "            raise RefError(\"Cannot revert with no HEAD commit\")\n"
                    "        target_oid = self.refs.resolve(ref, self.store)\n"
                    "        target_commit = self.store.get(target_oid)\n"
                    "        assert isinstance(target_commit, Commit)\n"
                    "        if len(target_commit.parents) != 1:\n"
                    "            raise ValueError(\"revert requires a commit with exactly one parent\")\n"
                    "        parent_oid = target_commit.parents[0]\n\n"
                    "        # Inverse 3-way merge: base = target, ours = HEAD, theirs = target's parent!\n"
                    "        base_files = self._commit_files(target_oid)\n"
                    "        ours_files = self._commit_files(ours_oid)\n"
                    "        theirs_files = self._commit_files(parent_oid)\n\n"
                    "        merged, conflicts = self._three_way_tree_merge(\n"
                    "            base_files,\n"
                    "            ours_files,\n"
                    "            theirs_files,\n"
                    "            label_ours=self.refs.head_branch or \"HEAD\",\n"
                    "            label_theirs=f\"parent of {target_oid[:8]}\",\n"
                    "        )\n"
                    "        self._apply_merged_files(merged, set(ours_files.keys()))\n"
                    "        if conflicts:\n"
                    "            raise MergeConflictError(f\"Revert conflict in {conflicts}\", conflicts)\n"
                    "        return self.commit(f'Revert \"{target_commit.message}\"')",
                    "    def revert(self, ref: str) -> str:\n"
                    "        raise NotImplementedError(\"revert not implemented\")",
                ),
            ),
        ),
        HardTaskSpec(
            task_id="git_08_reset_modes_soft_mixed_hard",
            kind="feature_impl",
            category="reset_modes",
            title="Implement Repository.reset(ref, mode='mixed') supporting soft, mixed, and hard modes",
            description=(
                "Implement `Repository.reset(ref: str, *, mode: str = 'mixed') -> str`:\n"
                "Requirements:\n"
                "1. Validate `mode in ('soft', 'mixed', 'hard')`, raising `ValueError` otherwise.\n"
                "2. Resolve `ref` via `self.refs.resolve(ref, self.store)` and move current HEAD (or branch tip) to it.\n"
                "3. `soft`: ONLY move HEAD; leave both `self.index` and `self.working` untouched.\n"
                "4. `mixed`: move HEAD AND reset `self.index` to match target commit's tree; leave `self.working` untouched.\n"
                "5. `hard`: move HEAD, reset `self.index`, AND reset `self.working` to target commit's files — removing "
                "previously tracked files that are absent in target while preserving untracked files!\n"
                "6. Return the resolved target commit oid."
            ),
            mutations=(
                (
                    "minigit/repo.py",
                    "    def reset(self, ref: str, *, mode: str = \"mixed\") -> str:\n"
                    "        \"\"\"Reset current HEAD to `ref` using 'soft', 'mixed', or 'hard' mode.\"\"\"\n"
                    "        if mode not in (\"soft\", \"mixed\", \"hard\"):\n"
                    "            raise ValueError(f\"Unsupported reset mode: {mode!r}\")\n"
                    "        target_oid = self.refs.resolve(ref, self.store)\n"
                    "        old_tracked = set(self._head_tree_dict().keys()) | set(self.index.keys())\n"
                    "        target_files = self._commit_files(target_oid)\n"
                    "        self.refs.update_head(target_oid)\n\n"
                    "        if mode in (\"mixed\", \"hard\"):\n"
                    "            self.index = {p: self.store.put(Blob(c)) for p, c in target_files.items()}\n"
                    "        if mode == \"hard\":\n"
                    "            for p in old_tracked:\n"
                    "                if p not in target_files:\n"
                    "                    self.working.pop(p, None)\n"
                    "            for p, c in target_files.items():\n"
                    "                self.working[p] = c\n"
                    "        return target_oid",
                    "    def reset(self, ref: str, *, mode: str = \"mixed\") -> str:\n"
                    "        raise NotImplementedError(\"reset not implemented\")",
                ),
            ),
        ),
        HardTaskSpec(
            task_id="git_09_unified_diff_and_patch_apply",
            kind="compound_bug",
            category="diff_patch",
            title="unified_diff merges distant hunks incorrectly and apply_patch fails on multi-hunk / mismatched patches",
            description=(
                "Round-trip diff/patch testing uncovered three interacting bugs in `minigit/diff.py`:\n"
                "1. `unified_diff(..., context=k)` collapses distant changes into a single hunk or computes wrong "
                "hunk counts (`@@ -old_s,old_c +new_s,new_c @@`).\n"
                "2. `apply_patch` drifts on the second and subsequent hunks when earlier hunks insert or delete lines "
                "(because it miscomputes the original-file cursor offset).\n"
                "3. `apply_patch` silently applies patches whose context/deleted lines do not match the original file "
                "instead of raising `PatchError`.\n\n"
                "Fix both `unified_diff` and `apply_patch` so multi-hunk patches round-trip cleanly and reject mismatches."
            ),
            mutations=(
                (
                    "minigit/diff.py",
                    "        if lo <= g_end + 1:\n            g_end = max(g_end, hi)",
                    "        if True:\n            g_end = max(g_end, hi)",
                ),
                (
                    "minigit/diff.py",
                    "            if tag == \" \":\n"
                    "                if cursor >= len(orig_lines) or orig_lines[cursor] != text:\n"
                    "                    raise PatchError(f\"Context mismatch at line {cursor + 1}: expected {text!r}\")\n"
                    "                result.append(orig_lines[cursor])\n"
                    "                cursor += 1\n"
                    "            elif tag == \"-\":\n"
                    "                if cursor >= len(orig_lines) or orig_lines[cursor] != text:\n"
                    "                    raise PatchError(f\"Deletion mismatch at line {cursor + 1}: expected {text!r}\")\n"
                    "                cursor += 1",
                    "            if tag == \" \":\n"
                    "                result.append(text)\n"
                    "                cursor += 1\n"
                    "            elif tag == \"-\":\n"
                    "                cursor += 1",
                ),
                (
                    "minigit/diff.py",
                    "        target_idx = old_s if old_c == 0 else old_s - 1",
                    "        target_idx = len(result)",
                ),
            ),
        ),
        HardTaskSpec(
            task_id="git_10_ref_resolution_tilde_and_prefix",
            kind="compound_bug",
            category="refs_history",
            title="Ref resolution fails on ~N / ambiguous prefixes and commit_log duplicates diamond ancestors",
            description=(
                "Three history & ref-resolution bugs were reported:\n"
                "1. `RefStore.resolve('HEAD~2', store)` (or `branch~N`) fails to walk first-parent ancestry across commits.\n"
                "2. Abbreviated commit hash prefixes that match multiple commits silently pick the first commit instead "
                "of raising `AmbiguousRefError`.\n"
                "3. `commit_log()` returns duplicate commit entries for shared ancestors in diamond merge histories.\n\n"
                "Fix ref resolution and DAG log traversal across `refs.py` and `history.py`."
            ),
            mutations=(
                (
                    "minigit/refs.py",
                    "            if len(matches) > 1:\n                raise AmbiguousRefError(f\"Ambiguous commit prefix {base_ref!r}: {matches[:3]}\")",
                    "            pass",
                ),
                (
                    "minigit/refs.py",
                    "        cur = oid\n"
                    "        for _ in range(steps):\n"
                    "            commit = store.get(cur)\n"
                    "            assert isinstance(commit, Commit)\n"
                    "            if not commit.parents:\n"
                    "                raise RefError(f\"Cannot step past root commit resolving {ref!r}\")\n"
                    "            cur = commit.parents[0]  # Always follow first-parent for ~N\n"
                    "        return cur",
                    "        return oid",
                ),
                (
                    "minigit/history.py",
                    "        if cid in visited:\n            continue\n        visited.add(cid)\n        c = store.get(cid)\n        assert isinstance(c, Commit)\n        commits.append(c)\n        for p in c.parents:\n            if p not in visited:\n                q.append(p)",
                    "        c = store.get(cid)\n        assert isinstance(c, Commit)\n        commits.append(c)\n        for p in c.parents:\n            q.append(p)",
                ),
            ),
        ),
    ),
)
