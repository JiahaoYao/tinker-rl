"""Train Hard SWE Repo 3: `semver_solver` — SemVer 2.0, Caret/Tilde/OR Ranges & Backtracking SAT Dependency Solver.

7 interconnected source files (~620 LOC) + passing `tests/test_smoke.py` + 18 hard multi-file tasks.
"""

from __future__ import annotations

from swe_hard.schema import HardRepoBlueprint, HardTaskSpec

_FILES: dict[str, str] = {
    "pkgsolve/__init__.py": (
        "from .version import Version, SemVerError, parse_version\n"
        "from .constraints import Constraint, VersionRange, parse_constraint\n"
        "from .registry import PackageRelease, Registry\n"
        "from .solver import ResolutionError, DependencySolver\n"
        "from .lockfile import Lockfile, diff_lockfiles, verify_lockfile\n"
        "from .graph import install_order, detect_cycles\n\n"
        "__all__ = [\n"
        "    'Version', 'SemVerError', 'parse_version',\n"
        "    'Constraint', 'VersionRange', 'parse_constraint',\n"
        "    'PackageRelease', 'Registry', 'ResolutionError', 'DependencySolver',\n"
        "    'Lockfile', 'diff_lockfiles', 'verify_lockfile', 'install_order', 'detect_cycles',\n"
        "]\n"
    ),
    "pkgsolve/version.py": r'''from __future__ import annotations
from dataclasses import dataclass
from functools import total_ordering
import re


class SemVerError(ValueError):
    """Raised on invalid SemVer 2.0 version strings or constraints."""


_SEMVER_RE = re.compile(
    r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)"
    r"(?:-([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?"
    r"(?:\+([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?$"
)


def _parse_prerelease(raw: str | None) -> tuple[int | str, ...]:
    if not raw:
        return ()
    parts: list[int | str] = []
    for ident in raw.split("."):
        if not ident:
            raise SemVerError(f"Empty prerelease identifier in {raw!r}")
        if ident.isdigit():
            if len(ident) > 1 and ident.startswith("0"):
                raise SemVerError(f"Numeric prerelease identifier cannot have leading zero: {ident!r}")
            parts.append(int(ident))
        else:
            parts.append(ident)
    return tuple(parts)


@total_ordering
@dataclass(frozen=True)
class Version:
    major: int
    minor: int
    patch: int
    prerelease: tuple[int | str, ...] = ()
    build: str = ""

    @property
    def is_prerelease(self) -> bool:
        return len(self.prerelease) > 0

    @property
    def base_tuple(self) -> tuple[int, int, int]:
        return (self.major, self.minor, self.patch)

    def __str__(self) -> str:
        s = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            s += "-" + ".".join(str(x) for x in self.prerelease)
        if self.build:
            s += "+" + self.build
        return s

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        # SemVer 2.0 Section 10: build metadata MUST be ignored for precedence/equality!
        return (self.major, self.minor, self.patch, self.prerelease) == (
            other.major,
            other.minor,
            other.patch,
            other.prerelease,
        )

    def __hash__(self) -> int:
        return hash((self.major, self.minor, self.patch, self.prerelease))

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        if self.base_tuple != other.base_tuple:
            return self.base_tuple < other.base_tuple
        # Prerelease has LOWER precedence than normal release
        if not self.prerelease and not other.prerelease:
            return False
        if not self.prerelease:
            return False
        if not other.prerelease:
            return True
        # Compare identifier by identifier: numeric < alphanumeric!
        for a, b in zip(self.prerelease, other.prerelease):
            if a == b:
                continue
            if isinstance(a, int) and isinstance(b, int):
                return a < b
            if isinstance(a, int):
                return True
            if isinstance(b, int):
                return False
            return a < b
        return len(self.prerelease) < len(other.prerelease)


def parse_version(text: str) -> Version:
    s = text.strip()
    if s.startswith("v"):
        s = s[1:]
    m = _SEMVER_RE.match(s)
    if not m:
        raise SemVerError(f"Invalid SemVer 2.0 string: {text!r}")
    return Version(
        major=int(m.group(1)),
        minor=int(m.group(2)),
        patch=int(m.group(3)),
        prerelease=_parse_prerelease(m.group(4)),
        build=m.group(5) or "",
    )
''',
    "pkgsolve/constraints.py": r'''from __future__ import annotations
from dataclasses import dataclass
from .version import SemVerError, Version, parse_version


@dataclass(frozen=True)
class Comparator:
    op: str  # "==", "!=", "<", "<=", ">", ">="
    version: Version

    def matches(self, v: Version) -> bool:
        if self.op == "==":
            return v == self.version
        if self.op == "!=":
            return v != self.version
        if self.op == "<":
            return v < self.version
        if self.op == "<=":
            return v <= self.version
        if self.op == ">":
            return v > self.version
        if self.op == ">=":
            return v >= self.version
        raise SemVerError(f"Unknown comparator op: {self.op!r}")


@dataclass(frozen=True)
class VersionRange:
    """Conjunction (AND) of comparators with SemVer prerelease opt-in semantics."""

    comparators: tuple[Comparator, ...]

    def allows_prerelease_for(self, v: Version) -> bool:
        # Per npm/Cargo SemVer: a prerelease v only matches if at least one comparator
        # in this AND-clause has a prerelease tag on the SAME (major, minor, patch) tuple!
        return any(
            c.version.is_prerelease and c.version.base_tuple == v.base_tuple
            for c in self.comparators
        )

    def matches(self, v: Version, *, include_prerelease: bool = False) -> bool:
        if v.is_prerelease and not include_prerelease and not self.allows_prerelease_for(v):
            return False
        return all(c.matches(v) for c in self.comparators)


@dataclass(frozen=True)
class Constraint:
    """Disjunction (OR) of VersionRange clauses (e.g. '^1.2.0 || ^2.0.0')."""

    clauses: tuple[VersionRange, ...]
    raw: str = ""

    def matches(self, v: Version, *, include_prerelease: bool = False) -> bool:
        return any(cl.matches(v, include_prerelease=include_prerelease) for cl in self.clauses)


def _expand_caret(v: Version) -> list[Comparator]:
    """SemVer caret (^): allows changes that do not modify left-most non-zero digit."""
    lo = Comparator(">=", v)
    if v.major > 0:
        hi = Comparator("<", Version(v.major + 1, 0, 0))
    elif v.minor > 0:
        hi = Comparator("<", Version(0, v.minor + 1, 0))
    else:
        hi = Comparator("<", Version(0, 0, v.patch + 1))
    return [lo, hi]


def _expand_tilde(v: Version, parts_count: int) -> list[Comparator]:
    """SemVer tilde (~): allows patch-level changes if minor is specified, else minor-level."""
    lo = Comparator(">=", v)
    if parts_count == 1:
        hi = Comparator("<", Version(v.major + 1, 0, 0))
    else:
        hi = Comparator("<", Version(v.major, v.minor + 1, 0))
    return [lo, hi]


def _parse_partial(raw: str) -> tuple[Version, int]:
    s = raw.strip()
    if s.startswith("v"):
        s = s[1:]
    if "-" in s or "+" in s:
        return parse_version(s), 3
    segs = s.split(".")
    if len(segs) == 1 and segs[0].isdigit():
        return Version(int(segs[0]), 0, 0), 1
    if len(segs) == 2 and all(x.isdigit() for x in segs):
        return Version(int(segs[0]), int(segs[1]), 0), 2
    return parse_version(s), 3


def _parse_atom(atom: str) -> list[Comparator]:
    s = atom.strip()
    if not s or s == "*":
        return [Comparator(">=", Version(0, 0, 0))]
    if s.startswith("^"):
        v, _ = _parse_partial(s[1:])
        return _expand_caret(v)
    if s.startswith("~"):
        v, cnt = _parse_partial(s[1:])
        return _expand_tilde(v, cnt)
    for op in ("==", "!=", ">=", "<=", ">", "<", "="):
        if s.startswith(op):
            norm_op = "==" if op == "=" else op
            v = parse_version(s[len(op) :])
            return [Comparator(norm_op, v)]
    return [Comparator("==", parse_version(s))]


def parse_constraint(expr: str) -> Constraint:
    if not isinstance(expr, str) or not expr.strip():
        raise SemVerError("Empty constraint expression")
    or_parts = [p.strip() for p in expr.split("||")]
    clauses: list[VersionRange] = []
    for part in or_parts:
        if not part:
            raise SemVerError(f"Empty OR clause in constraint: {expr!r}")
        comps: list[Comparator] = []
        for atom in part.split(","):
            comps.extend(_parse_atom(atom))
        clauses.append(VersionRange(tuple(comps)))
    return Constraint(tuple(clauses), raw=expr)
''',
    "pkgsolve/registry.py": r'''from __future__ import annotations
from dataclasses import dataclass, field
from .constraints import Constraint, parse_constraint
from .version import Version, parse_version


@dataclass(frozen=True)
class PackageRelease:
    name: str
    version: Version
    deps: dict[str, Constraint] = field(default_factory=dict)
    extras: dict[str, dict[str, Constraint]] = field(default_factory=dict)
    yanked: bool = False


class Registry:
    """In-memory package index storing available releases sorted newest-first."""

    def __init__(self) -> None:
        self._packages: dict[str, list[PackageRelease]] = {}

    def add(
        self,
        name: str,
        version: str | Version,
        deps: dict[str, str] | None = None,
        *,
        extras: dict[str, dict[str, str]] | None = None,
        yanked: bool = False,
    ) -> PackageRelease:
        ver = version if isinstance(version, Version) else parse_version(version)
        parsed_deps = {k: parse_constraint(v) for k, v in (deps or {}).items()}
        parsed_extras = {
            ex: {k: parse_constraint(v) for k, v in ex_deps.items()}
            for ex, ex_deps in (extras or {}).items()
        }
        rel = PackageRelease(name=name, version=ver, deps=parsed_deps, extras=parsed_extras, yanked=yanked)
        bucket = self._packages.setdefault(name, [])
        bucket.append(rel)
        bucket.sort(key=lambda r: r.version, reverse=True)
        return rel

    def releases(self, name: str, *, include_yanked: bool = False) -> list[PackageRelease]:
        rels = self._packages.get(name, [])
        if include_yanked:
            return list(rels)
        return [r for r in rels if not r.yanked]

    def get_release(self, name: str, version: Version) -> PackageRelease | None:
        for r in self._packages.get(name, []):
            if r.version == version:
                return r
        return None
''',
    "pkgsolve/solver.py": r'''from __future__ import annotations
from .constraints import Constraint, parse_constraint
from .registry import PackageRelease, Registry
from .version import Version


class ResolutionError(Exception):
    """Raised when no consistent dependency assignment satisfies all constraints."""

    def __init__(self, message: str, conflicts: list[str] | None = None) -> None:
        super().__init__(message)
        self.conflicts = list(conflicts or [])


def _parse_pkg_spec(raw: str) -> tuple[str, tuple[str, ...]]:
    """Parse 'pkg[extra1,extra2]' into `(name, extras)`."""
    if "[" in raw and raw.endswith("]"):
        name, inner = raw.split("[", 1)
        extras = tuple(sorted(e.strip() for e in inner[:-1].split(",") if e.strip()))
        return name.strip(), extras
    return raw.strip(), ()


class DependencySolver:
    """Backtracking dependency SAT solver with extras, diamond unification, and lockfile preference."""

    def __init__(self, registry: Registry) -> None:
        self.registry = registry

    def solve(
        self,
        roots: dict[str, str],
        *,
        preferred: dict[str, Version] | None = None,
        allow_yanked_preferred: bool = True,
    ) -> dict[str, Version]:
        """Resolve all root requirements and transitive dependencies to one version per package.

        Prefers `preferred` versions (e.g. from lockfile) if compatible, else newest version first,
        backtracking cleanly across diamond conflicts.
        """
        root_constraints: dict[str, list[Constraint]] = {}
        root_extras: dict[str, set[str]] = {}
        for raw_name, expr in roots.items():
            pkg, exs = _parse_pkg_spec(raw_name)
            root_constraints.setdefault(pkg, []).append(parse_constraint(expr))
            if exs:
                root_extras.setdefault(pkg, set()).update(exs)

        pref_map = preferred or {}
        conflict_log: list[str] = []

        def collect_constraints(
            selected: dict[str, PackageRelease],
            active_extras: dict[str, set[str]],
        ) -> tuple[dict[str, list[Constraint]], dict[str, set[str]]]:
            cons: dict[str, list[Constraint]] = {k: list(v) for k, v in root_constraints.items()}
            exs: dict[str, set[str]] = {k: set(v) for k, v in active_extras.items()}
            for pkg, rel in selected.items():
                for dep_raw, c in rel.deps.items():
                    dname, dex = _parse_pkg_spec(dep_raw)
                    cons.setdefault(dname, []).append(c)
                    if dex:
                        exs.setdefault(dname, set()).update(dex)
                for ex_name in exs.get(pkg, ()):
                    if ex_name not in rel.extras:
                        raise ResolutionError(f"Unknown extra {ex_name!r} on {pkg}=={rel.version}")
                    for dep_raw, c in rel.extras[ex_name].items():
                        dname, dex = _parse_pkg_spec(dep_raw)
                        cons.setdefault(dname, []).append(c)
                        if dex:
                            exs.setdefault(dname, set()).update(dex)
            return cons, exs

        def candidates_for(pkg: str, constraints: list[Constraint]) -> list[PackageRelease]:
            all_rels = self.registry.releases(pkg, include_yanked=False)
            # If preferred version is yanked and allow_yanked_preferred, allow it as candidate
            if allow_yanked_preferred and pkg in pref_map:
                pref_rel = self.registry.get_release(pkg, pref_map[pkg])
                if pref_rel is not None and pref_rel.yanked:
                    all_rels = [pref_rel] + all_rels
            valid = [r for r in all_rels if all(c.matches(r.version) for c in constraints)]
            if pkg in pref_map:
                pv = pref_map[pkg]
                valid.sort(key=lambda r: (0 if r.version == pv else 1, -r.version.major, -r.version.minor, -r.version.patch))
                # Ensure exact SemVer descending order among non-preferred
                pref_list = [r for r in valid if r.version == pv]
                other_list = sorted([r for r in valid if r.version != pv], key=lambda r: r.version, reverse=True)
                valid = pref_list + other_list
            return valid

        def backtrack(
            selected: dict[str, PackageRelease],
            active_extras: dict[str, set[str]],
        ) -> dict[str, PackageRelease] | None:
            try:
                cons, exs = collect_constraints(selected, active_extras)
            except ResolutionError as exc:
                conflict_log.append(str(exc))
                return None

            # Verify every already-selected package still satisfies ALL accumulated constraints!
            for pkg, rel in selected.items():
                for c in cons.get(pkg, ()):
                    if not c.matches(rel.version):
                        conflict_log.append(f"{pkg}=={rel.version} violates {c.raw}")
                        return None
                # If new extras appeared for an already-selected package, propagate them!
                if exs.get(pkg, set()) - active_extras.get(pkg, set()):
                    return backtrack(selected, exs)

            # Pick next undecided package using MRV (fewest valid candidates first -> fast pruning!)
            undecided = [p for p in sorted(cons.keys()) if p not in selected]
            if not undecided:
                return selected

            scored: list[tuple[int, str, list[PackageRelease]]] = []
            for p in undecided:
                cands = candidates_for(p, cons[p])
                if not cands:
                    conflict_log.append(f"No release of {p} satisfies {[c.raw for c in cons[p]]}")
                    return None
                scored.append((len(cands), p, cands))
            scored.sort(key=lambda item: (item[0], item[1]))
            _, pick_pkg, pick_cands = scored[0]

            for cand in pick_cands:
                nxt_sel = dict(selected)
                nxt_sel[pick_pkg] = cand
                ans = backtrack(nxt_sel, exs)
                if ans is not None:
                    return ans
            return None

        solved = backtrack({}, root_extras)
        if solved is None:
            summary = "; ".join(conflict_log[-4:]) if conflict_log else "Unsatisfiable constraints"
            raise ResolutionError(f"Dependency resolution failed: {summary}", conflicts=conflict_log)
        return {k: v.version for k, v in sorted(solved.items())}
''',
    "pkgsolve/graph.py": r'''from __future__ import annotations
from .registry import Registry
from .version import Version


def detect_cycles(resolved: dict[str, Version], registry: Registry) -> list[list[str]]:
    """Detect dependency cycles among resolved packages, returning cycle paths."""
    adj: dict[str, list[str]] = {}
    for pkg, ver in resolved.items():
        rel = registry.get_release(pkg, ver)
        deps = []
        if rel is not None:
            for d in rel.deps:
                dname = d.split("[", 1)[0].strip()
                if dname in resolved:
                    deps.append(dname)
        adj[pkg] = sorted(set(deps))

    color: dict[str, int] = {p: 0 for p in adj}  # 0=white, 1=gray, 2=black
    cycles: list[list[str]] = []
    stack: list[str] = []

    def dfs(u: str) -> None:
        color[u] = 1
        stack.append(u)
        for v in adj.get(u, ()):
            if color[v] == 1:
                idx = stack.index(v)
                cycles.append(stack[idx:] + [v])
            elif color[v] == 0:
                dfs(v)
        stack.pop()
        color[u] = 2

    for p in sorted(adj):
        if color[p] == 0:
            dfs(p)
    return cycles


def install_order(resolved: dict[str, Version], registry: Registry) -> list[str]:
    """Return topological install order (dependencies BEFORE dependents); raises ValueError on cycle."""
    cycles = detect_cycles(resolved, registry)
    if cycles:
        raise ValueError(f"Dependency cycle detected: {' -> '.join(cycles[0])}")

    in_deg: dict[str, int] = {p: 0 for p in resolved}
    dependents: dict[str, list[str]] = {p: [] for p in resolved}
    for pkg, ver in resolved.items():
        rel = registry.get_release(pkg, ver)
        if rel is None:
            continue
        for d in rel.deps:
            dname = d.split("[", 1)[0].strip()
            if dname in resolved:
                dependents[dname].append(pkg)
                in_deg[pkg] += 1

    ready = sorted(p for p, deg in in_deg.items() if deg == 0)
    order: list[str] = []
    while ready:
        cur = ready.pop(0)
        order.append(cur)
        for dep_on_cur in sorted(dependents[cur]):
            in_deg[dep_on_cur] -= 1
            if in_deg[dep_on_cur] == 0:
                ready.append(dep_on_cur)
                ready.sort()
    return order
''',
    "pkgsolve/lockfile.py": r'''from __future__ import annotations
from dataclasses import dataclass
from .constraints import parse_constraint
from .registry import Registry
from .version import Version, parse_version


@dataclass(frozen=True)
class Lockfile:
    packages: dict[str, Version]

    def to_dict(self) -> dict[str, str]:
        return {k: str(v) for k, v in sorted(self.packages.items())}

    @classmethod
    def from_dict(cls, raw: dict[str, str]) -> Lockfile:
        return cls(packages={k: parse_version(v) for k, v in raw.items()})


def verify_lockfile(lock: Lockfile, roots: dict[str, str], registry: Registry) -> list[str]:
    """Verify a lockfile satisfies all root and transitive constraints; return list of violations."""
    errors: list[str] = []
    for raw_name, expr in roots.items():
        pkg = raw_name.split("[", 1)[0].strip()
        if pkg not in lock.packages:
            errors.append(f"Missing root package {pkg!r} in lockfile")
            continue
        c = parse_constraint(expr)
        if not c.matches(lock.packages[pkg]):
            errors.append(f"Root {pkg}=={lock.packages[pkg]} violates {expr}")

    for pkg, ver in sorted(lock.packages.items()):
        rel = registry.get_release(pkg, ver)
        if rel is None:
            errors.append(f"Locked release {pkg}=={ver} not found in registry")
            continue
        for dep_raw, c in rel.deps.items():
            dname = dep_raw.split("[", 1)[0].strip()
            if dname not in lock.packages:
                errors.append(f"Missing transitive dependency {dname!r} required by {pkg}=={ver}")
            elif not c.matches(lock.packages[dname]):
                errors.append(f"Transitive {dname}=={lock.packages[dname]} violates {c.raw} (from {pkg})")
    return errors


def diff_lockfiles(old: Lockfile, new: Lockfile) -> dict[str, dict[str, str]]:
    added: dict[str, str] = {}
    removed: dict[str, str] = {}
    upgraded: dict[str, str] = {}
    downgraded: dict[str, str] = {}
    for k in sorted(set(old.packages) | set(new.packages)):
        ov = old.packages.get(k)
        nv = new.packages.get(k)
        if ov is None and nv is not None:
            added[k] = str(nv)
        elif nv is None and ov is not None:
            removed[k] = str(ov)
        elif ov is not None and nv is not None and ov != nv:
            if nv > ov:
                upgraded[k] = f"{ov} -> {nv}"
            else:
                downgraded[k] = f"{ov} -> {nv}"
    return {"added": added, "removed": removed, "upgraded": upgraded, "downgraded": downgraded}
''',
    "tests/test_smoke.py": r'''from pkgsolve import DependencySolver, Registry, parse_version


def test_smoke_simple_resolve():
    reg = Registry()
    reg.add("app", "1.0.0", {"lib": ">=1.0.0"})
    reg.add("lib", "1.2.0")
    sol = DependencySolver(reg).solve({"app": "==1.0.0"})
    assert sol == {"app": parse_version("1.0.0"), "lib": parse_version("1.2.0")}
''',
}

_HIDDEN_TESTS: dict[str, str] = {
    "tests/test_hidden.py": r'''import pytest
from pkgsolve import (
    DependencySolver,
    Lockfile,
    Registry,
    ResolutionError,
    SemVerError,
    detect_cycles,
    diff_lockfiles,
    install_order,
    parse_constraint,
    parse_version,
    verify_lockfile,
)


def test_semver2_precedence_prerelease_and_build():
    v1 = parse_version("1.0.0-alpha")
    v2 = parse_version("1.0.0-alpha.1")
    v3 = parse_version("1.0.0-alpha.beta")
    v4 = parse_version("1.0.0-beta")
    v5 = parse_version("1.0.0-beta.2")
    v6 = parse_version("1.0.0-beta.11")
    v7 = parse_version("1.0.0-rc.1")
    v8 = parse_version("1.0.0")
    ordered = [v1, v2, v3, v4, v5, v6, v7, v8]
    assert sorted(reversed(ordered)) == ordered
    # Build metadata ignored in equality and ordering!
    assert parse_version("1.2.3+build.1") == parse_version("1.2.3+build.99")
    assert not (parse_version("1.2.3+a") < parse_version("1.2.3+b"))
    with pytest.raises(SemVerError):
        parse_version("1.0.0-01")  # leading zero numeric prerelease


def test_caret_tilde_or_and_prerelease_opt_in():
    # Caret 0.x.y and 0.0.x rules!
    c1 = parse_constraint("^1.2.3")
    assert c1.matches(parse_version("1.9.9")) and not c1.matches(parse_version("2.0.0"))
    c0x = parse_constraint("^0.2.3")
    assert c0x.matches(parse_version("0.2.9")) and not c0x.matches(parse_version("0.3.0"))
    c00x = parse_constraint("^0.0.3")
    assert c00x.matches(parse_version("0.0.3")) and not c00x.matches(parse_version("0.0.4"))
    # Tilde rules
    t1 = parse_constraint("~1.2.3")
    assert t1.matches(parse_version("1.2.9")) and not t1.matches(parse_version("1.3.0"))
    t2 = parse_constraint("~1")
    assert t2.matches(parse_version("1.9.0")) and not t2.matches(parse_version("2.0.0"))
    # OR constraint + prerelease opt-in (1.2.0-alpha.1 excluded by ^1.0.0, included by >=1.2.0-alpha.1)
    c_or = parse_constraint("^1.0.0 || ^3.0.0")
    assert c_or.matches(parse_version("3.2.0")) and not c_or.matches(parse_version("2.0.0"))
    assert not c_or.matches(parse_version("1.2.0-alpha.1"))
    c_pre = parse_constraint(">=1.2.0-alpha.1, <2.0.0")
    assert c_pre.matches(parse_version("1.2.0-alpha.2"))
    assert not c_pre.matches(parse_version("1.3.0-alpha.1"))


def test_backtracking_diamond_and_yanked():
    reg = Registry()
    # Latest web 2.0 needs core >=2.0, while plugin 1.0 needs core <2.0 -> must backtrack web to 1.5!
    reg.add("web", "2.0.0", {"core": "^2.0.0"})
    reg.add("web", "1.5.0", {"core": "^1.0.0"})
    reg.add("plugin", "1.0.0", {"core": "^1.0.0"})
    reg.add("core", "2.1.0")
    reg.add("core", "1.4.0", yanked=True)
    reg.add("core", "1.3.0")

    sol = DependencySolver(reg).solve({"web": ">=1.0.0", "plugin": "^1.0.0"})
    assert sol == {
        "core": parse_version("1.3.0"),
        "plugin": parse_version("1.0.0"),
        "web": parse_version("1.5.0"),
    }
    # Unsatisfiable conflict raises ResolutionError with conflict details
    with pytest.raises(ResolutionError) as ei:
        DependencySolver(reg).solve({"web": "^2.0.0", "plugin": "^1.0.0"})
    assert len(ei.value.conflicts) >= 1


def test_extras_transitive_and_lockfile_preference():
    reg = Registry()
    reg.add("svc", "1.0.0", {"http": "^1.0.0"}, extras={"tls": {"crypto": "^2.0.0"}})
    reg.add("http", "1.2.0")
    reg.add("http", "1.1.0")
    reg.add("crypto", "2.1.0")
    reg.add("crypto", "2.0.0")

    sol = DependencySolver(reg).solve(
        {"svc[tls]": "^1.0.0"},
        preferred={"http": parse_version("1.1.0")},
    )
    assert sol["http"] == parse_version("1.1.0")
    assert sol["crypto"] == parse_version("2.1.0")


def test_install_order_cycles_and_lockfile_verify_diff():
    reg = Registry()
    reg.add("a", "1.0.0", {"b": "^1.0.0", "c": "^1.0.0"})
    reg.add("b", "1.0.0", {"c": "^1.0.0"})
    reg.add("c", "1.0.0")
    reg.add("c", "1.1.0")
    sol = DependencySolver(reg).solve({"a": "^1.0.0"})
    order = install_order(sol, reg)
    assert order == ["c", "b", "a"]

    lock1 = Lockfile({"a": parse_version("1.0.0"), "b": parse_version("1.0.0"), "c": parse_version("1.0.0")})
    lock2 = Lockfile({"a": parse_version("1.0.0"), "b": parse_version("1.0.0"), "c": parse_version("1.1.0")})
    assert verify_lockfile(lock1, {"a": "^1.0.0"}, reg) == []
    assert len(verify_lockfile(Lockfile({"a": parse_version("1.0.0")}), {"a": "^1.0.0"}, reg)) >= 1
    d = diff_lockfiles(lock1, lock2)
    assert d["upgraded"] == {"c": "1.0.0 -> 1.1.0"}

    # Cycle detection
    reg2 = Registry()
    reg2.add("x", "1.0.0", {"y": "^1.0.0"})
    reg2.add("y", "1.0.0", {"x": "^1.0.0"})
    cyc = detect_cycles({"x": parse_version("1.0.0"), "y": parse_version("1.0.0")}, reg2)
    assert len(cyc) >= 1
    with pytest.raises(ValueError):
        install_order({"x": parse_version("1.0.0"), "y": parse_version("1.0.0")}, reg2)
''',
}

REPO_SEMVER_SOLVER = HardRepoBlueprint(
    repo_id="semver_solver",
    split="train",
    summary="SemVer 2.0 parser/comparator, caret/tilde/OR constraints, backtracking SAT dependency solver with extras, lockfile verification, and cycle/install-order graph",
    files=_FILES,
    hidden_tests=_HIDDEN_TESTS,
    tasks=(
        HardTaskSpec(
            task_id="sv_01_prerelease_numeric_vs_alpha",
            kind="compound_bug",
            category="semver_ordering",
            title="SemVer prerelease ordering compares numbers lexicographically and ranks prerelease above release",
            description=(
                "SemVer 2.0 Section 11 precedence is violated in `pkgsolve/version.py`:\n"
                "1. `1.0.0-beta.11` sorts before `1.0.0-beta.2`, and alphanumeric prerelease identifiers sort before numeric ones.\n"
                "2. `1.0.0-rc.1` compares greater than `1.0.0`.\n"
                "3. Numeric prerelease identifiers with leading zeros (e.g. `1.0.0-01`) are not rejected with `SemVerError`.\n\n"
                "Fix prerelease parsing and comparison in `pkgsolve/version.py`."
            ),
            mutations=(
                ("pkgsolve/version.py", "            if len(ident) > 1 and ident.startswith(\"0\"):\n                raise SemVerError(f\"Numeric prerelease identifier cannot have leading zero: {ident!r}\")\n            parts.append(int(ident))", "            parts.append(ident)"),
                ("pkgsolve/version.py", "        if not self.prerelease:\n            return False\n        if not other.prerelease:\n            return True", "        if not self.prerelease:\n            return True\n        if not other.prerelease:\n            return False"),
            ),
        ),
        HardTaskSpec(
            task_id="sv_02_build_metadata_equality",
            kind="compound_bug",
            category="semver_ordering",
            title="Build metadata affects SemVer equality and hash breaking release lookups",
            description=(
                "Per SemVer 2.0 Section 10, build metadata (`+build.1` vs `+build.99`) MUST be ignored when determining "
                "version precedence and equality. Currently `parse_version('1.2.3+build.1') != parse_version('1.2.3+build.99')` "
                "and hashing includes `build`.\n\n"
                "Fix `Version.__eq__`, `__hash__`, and `__lt__` in `pkgsolve/version.py`."
            ),
            mutations=(
                ("pkgsolve/version.py", "        # SemVer 2.0 Section 10: build metadata MUST be ignored for precedence/equality!\n        return (self.major, self.minor, self.patch, self.prerelease) == (\n            other.major,\n            other.minor,\n            other.patch,\n            other.prerelease,\n        )", "        return (self.major, self.minor, self.patch, self.prerelease, self.build) == (\n            other.major,\n            other.minor,\n            other.patch,\n            other.prerelease,\n            other.build,\n        )"),
                ("pkgsolve/version.py", "    def __hash__(self) -> int:\n        return hash((self.major, self.minor, self.patch, self.prerelease))", "    def __hash__(self) -> int:\n        return hash((self.major, self.minor, self.patch, self.prerelease, self.build))"),
            ),
        ),
        HardTaskSpec(
            task_id="sv_03_caret_zero_major_and_zero_minor",
            kind="compound_bug",
            category="constraints",
            title="Caret ranges (^0.2.3 and ^0.0.3) allow breaking minor/patch bumps",
            description=(
                "Caret range expansion in `pkgsolve/constraints.py` always caps at `< (major+1).0.0`, which violates "
                "SemVer caret rules for `0.x.y` (must cap at `< 0.(minor+1).0`) and `0.0.x` (must cap at `< 0.0.(patch+1)`).\n\n"
                "Fix `_expand_caret` and `_expand_tilde` in `pkgsolve/constraints.py`."
            ),
            mutations=(
                ("pkgsolve/constraints.py", "    if v.major > 0:\n        hi = Comparator(\"<\", Version(v.major + 1, 0, 0))\n    elif v.minor > 0:\n        hi = Comparator(\"<\", Version(0, v.minor + 1, 0))\n    else:\n        hi = Comparator(\"<\", Version(0, 0, v.patch + 1))", "    hi = Comparator(\"<\", Version(v.major + 1, 0, 0))"),
                ("pkgsolve/constraints.py", "    if parts_count == 1:\n        hi = Comparator(\"<\", Version(v.major + 1, 0, 0))\n    else:\n        hi = Comparator(\"<\", Version(v.major, v.minor + 1, 0))", "    hi = Comparator(\"<\", Version(v.major, v.minor + 1, 0))"),
            ),
        ),
        HardTaskSpec(
            task_id="sv_04_prerelease_opt_in_and_or_clauses",
            kind="compound_bug",
            category="constraints",
            title="Prereleases leak into normal ranges and OR (||) clauses fail parsing",
            description=(
                "Two constraint evaluation bugs in `pkgsolve/constraints.py`:\n"
                "1. Normal ranges like `^1.0.0` match prerelease `1.2.0-alpha.1`, while `>=1.2.0-alpha.1, <2.0.0` "
                "wrongly matches `1.3.0-alpha.1` (prereleases should only match when a comparator in the same AND-clause "
                "explicitly specifies a prerelease on the same `(major, minor, patch)` tuple!).\n"
                "2. Disjunctive OR constraints (`^1.0.0 || ^3.0.0`) fail to parse or require ALL clauses instead of ANY.\n\n"
                "Fix prerelease opt-in and OR-clause matching in `pkgsolve/constraints.py`."
            ),
            mutations=(
                ("pkgsolve/constraints.py", "    def matches(self, v: Version, *, include_prerelease: bool = False) -> bool:\n        if v.is_prerelease and not include_prerelease and not self.allows_prerelease_for(v):\n            return False\n        return all(c.matches(v) for c in self.comparators)", "    def matches(self, v: Version, *, include_prerelease: bool = False) -> bool:\n        return all(c.matches(v) for c in self.comparators)"),
                ("pkgsolve/constraints.py", "    def matches(self, v: Version, *, include_prerelease: bool = False) -> bool:\n        return any(cl.matches(v, include_prerelease=include_prerelease) for cl in self.clauses)", "    def matches(self, v: Version, *, include_prerelease: bool = False) -> bool:\n        return all(cl.matches(v, include_prerelease=include_prerelease) for cl in self.clauses)"),
            ),
        ),
        HardTaskSpec(
            task_id="sv_05_backtracking_diamond_solver",
            kind="feature_impl",
            category="sat_solver",
            title="Implement backtracking diamond dependency solver in DependencySolver.solve",
            description=(
                "The current solver picks the newest version of each package greedily without backtracking, causing "
                "satisfiable diamond constraints (where `web 2.0` needs `core ^2.0`, `web 1.5` needs `core ^1.0`, "
                "and `plugin 1.0` needs `core ^1.0`) to fail.\n\n"
                "Implement full backtracking resolution in `pkgsolve/solver.py` verifying already-selected packages "
                "against newly discovered transitive constraints, backtracking on conflicts, preferring `preferred` "
                "versions when compatible, and raising `ResolutionError` with populated `conflicts` when unsatisfiable."
            ),
            mutations=(
                ("pkgsolve/solver.py", "            for cand in pick_cands:\n                nxt_sel = dict(selected)\n                nxt_sel[pick_pkg] = cand\n                ans = backtrack(nxt_sel, exs)\n                if ans is not None:\n                    return ans\n            return None", "            nxt_sel = dict(selected)\n            nxt_sel[pick_pkg] = pick_cands[0]\n            return backtrack(nxt_sel, exs)"),
                ("pkgsolve/solver.py", "            # Verify every already-selected package still satisfies ALL accumulated constraints!\n            for pkg, rel in selected.items():\n                for c in cons.get(pkg, ()):\n                    if not c.matches(rel.version):\n                        conflict_log.append(f\"{pkg}=={rel.version} violates {c.raw}\")\n                        return None", "            for pkg, rel in selected.items():\n                pass"),
            ),
        ),
        HardTaskSpec(
            task_id="sv_06_yanked_exclusion_and_preferred_override",
            kind="compound_bug",
            category="registry_solver",
            title="Solver picks yanked releases for fresh installs and ignores preferred lockfile versions",
            description=(
                "Two release-selection bugs across `pkgsolve/registry.py` and `pkgsolve/solver.py`:\n"
                "1. Fresh resolutions pick yanked versions (`core 1.4.0` marked `yanked=True`) instead of excluding yanked "
                "releases unless explicitly pinned in `preferred`.\n"
                "2. Passing `preferred={'http': Version(1,1,0)}` still upgrades `http` to `1.2.0` instead of preferring "
                "the locked compatible version first.\n\n"
                "Fix yanked filtering and preferred candidate ordering across `registry.py` and `solver.py`."
            ),
            mutations=(
                ("pkgsolve/registry.py", "        if include_yanked:\n            return list(rels)\n        return [r for r in rels if not r.yanked]", "        return list(rels)"),
                ("pkgsolve/solver.py", "            if pkg in pref_map:\n                pv = pref_map[pkg]\n                valid.sort(key=lambda r: (0 if r.version == pv else 1, -r.version.major, -r.version.minor, -r.version.patch))\n                # Ensure exact SemVer descending order among non-preferred\n                pref_list = [r for r in valid if r.version == pv]\n                other_list = sorted([r for r in valid if r.version != pv], key=lambda r: r.version, reverse=True)\n                valid = pref_list + other_list", "            pass"),
            ),
        ),
        HardTaskSpec(
            task_id="sv_07_optional_extras_resolution",
            kind="feature_impl",
            category="extras",
            title="Implement optional package extras (`pkg[extra1,extra2]`) parsing and transitive resolution",
            description=(
                "Add optional dependency extras support across `pkgsolve/solver.py`:\n"
                "1. Parse `pkg[extra1,extra2]` in both root requirements and transitive dependency names.\n"
                "2. Merge extra dependencies from `rel.extras[extra_name]` into the active constraint set whenever "
                "`extra_name` is requested for `pkg` (even if an extra is requested AFTER `pkg` was already chosen!).\n"
                "3. Reject unknown extra names on a candidate release by treating that candidate as a conflict/failure."
            ),
            mutations=(
                ("pkgsolve/solver.py", "def _parse_pkg_spec(raw: str) -> tuple[str, tuple[str, ...]]:\n    \"\"\"Parse 'pkg[extra1,extra2]' into `(name, extras)`.\"\"\"\n    if \"[\" in raw and raw.endswith(\"]\"):\n        name, inner = raw.split(\"[\", 1)\n        extras = tuple(sorted(e.strip() for e in inner[:-1].split(\",\") if e.strip()))\n        return name.strip(), extras\n    return raw.strip(), ()", "def _parse_pkg_spec(raw: str) -> tuple[str, tuple[str, ...]]:\n    return raw.strip(), ()"),
                ("pkgsolve/solver.py", "                for ex_name in exs.get(pkg, ()):\n                    if ex_name not in rel.extras:\n                        raise ResolutionError(f\"Unknown extra {ex_name!r} on {pkg}=={rel.version}\")\n                    for dep_raw, c in rel.extras[ex_name].items():\n                        dname, dex = _parse_pkg_spec(dep_raw)\n                        cons.setdefault(dname, []).append(c)\n                        if dex:\n                            exs.setdefault(dname, set()).update(dex)", "                pass"),
            ),
        ),
        HardTaskSpec(
            task_id="sv_08_topological_install_order_and_cycles",
            kind="feature_impl",
            category="dependency_graph",
            title="Implement cycle detection and deterministic topological install_order",
            description=(
                "Implement `detect_cycles(resolved, registry)` and `install_order(resolved, registry)` in `pkgsolve/graph.py`:\n"
                "1. `detect_cycles` finds directed dependency cycles among resolved packages and returns list of cycle paths.\n"
                "2. `install_order` raises `ValueError` if any cycle exists; otherwise returns a deterministic topological "
                "ordering where every package appears AFTER all of its dependencies (tie-breaking lexicographically)."
            ),
            mutations=(
                ("pkgsolve/graph.py", "    for p in sorted(adj):\n        if color[p] == 0:\n            dfs(p)\n    return cycles", "    return []"),
                ("pkgsolve/graph.py", "    while ready:\n        cur = ready.pop(0)\n        order.append(cur)\n        for dep_on_cur in sorted(dependents[cur]):\n            in_deg[dep_on_cur] -= 1\n            if in_deg[dep_on_cur] == 0:\n                ready.append(dep_on_cur)\n                ready.sort()\n    return order", "    return sorted(resolved.keys())"),
            ),
        ),
        HardTaskSpec(
            task_id="sv_09_lockfile_verify_and_diff",
            kind="feature_impl",
            category="lockfile",
            title="Implement transitive lockfile verification and semantic lockfile diffing",
            description=(
                "Implement `verify_lockfile(lock, roots, registry)` and `diff_lockfiles(old, new)` in `pkgsolve/lockfile.py`:\n"
                "1. `verify_lockfile` checks that every root requirement AND every transitive dependency of every locked "
                "package exists in `lock.packages`, exists in `registry`, and satisfies its version constraint, returning "
                "a list of error messages (empty list when valid).\n"
                "2. `diff_lockfiles` classifies package changes into `added`, `removed`, `upgraded` (`old -> new` when "
                "`new > old`), and `downgraded` (`old -> new` when `new < old`)."
            ),
            mutations=(
                ("pkgsolve/lockfile.py", "    for pkg, ver in sorted(lock.packages.items()):\n        rel = registry.get_release(pkg, ver)\n        if rel is None:\n            errors.append(f\"Locked release {pkg}=={ver} not found in registry\")\n            continue\n        for dep_raw, c in rel.deps.items():\n            dname = dep_raw.split(\"[\", 1)[0].strip()\n            if dname not in lock.packages:\n                errors.append(f\"Missing transitive dependency {dname!r} required by {pkg}=={ver}\")\n            elif not c.matches(lock.packages[dname]):\n                errors.append(f\"Transitive {dname}=={lock.packages[dname]} violates {c.raw} (from {pkg})\")", "    pass"),
                ("pkgsolve/lockfile.py", "        elif ov is not None and nv is not None and ov != nv:\n            if nv > ov:\n                upgraded[k] = f\"{ov} -> {nv}\"\n            else:\n                downgraded[k] = f\"{ov} -> {nv}\"", "        pass"),
            ),
        ),
        HardTaskSpec(
            task_id="sv_10_prerelease_length_and_alpha_compare",
            kind="compound_bug",
            category="semver_ordering",
            title="Prerelease comparison reverses numeric-vs-alphanumeric precedence and shorter-vs-longer tuples",
            description=(
                "Two subtle SemVer 2.0 Section 11.4 bugs in `pkgsolve/version.py`:\n"
                "1. Numeric identifiers (e.g. `1` in `alpha.1`) compare GREATER than alphanumeric identifiers (`beta` in `alpha.beta`) instead of lower.\n"
                "2. When one prerelease tuple is a prefix of another (`1.0.0-alpha` vs `1.0.0-alpha.1`), the longer tuple sorts first instead of larger.\n\n"
                "Fix `Version.__lt__` in `pkgsolve/version.py`."
            ),
            mutations=(
                ("pkgsolve/version.py", "            if isinstance(a, int):\n                return True\n            if isinstance(b, int):\n                return False", "            if isinstance(a, int):\n                return False\n            if isinstance(b, int):\n                return True"),
                ("pkgsolve/version.py", "        return len(self.prerelease) < len(other.prerelease)", "        return len(self.prerelease) > len(other.prerelease)"),
            ),
        ),
        HardTaskSpec(
            task_id="sv_11_partial_tilde_and_caret_parsing",
            kind="compound_bug",
            category="constraints",
            title="Partial version shorthands (~1, ^0.2) fail parsing and ~1 caps at minor instead of major",
            description=(
                "Partial constraints like `~1` or `^0.2` fail to parse because `_parse_partial` requires full `X.Y.Z`, "
                "and `_expand_tilde` does not distinguish 1-segment `~1` (`>=1.0.0, <2.0.0`) from 2/3-segment `~1.2.3` "
                "(`>=1.2.3, <1.3.0`).\n\n"
                "Fix partial version parsing and tilde expansion in `pkgsolve/constraints.py`."
            ),
            mutations=(
                ("pkgsolve/constraints.py", "    if len(segs) == 1 and segs[0].isdigit():\n        return Version(int(segs[0]), 0, 0), 1\n    if len(segs) == 2 and all(x.isdigit() for x in segs):\n        return Version(int(segs[0]), int(segs[1]), 0), 2", "    pass"),
                ("pkgsolve/constraints.py", "    if parts_count == 1:\n        hi = Comparator(\"<\", Version(v.major + 1, 0, 0))", "    if False:\n        hi = Comparator(\"<\", Version(v.major + 1, 0, 0))"),
            ),
        ),
        HardTaskSpec(
            task_id="sv_12_registry_sort_and_conflict_reporting",
            kind="compound_bug",
            category="registry_solver",
            title="Registry orders releases oldest-first and ResolutionError omits conflict explanations",
            description=(
                "Two solver usability bugs across `pkgsolve/registry.py` and `pkgsolve/solver.py`:\n"
                "1. `Registry` stores releases ascending (oldest first), causing the solver to pick ancient versions "
                "instead of newest compatible versions.\n"
                "2. When resolution fails, `ResolutionError.conflicts` is always empty instead of recording conflict reasons.\n\n"
                "Fix release ordering and conflict logging."
            ),
            mutations=(
                ("pkgsolve/registry.py", "        bucket.sort(key=lambda r: r.version, reverse=True)", "        bucket.sort(key=lambda r: r.version)"),
                ("pkgsolve/solver.py", "            raise ResolutionError(f\"Dependency resolution failed: {summary}\", conflicts=conflict_log)", "            raise ResolutionError(\"Dependency resolution failed\", conflicts=[])"),
            ),
        ),
        HardTaskSpec(
            task_id="sv_13_mrv_and_extra_repropagation",
            kind="compound_bug",
            category="sat_solver",
            title="Late-discovered extras on already-selected packages are dropped and backtracking skips valid candidates",
            description=(
                "In `pkgsolve/solver.py`, when package `A` is selected before another package requests `A[tls]`, "
                "the newly required extra's dependencies are never re-propagated, and `collect_constraints` loses "
                "already-active extras.\n\n"
                "Fix extra re-propagation and constraint collection in `pkgsolve/solver.py`."
            ),
            mutations=(
                ("pkgsolve/solver.py", "                # If new extras appeared for an already-selected package, propagate them!\n                if exs.get(pkg, set()) - active_extras.get(pkg, set()):\n                    return backtrack(selected, exs)", "                pass"),
                ("pkgsolve/solver.py", "            exs: dict[str, set[str]] = {k: set(v) for k, v in active_extras.items()}", "            exs: dict[str, set[str]] = {}"),
            ),
        ),
        HardTaskSpec(
            task_id="sv_14_or_constraint_parser_splitting",
            kind="compound_bug",
            category="constraints",
            title="Constraint parser fails on || disjunctions and rejects valid compound comma constraints",
            description=(
                "`parse_constraint('^1.0.0 || ^3.0.0')` fails because `parse_constraint` does not split on `||` into "
                "disjunctive `VersionRange` clauses, and `allows_prerelease_for` checks any prerelease regardless of "
                "matching `(major, minor, patch)`.\n\n"
                "Fix `parse_constraint` and `allows_prerelease_for` in `pkgsolve/constraints.py`."
            ),
            mutations=(
                ("pkgsolve/constraints.py", "    or_parts = [p.strip() for p in expr.split(\"||\")]", "    or_parts = [expr.strip()]"),
                ("pkgsolve/constraints.py", "        return any(\n            c.version.is_prerelease and c.version.base_tuple == v.base_tuple\n            for c in self.comparators\n        )", "        return any(c.version.is_prerelease for c in self.comparators)"),
            ),
        ),
        HardTaskSpec(
            task_id="sv_15_graph_reverse_edges_bug",
            kind="compound_bug",
            category="dependency_graph",
            title="install_order emits dependents before dependencies and misses cycles via self/mutual deps",
            description=(
                "`install_order` builds edges backwards (emitting `['a', 'b', 'c']` instead of `['c', 'b', 'a']`) and "
                "`detect_cycles` fails to mark nodes gray/black properly (missing mutual cycles `x <-> y`).\n\n"
                "Fix cycle DFS and edge direction in `pkgsolve/graph.py`."
            ),
            mutations=(
                ("pkgsolve/graph.py", "                dependents[dname].append(pkg)\n                in_deg[pkg] += 1", "                dependents[pkg].append(dname)\n                in_deg[dname] += 1"),
                ("pkgsolve/graph.py", "            if color[v] == 1:\n                idx = stack.index(v)\n                cycles.append(stack[idx:] + [v])", "            if False:\n                cycles.append([u, v])"),
            ),
        ),
        HardTaskSpec(
            task_id="sv_16_lockfile_missing_root_and_parse",
            kind="compound_bug",
            category="lockfile",
            title="verify_lockfile skips missing roots/releases and diff_lockfiles ignores removed/added packages",
            description=(
                "Two lockfile tool defects in `pkgsolve/lockfile.py`:\n"
                "1. `verify_lockfile` silently ignores missing root packages and missing transitive dependencies.\n"
                "2. `diff_lockfiles` swaps `upgraded` and `downgraded` directions.\n\n"
                "Fix `verify_lockfile` and `diff_lockfiles` in `pkgsolve/lockfile.py`."
            ),
            mutations=(
                ("pkgsolve/lockfile.py", "        if pkg not in lock.packages:\n            errors.append(f\"Missing root package {pkg!r} in lockfile\")\n            continue", "        if pkg not in lock.packages:\n            continue"),
                ("pkgsolve/lockfile.py", "            if nv > ov:\n                upgraded[k] = f\"{ov} -> {nv}\"\n            else:\n                downgraded[k] = f\"{ov} -> {nv}\"", "            if nv < ov:\n                upgraded[k] = f\"{ov} -> {nv}\"\n            else:\n                downgraded[k] = f\"{ov} -> {nv}\""),
            ),
        ),
        HardTaskSpec(
            task_id="sv_17_comparator_bounds_and_not_eq",
            kind="compound_bug",
            category="constraints",
            title="Comparator '<' acts like '<=' and caret upper bound allows exact next major version",
            description=(
                "Range boundary checks in `pkgsolve/constraints.py` have off-by-one boundary defects:\n"
                "1. `Comparator.matches` uses `<=` for `<`, causing `^1.2.3` (`<2.0.0`) and `~1.2.3` (`<1.3.0`) to match "
                "the excluded upper bound.\n"
                "2. `Comparator` rejects `!=` operator.\n\n"
                "Fix `Comparator.matches` in `pkgsolve/constraints.py`."
            ),
            mutations=(
                ("pkgsolve/constraints.py", "        if self.op == \"!=\":\n            return v != self.version\n        if self.op == \"<\":\n            return v < self.version", "        if self.op == \"<\":\n            return v <= self.version"),
            ),
        ),
        HardTaskSpec(
            task_id="sv_18_preferred_sort_and_caret_zero_patch",
            kind="compound_bug",
            category="sat_solver",
            title="Preferred version ordering drops non-preferred fallbacks and ^0.0.x matches 0.0.(x+1)",
            description=(
                "Two interacting bugs across `pkgsolve/constraints.py` and `pkgsolve/solver.py`:\n"
                "1. `^0.0.3` uses `v.minor + 1` instead of `v.patch + 1`, matching `0.0.4`.\n"
                "2. When `preferred` contains a version for a package, `candidates_for` drops all other valid versions "
                "(preventing backtracking if the preferred version conflicts with a new constraint!).\n\n"
                "Fix `_expand_caret` and `candidates_for`."
            ),
            mutations=(
                ("pkgsolve/constraints.py", "    else:\n        hi = Comparator(\"<\", Version(0, 0, v.patch + 1))", "    else:\n        hi = Comparator(\"<\", Version(0, v.minor + 1, 0))"),
                ("pkgsolve/solver.py", "                valid = pref_list + other_list", "                valid = pref_list if pref_list else other_list"),
            ),
        ),
    ),
)
