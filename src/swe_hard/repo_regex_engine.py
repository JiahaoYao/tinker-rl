"""Train Hard SWE Repo 7: `regex_engine` — From-Scratch Backtracking Regex Engine (Captures, Lazy, Lookahead, Backrefs).

7 interconnected source files (~640 LOC) + passing `tests/test_smoke.py` + 18 hard multi-file tasks.
"""

from __future__ import annotations

from swe_hard.schema import HardRepoBlueprint, HardTaskSpec

_FILES: dict[str, str] = {
    "recore/__init__.py": (
        "from .flags import IGNORECASE, MULTILINE, DOTALL\n"
        "from .parser import RegexError, parse_regex\n"
        "from .matcher import Match, Pattern, compile_regex, match, search, findall, split, sub\n\n"
        "__all__ = [\n"
        "    'IGNORECASE', 'MULTILINE', 'DOTALL', 'RegexError', 'parse_regex',\n"
        "    'Match', 'Pattern', 'compile_regex', 'match', 'search', 'findall', 'split', 'sub',\n"
        "]\n"
    ),
    "recore/flags.py": r'''from __future__ import annotations

IGNORECASE = 1
MULTILINE = 2
DOTALL = 4
''',
    "recore/charclass.py": r'''from __future__ import annotations
from dataclasses import dataclass
from .flags import IGNORECASE


def _is_word(ch: str) -> bool:
    return ch.isalnum() or ch == "_"


def match_shorthand(code: str, ch: str) -> bool:
    if code == "d":
        return ch.isdigit()
    if code == "D":
        return not ch.isdigit()
    if code == "w":
        return _is_word(ch)
    if code == "W":
        return not _is_word(ch)
    if code == "s":
        return ch.isspace()
    if code == "S":
        return not ch.isspace()
    raise ValueError(f"Unknown shorthand \\{code}")


@dataclass(frozen=True)
class CharClass:
    items: tuple[tuple[str, str | tuple[str, str]], ...]  # ("lit", c) | ("range", (a,b)) | ("short", code)
    negated: bool = False

    def matches(self, ch: str, flags: int = 0) -> bool:
        ignore = bool(flags & IGNORECASE)
        c_cmp = ch.lower() if ignore else ch
        hit = False
        for kind, val in self.items:
            if kind == "lit":
                assert isinstance(val, str)
                v_cmp = val.lower() if ignore else val
                if c_cmp == v_cmp:
                    hit = True
                    break
            elif kind == "range":
                assert isinstance(val, tuple)
                lo, hi = val
                if ignore:
                    if lo.lower() <= c_cmp <= hi.lower():
                        hit = True
                        break
                else:
                    if lo <= ch <= hi:
                        hit = True
                        break
            elif kind == "short":
                assert isinstance(val, str)
                if match_shorthand(val, ch):
                    hit = True
                    break
        return (not hit) if self.negated else hit
''',
    "recore/ast_nodes.py": r'''from __future__ import annotations
from dataclasses import dataclass
from .charclass import CharClass


class Node:
    pass


@dataclass(frozen=True)
class Empty(Node):
    pass


@dataclass(frozen=True)
class Literal(Node):
    ch: str


@dataclass(frozen=True)
class Dot(Node):
    pass


@dataclass(frozen=True)
class Shorthand(Node):
    code: str  # d, D, w, W, s, S


@dataclass(frozen=True)
class ClassNode(Node):
    cclass: CharClass


@dataclass(frozen=True)
class Anchor(Node):
    kind: str  # "^", "$", "b", "B"


@dataclass(frozen=True)
class Backref(Node):
    group_idx: int


@dataclass(frozen=True)
class Seq(Node):
    items: tuple[Node, ...]


@dataclass(frozen=True)
class Alt(Node):
    branches: tuple[Node, ...]


@dataclass(frozen=True)
class Repeat(Node):
    node: Node
    min_rep: int
    max_rep: int | None  # None = infinity
    lazy: bool = False


@dataclass(frozen=True)
class Group(Node):
    node: Node
    group_idx: int | None  # None for non-capturing (?:...)
    name: str | None = None


@dataclass(frozen=True)
class Lookahead(Node):
    node: Node
    positive: bool = True
''',
    "recore/parser.py": r'''from __future__ import annotations
from .ast_nodes import (
    Alt,
    Anchor,
    Backref,
    ClassNode,
    Dot,
    Empty,
    Group,
    Literal,
    Lookahead,
    Node,
    Repeat,
    Seq,
    Shorthand,
)
from .charclass import CharClass


class RegexError(ValueError):
    """Raised on malformed regular expression syntax."""


class _RegexParser:
    def __init__(self, pattern: str) -> None:
        self.pat = pattern
        self.pos = 0
        self.n = len(pattern)
        self.num_groups = 0
        self.named_groups: dict[str, int] = {}

    def peek(self) -> str | None:
        return self.pat[self.pos] if self.pos < self.n else None

    def parse(self) -> tuple[Node, int, dict[str, int]]:
        node = self.parse_alt()
        if self.pos != self.n:
            raise RegexError(f"Unexpected character {self.pat[self.pos]!r} at pos {self.pos}")
        return node, self.num_groups, dict(self.named_groups)

    def parse_alt(self) -> Node:
        branches = [self.parse_seq()]
        while self.peek() == "|":
            self.pos += 1
            branches.append(self.parse_seq())
        return branches[0] if len(branches) == 1 else Alt(tuple(branches))

    def parse_seq(self) -> Node:
        items: list[Node] = []
        while self.pos < self.n and self.pat[self.pos] not in "|)":
            items.append(self.parse_quantified())
        if not items:
            return Empty()
        return items[0] if len(items) == 1 else Seq(tuple(items))

    def parse_quantified(self) -> Node:
        atom = self.parse_atom()
        while self.pos < self.n and self.pat[self.pos] in "*+?{":
            ch = self.pat[self.pos]
            if ch == "*":
                self.pos += 1
                mn, mx = 0, None
            elif ch == "+":
                self.pos += 1
                mn, mx = 1, None
            elif ch == "?":
                self.pos += 1
                mn, mx = 0, 1
            else:  # {m}, {m,}, {m,n}
                mn, mx = self._parse_brace_quant()
            lazy = False
            if self.peek() == "?":
                self.pos += 1
                lazy = True
            atom = Repeat(atom, mn, mx, lazy=lazy)
        return atom

    def _parse_brace_quant(self) -> tuple[int, int | None]:
        start = self.pos
        self.pos += 1  # '{'
        end = self.pat.find("}", self.pos)
        if end < 0:
            raise RegexError(f"Unclosed quantifier brace at {start}")
        inner = self.pat[self.pos : end]
        self.pos = end + 1
        if "," in inner:
            a, b = inner.split(",", 1)
            if not a.isdigit():
                raise RegexError(f"Invalid quantifier {{{inner}}}")
            mn = int(a)
            if b == "":
                mx = None
            elif b.isdigit():
                mx = int(b)
                if mx < mn:
                    raise RegexError(f"Quantifier max < min: {{{inner}}}")
            else:
                raise RegexError(f"Invalid quantifier {{{inner}}}")
            return mn, mx
        if not inner.isdigit():
            raise RegexError(f"Invalid quantifier {{{inner}}}")
        v = int(inner)
        return v, v

    def parse_atom(self) -> Node:
        ch = self.pat[self.pos]
        if ch in "*+?":
            raise RegexError(f"Nothing to repeat at pos {self.pos}")
        if ch == ".":
            self.pos += 1
            return Dot()
        if ch == "^":
            self.pos += 1
            return Anchor("^")
        if ch == "$":
            self.pos += 1
            return Anchor("$")
        if ch == "\\":
            return self._parse_escape()
        if ch == "[":
            return self._parse_charclass()
        if ch == "(":
            return self._parse_group()
        self.pos += 1
        return Literal(ch)

    def _parse_escape(self) -> Node:
        self.pos += 1
        if self.pos >= self.n:
            raise RegexError("Trailing backslash")
        ch = self.pat[self.pos]
        self.pos += 1
        if ch in "dDwWsS":
            return Shorthand(ch)
        if ch in "bB":
            return Anchor(ch)
        if ch.isdigit() and ch != "0":
            idx = int(ch)
            if idx > self.num_groups:
                raise RegexError(f"Invalid backreference \\{idx}")
            return Backref(idx)
        esc_map = {"n": "\n", "t": "\t", "r": "\r"}
        return Literal(esc_map.get(ch, ch))

    def _parse_charclass(self) -> ClassNode:
        start = self.pos
        self.pos += 1  # '['
        negated = False
        if self.peek() == "^":
            negated = True
            self.pos += 1
        items: list[tuple[str, str | tuple[str, str]]] = []
        first = True
        while self.pos < self.n:
            if self.pat[self.pos] == "]" and not first:
                self.pos += 1
                return ClassNode(CharClass(tuple(items), negated=negated))
            first = False
            kind, val = self._read_cc_item()
            if kind == "lit" and self.pos + 1 < self.n and self.pat[self.pos] == "-" and self.pat[self.pos + 1] != "]":
                self.pos += 1  # '-'
                k2, v2 = self._read_cc_item()
                if k2 != "lit":
                    raise RegexError(f"Invalid range in character class at {start}")
                assert isinstance(val, str) and isinstance(v2, str)
                if ord(val) > ord(v2):
                    raise RegexError(f"Bad character range {val}-{v2}")
                items.append(("range", (val, v2)))
            else:
                items.append((kind, val))
        raise RegexError(f"Unterminated character class at {start}")

    def _read_cc_item(self) -> tuple[str, str]:
        ch = self.pat[self.pos]
        self.pos += 1
        if ch == "\\":
            if self.pos >= self.n:
                raise RegexError("Trailing backslash in character class")
            c2 = self.pat[self.pos]
            self.pos += 1
            if c2 in "dDwWsS":
                return ("short", c2)
            return ("lit", {"n": "\n", "t": "\t", "r": "\r"}.get(c2, c2))
        return ("lit", ch)

    def _parse_group(self) -> Node:
        start = self.pos
        self.pos += 1  # '('
        if self.pat.startswith("?:", self.pos):
            self.pos += 2
            inner = self.parse_alt()
            self._expect_rparen(start)
            return Group(inner, group_idx=None)
        if self.pat.startswith("?=", self.pos):
            self.pos += 2
            inner = self.parse_alt()
            self._expect_rparen(start)
            return Lookahead(inner, positive=True)
        if self.pat.startswith("?!", self.pos):
            self.pos += 2
            inner = self.parse_alt()
            self._expect_rparen(start)
            return Lookahead(inner, positive=False)
        name: str | None = None
        if self.pat.startswith("?P<", self.pos):
            self.pos += 3
            gt = self.pat.find(">", self.pos)
            if gt < 0:
                raise RegexError(f"Unterminated group name at {start}")
            name = self.pat[self.pos : gt]
            if not name or not name.isidentifier():
                raise RegexError(f"Invalid group name: {name!r}")
            self.pos = gt + 1
        self.num_groups += 1
        gidx = self.num_groups
        if name is not None:
            if name in self.named_groups:
                raise RegexError(f"Duplicate group name: {name!r}")
            self.named_groups[name] = gidx
        inner = self.parse_alt()
        self._expect_rparen(start)
        return Group(inner, group_idx=gidx, name=name)

    def _expect_rparen(self, start: int) -> None:
        if self.peek() != ")":
            raise RegexError(f"Unclosed group starting at pos {start}")
        self.pos += 1


def parse_regex(pattern: str) -> tuple[Node, int, dict[str, int]]:
    return _RegexParser(pattern).parse()
''',
    "recore/engine.py": r'''from __future__ import annotations
from typing import Iterator
from .ast_nodes import (
    Alt,
    Anchor,
    Backref,
    ClassNode,
    Dot,
    Empty,
    Group,
    Literal,
    Lookahead,
    Node,
    Repeat,
    Seq,
    Shorthand,
)
from .charclass import _is_word, match_shorthand
from .flags import DOTALL, IGNORECASE, MULTILINE

Captures = tuple[tuple[int, int] | None, ...]


def _check_anchor(kind: str, text: str, pos: int, flags: int) -> bool:
    n = len(text)
    if kind == "^":
        if pos == 0:
            return True
        return bool(flags & MULTILINE) and text[pos - 1] == "\n"
    if kind == "$":
        if pos == n:
            return True
        return bool(flags & MULTILINE) and text[pos] == "\n"
    if kind in ("b", "B"):
        left_w = pos > 0 and _is_word(text[pos - 1])
        right_w = pos < n and _is_word(text[pos])
        is_bound = left_w != right_w
        return is_bound if kind == "b" else (not is_bound)
    return False


def eval_node(
    node: Node,
    text: str,
    pos: int,
    caps: Captures,
    flags: int,
) -> Iterator[tuple[int, Captures]]:
    """Backtracking generator yielding all `(end_pos, updated_captures)` in exact greedy/lazy priority order."""
    n = len(text)

    if isinstance(node, Empty):
        yield pos, caps
        return

    if isinstance(node, Literal):
        if pos < n:
            tc, nc = text[pos], node.ch
            if (tc.lower() == nc.lower()) if (flags & IGNORECASE) else (tc == nc):
                yield pos + 1, caps
        return

    if isinstance(node, Dot):
        if pos < n and (bool(flags & DOTALL) or text[pos] != "\n"):
            yield pos + 1, caps
        return

    if isinstance(node, Shorthand):
        if pos < n and match_shorthand(node.code, text[pos]):
            yield pos + 1, caps
        return

    if isinstance(node, ClassNode):
        if pos < n and node.cclass.matches(text[pos], flags):
            yield pos + 1, caps
        return

    if isinstance(node, Anchor):
        if _check_anchor(node.kind, text, pos, flags):
            yield pos, caps
        return

    if isinstance(node, Backref):
        span = caps[node.group_idx - 1] if 1 <= node.group_idx <= len(caps) else None
        if span is None:
            return
        captured = text[span[0] : span[1]]
        end = pos + len(captured)
        if end <= n:
            seg = text[pos:end]
            if (seg.lower() == captured.lower()) if (flags & IGNORECASE) else (seg == captured):
                yield end, caps
        return

    if isinstance(node, Lookahead):
        matched_any = False
        for _ep, _caps in eval_node(node.node, text, pos, caps, flags):
            matched_any = True
            if node.positive:
                yield pos, _caps
            break
        if (not node.positive) and (not matched_any):
            yield pos, caps
        return

    if isinstance(node, Group):
        for ep, new_caps in eval_node(node.node, text, pos, caps, flags):
            if node.group_idx is not None:
                lst = list(new_caps)
                lst[node.group_idx - 1] = (pos, ep)
                yield ep, tuple(lst)
            else:
                yield ep, new_caps
        return

    if isinstance(node, Alt):
        for br in node.branches:
            yield from eval_node(br, text, pos, caps, flags)
        return

    if isinstance(node, Seq):
        def _run_seq(idx: int, cur_p: int, cur_c: Captures) -> Iterator[tuple[int, Captures]]:
            if idx == len(node.items):
                yield cur_p, cur_c
                return
            for np, nc in eval_node(node.items[idx], text, cur_p, cur_c, flags):
                yield from _run_seq(idx + 1, np, nc)

        yield from _run_seq(0, pos, caps)
        return

    if isinstance(node, Repeat):
        def _rep(count: int, cur_p: int, cur_c: Captures) -> Iterator[tuple[int, Captures]]:
            if node.lazy:
                # Lazy: try stopping FIRST once count >= min_rep, then try repeating more!
                if count >= node.min_rep:
                    yield cur_p, cur_c
                if node.max_rep is None or count < node.max_rep:
                    for np, nc in eval_node(node.node, text, cur_p, cur_c, flags):
                        if np == cur_p and count >= node.min_rep:
                            continue  # Prevent zero-width infinite loop!
                        yield from _rep(count + 1, np, nc)
            else:
                # Greedy: try repeating MORE first, then backtrack to stopping at count >= min_rep!
                if node.max_rep is None or count < node.max_rep:
                    for np, nc in eval_node(node.node, text, cur_p, cur_c, flags):
                        if np == cur_p and count >= node.min_rep:
                            continue
                        yield from _rep(count + 1, np, nc)
                if count >= node.min_rep:
                    yield cur_p, cur_c

        yield from _rep(0, pos, caps)
        return
''',
    "recore/matcher.py": r'''from __future__ import annotations
from dataclasses import dataclass
import re as _stdre
from .engine import Captures, eval_node
from .parser import RegexError, parse_regex


@dataclass(frozen=True)
class Match:
    text: str
    start_pos: int
    end_pos: int
    captures: Captures
    named_groups: dict[str, int]

    def span(self, idx: int = 0) -> tuple[int, int]:
        if idx == 0:
            return (self.start_pos, self.end_pos)
        sp = self.captures[idx - 1]
        return sp if sp is not None else (-1, -1)

    def group(self, key: int | str = 0) -> str | None:
        if isinstance(key, str):
            if key not in self.named_groups:
                raise IndexError(f"Unknown group name: {key!r}")
            idx = self.named_groups[key]
        else:
            idx = key
        if idx == 0:
            return self.text[self.start_pos : self.end_pos]
        if idx < 1 or idx > len(self.captures):
            raise IndexError(f"No such group: {idx}")
        sp = self.captures[idx - 1]
        return self.text[sp[0] : sp[1]] if sp is not None else None

    def groups(self) -> tuple[str | None, ...]:
        return tuple(self.group(i + 1) for i in range(len(self.captures)))

    def groupdict(self) -> dict[str, str | None]:
        return {name: self.group(idx) for name, idx in self.named_groups.items()}


_REPL_TOKEN_RE = _stdre.compile(r"\\(?:(\d+)|g<([A-Za-z_]\w*|\d+)>|\\)")


def _expand_replacement(repl: str, m: Match) -> str:
    def _sub_tok(tok: _stdre.Match[str]) -> str:
        if tok.group(0) == "\\\\":
            return "\\"
        if tok.group(1) is not None:
            idx = int(tok.group(1))
            val = m.group(idx)
            if val is None:
                raise RegexError(f"Unmatched group \\{idx} in replacement")
            return val
        ref = tok.group(2)
        val = m.group(int(ref) if ref.isdigit() else ref)
        if val is None:
            raise RegexError(f"Unmatched group \\g<{ref}> in replacement")
        return val

    return _REPL_TOKEN_RE.sub(_sub_tok, repl)


class Pattern:
    def __init__(self, pattern: str, flags: int = 0) -> None:
        self.pattern = pattern
        self.flags = flags
        self.ast, self.num_groups, self.named_groups = parse_regex(pattern)

    def _empty_caps(self) -> Captures:
        return tuple(None for _ in range(self.num_groups))

    def match(self, text: str, pos: int = 0) -> Match | None:
        for ep, caps in eval_node(self.ast, text, pos, self._empty_caps(), self.flags):
            return Match(text, pos, ep, caps, self.named_groups)
        return None

    def search(self, text: str, pos: int = 0) -> Match | None:
        for i in range(pos, len(text) + 1):
            m = self.match(text, i)
            if m is not None:
                return m
        return None

    def finditer(self, text: str) -> list[Match]:
        out: list[Match] = []
        pos = 0
        n = len(text)
        while pos <= n:
            m = self.search(text, pos)
            if m is None:
                break
            out.append(m)
            pos = m.end_pos if m.end_pos > m.start_pos else m.end_pos + 1
        return out

    def findall(self, text: str) -> list[str | tuple[str, ...]]:
        res: list[str | tuple[str, ...]] = []
        for m in self.finditer(text):
            if self.num_groups == 0:
                res.append(m.group(0) or "")
            elif self.num_groups == 1:
                res.append(m.group(1) or "")
            else:
                res.append(tuple(g or "" for g in m.groups()))
        return res

    def split(self, text: str, maxsplit: int = 0) -> list[str]:
        parts: list[str] = []
        last = 0
        splits = 0
        for m in self.finditer(text):
            if maxsplit and splits >= maxsplit:
                break
            if m.start_pos == m.end_pos and m.start_pos == last:
                continue
            parts.append(text[last : m.start_pos])
            last = m.end_pos
            splits += 1
        parts.append(text[last:])
        return parts

    def sub(self, repl: str, text: str, count: int = 0) -> str:
        out: list[str] = []
        last = 0
        replaced = 0
        for m in self.finditer(text):
            if count and replaced >= count:
                break
            out.append(text[last : m.start_pos])
            out.append(_expand_replacement(repl, m))
            last = m.end_pos
            replaced += 1
        out.append(text[last:])
        return "".join(out)


def compile_regex(pattern: str, flags: int = 0) -> Pattern:
    return Pattern(pattern, flags)


def match(pattern: str, text: str, flags: int = 0) -> Match | None:
    return Pattern(pattern, flags).match(text)


def search(pattern: str, text: str, flags: int = 0) -> Match | None:
    return Pattern(pattern, flags).search(text)


def findall(pattern: str, text: str, flags: int = 0) -> list[str | tuple[str, ...]]:
    return Pattern(pattern, flags).findall(text)


def split(pattern: str, text: str, maxsplit: int = 0, flags: int = 0) -> list[str]:
    return Pattern(pattern, flags).split(text, maxsplit=maxsplit)


def sub(pattern: str, repl: str, text: str, count: int = 0, flags: int = 0) -> str:
    return Pattern(pattern, flags).sub(repl, text, count=count)
''',
    "tests/test_smoke.py": r'''from recore import search


def test_smoke_literal_and_star():
    m = search("ab+c", "xxabbbcyy")
    assert m is not None and m.group(0) == "abbbc"
''',
}

_HIDDEN_TESTS: dict[str, str] = {
    "tests/test_hidden.py": r'''import pytest
from recore import DOTALL, IGNORECASE, MULTILINE, RegexError, compile_regex, findall, match, search, split, sub


def test_greedy_vs_lazy_quantifiers_and_braces():
    assert search(r"<.*>", "<a><b>").group(0) == "<a><b>"
    assert search(r"<.*?>", "<a><b>").group(0) == "<a>"
    assert search(r"a{2,4}", "aaaaa").group(0) == "aaaa"
    assert search(r"a{2,4}?", "aaaaa").group(0) == "aa"
    assert findall(r"<.+?>", "<a><b><c>") == ["<a>", "<b>", "<c>"]


def test_captures_named_noncapturing_and_backrefs():
    m = match(r"(?:Mr|Ms)\. (?P<first>[A-Za-z]+) ([A-Za-z]+)", "Ms. Ada Lovelace")
    assert m is not None
    assert m.groups() == ("Ada", "Lovelace")
    assert m.groupdict() == {"first": "Ada"}
    # Backreference matching repeated words!
    m2 = search(r"\b(\w+)\s+\1\b", "hello world world ok")
    assert m2 is not None and m2.group(0) == "world world" and m2.group(1) == "world"
    assert search(r"\b(\w+)\s+\1\b", "hello world there") is None


def test_lookahead_positive_and_negative():
    assert findall(r"\w+(?==)", "a=1 b=2 c") == ["a", "b"]
    assert findall(r"\bfoo(?!bar)\b", "foo foobar foo") == ["foo", "foo"]
    assert match(r"(?!ab)[a-z]{2}", "ac") is not None
    assert match(r"(?!ab)[a-z]{2}", "ab") is None


def test_charclass_negation_ranges_and_flags():
    assert findall(r"[^0-9,]+", "12,abc,34,def") == ["abc", "def"]
    assert search(r"^line2$", "line1\nline2\nline3", flags=MULTILINE).group(0) == "line2"
    assert search(r"^line2$", "line1\nline2\nline3") is None
    assert search(r"a.b", "a\nb") is None
    assert search(r"a.b", "a\nb", flags=DOTALL).group(0) == "a\nb"
    assert match(r"[a-z]+", "HeLLo", flags=IGNORECASE).group(0) == "HeLLo"


def test_sub_backref_expansion_and_split():
    assert sub(r"(?P<k>\w+)=(\d+)", r"\2:\g<k>", "a=1 b=22") == "1:a 22:b"
    assert split(r"\s*,\s*", "a, b ,c", maxsplit=1) == ["a", "b ,c"]
    assert findall(r"(\w+)=(\d+)", "x=1 y=2") == [("x", "1"), ("y", "2")]
''',
}

REPO_REGEX_ENGINE = HardRepoBlueprint(
    repo_id="regex_engine",
    split="train",
    summary="From-scratch backtracking regex engine with lazy/greedy quantifiers, named & numbered capture groups, backreferences, lookaheads, flags, and sub expansion",
    files=_FILES,
    hidden_tests=_HIDDEN_TESTS,
    tasks=(
        HardTaskSpec(
            task_id="rx_01_lazy_quantifiers_and_braces",
            kind="feature_impl",
            category="quantifiers",
            title="Implement lazy quantifiers (*?, +?, ??, {m,n}?) and {m,n} brace quantifiers",
            description=(
                "Complete quantifier support across `recore/parser.py` and `recore/engine.py`:\n"
                "1. Parse `{m}`, `{m,}`, and `{m,n}` repeat quantifiers (validating non-negative integers and `max >= min`) "
                "plus optional trailing `?` marking `lazy=True`.\n"
                "2. In `eval_node` for `Repeat`, when `lazy=True`, yield stopping at `count >= min_rep` BEFORE trying "
                "additional repetitions (while avoiding zero-width infinite loops!)."
            ),
            mutations=(
                ("recore/parser.py", "            lazy = False\n            if self.peek() == \"?\":\n                self.pos += 1\n                lazy = True", "            lazy = False"),
                ("recore/engine.py", "            if node.lazy:\n                # Lazy: try stopping FIRST once count >= min_rep, then try repeating more!\n                if count >= node.min_rep:\n                    yield cur_p, cur_c\n                if node.max_rep is None or count < node.max_rep:\n                    for np, nc in eval_node(node.node, text, cur_p, cur_c, flags):\n                        if np == cur_p and count >= node.min_rep:\n                            continue  # Prevent zero-width infinite loop!\n                        yield from _rep(count + 1, np, nc)\n            else:", "            if False:\n                pass\n            else:"),
            ),
        ),
        HardTaskSpec(
            task_id="rx_02_backreferences_and_word_boundary",
            kind="feature_impl",
            category="backreferences",
            title="Implement numbered backreferences (\\1) and word boundary anchors (\\b / \\B)",
            description=(
                "Implement `Backref` (`\\1`..`\\9`) and word boundary anchors (`\\b`, `\\B`) across `recore/parser.py` and `recore/engine.py`:\n"
                "1. Parse `\\1`..`\\9` into `Backref(idx)` (raising `RegexError` if `idx > num_groups`) and `\\b`/`\\B` into `Anchor`.\n"
                "2. Evaluate `Backref` by matching the exact substring previously captured by group `idx` (respecting `IGNORECASE`; "
                "fails if group did not participate).\n"
                "3. Evaluate `\\b` true iff exactly one of `text[pos-1]` and `text[pos]` is a word char (`isalnum() or '_'`)."
            ),
            mutations=(
                ("recore/engine.py", "    if isinstance(node, Backref):\n        span = caps[node.group_idx - 1] if 1 <= node.group_idx <= len(caps) else None\n        if span is None:\n            return\n        captured = text[span[0] : span[1]]\n        end = pos + len(captured)\n        if end <= n:\n            seg = text[pos:end]\n            if (seg.lower() == captured.lower()) if (flags & IGNORECASE) else (seg == captured):\n                yield end, caps\n        return", "    if isinstance(node, Backref):\n        return"),
                ("recore/engine.py", "    if kind in (\"b\", \"B\"):\n        left_w = pos > 0 and _is_word(text[pos - 1])\n        right_w = pos < n and _is_word(text[pos])\n        is_bound = left_w != right_w\n        return is_bound if kind == \"b\" else (not is_bound)", "    if kind in (\"b\", \"B\"):\n        return True"),
            ),
        ),
        HardTaskSpec(
            task_id="rx_03_lookahead_positive_and_negative",
            kind="feature_impl",
            category="lookahead",
            title="Implement zero-width positive (?=...) and negative (?!...) lookahead assertions",
            description=(
                "Implement `(?=...)` and `(?!...)` across `recore/parser.py` and `recore/engine.py`:\n"
                "1. Parse `(?=...)` into `Lookahead(inner, positive=True)` and `(?!...)` into `Lookahead(inner, positive=False)`.\n"
                "2. Evaluate without consuming characters (`pos` unchanged): positive succeeds iff `inner` matches at `pos` "
                "(propagating captures from `inner`); negative succeeds iff `inner` has NO match at `pos`."
            ),
            mutations=(
                ("recore/parser.py", "        if self.pat.startswith(\"?=\", self.pos):\n            self.pos += 2\n            inner = self.parse_alt()\n            self._expect_rparen(start)\n            return Lookahead(inner, positive=True)\n        if self.pat.startswith(\"?!\", self.pos):\n            self.pos += 2\n            inner = self.parse_alt()\n            self._expect_rparen(start)\n            return Lookahead(inner, positive=False)", "        if False:\n            pass"),
                ("recore/engine.py", "    if isinstance(node, Lookahead):\n        matched_any = False\n        for _ep, _caps in eval_node(node.node, text, pos, caps, flags):\n            matched_any = True\n            if node.positive:\n                yield pos, _caps\n            break\n        if (not node.positive) and (not matched_any):\n            yield pos, caps\n        return", "    if isinstance(node, Lookahead):\n        return"),
            ),
        ),
        HardTaskSpec(
            task_id="rx_04_named_and_noncapturing_groups",
            kind="compound_bug",
            category="groups",
            title="Non-capturing groups (?:...) consume group indices and (?P<name>...) fails groupdict lookup",
            description=(
                "Group numbering across `recore/parser.py` and `recore/matcher.py` is broken:\n"
                "1. `(?:Mr|Ms)` increments `num_groups` and populates `m.groups()`, shifting all subsequent group numbers.\n"
                "2. Named groups `(?P<first>...)` fail to populate `Match.groupdict()`.\n\n"
                "Fix group parsing and `Match` capture indexing."
            ),
            mutations=(
                ("recore/parser.py", "        if self.pat.startswith(\"?:\", self.pos):\n            self.pos += 2\n            inner = self.parse_alt()\n            self._expect_rparen(start)\n            return Group(inner, group_idx=None)", "        if self.pat.startswith(\"?:\", self.pos):\n            self.pos += 2\n            self.num_groups += 1\n            inner = self.parse_alt()\n            self._expect_rparen(start)\n            return Group(inner, group_idx=self.num_groups)"),
                ("recore/matcher.py", "    def groupdict(self) -> dict[str, str | None]:\n        return {name: self.group(idx) for name, idx in self.named_groups.items()}", "    def groupdict(self) -> dict[str, str | None]:\n        return {}"),
            ),
        ),
        HardTaskSpec(
            task_id="rx_05_flags_multiline_dotall_ignorecase",
            kind="compound_bug",
            category="flags",
            title="MULTILINE anchors (^/$), DOTALL (.), and IGNORECASE character ranges ignore flags",
            description=(
                "Regex flags are ignored in three places across `recore/engine.py` and `recore/charclass.py`:\n"
                "1. `^` and `$` ignore `MULTILINE` (failing to match after/before `\\n`).\n"
                "2. `.` ignores `DOTALL` (never matching `\\n`).\n"
                "3. Character ranges `[a-z]` ignore `IGNORECASE`.\n\n"
                "Fix flag handling across `engine.py` and `charclass.py`."
            ),
            mutations=(
                ("recore/engine.py", "        return bool(flags & MULTILINE) and text[pos - 1] == \"\\n\"", "        return False"),
                ("recore/engine.py", "        if pos < n and (bool(flags & DOTALL) or text[pos] != \"\\n\"):", "        if pos < n and text[pos] != \"\\n\":"),
                ("recore/charclass.py", "                if ignore:\n                    if lo.lower() <= c_cmp <= hi.lower():\n                        hit = True\n                        break", "                if False:\n                    pass"),
            ),
        ),
        HardTaskSpec(
            task_id="rx_06_sub_backref_and_named_expansion",
            kind="feature_impl",
            category="replace_split",
            title="Implement sub() replacement expansion for \\1 and \\g<name> plus maxsplit in split()",
            description=(
                "Complete `sub` and `split` in `recore/matcher.py`:\n"
                "1. In `_expand_replacement(repl, m)`, expand numbered backreferences (`\\1`, `\\2`), named/numbered "
                "`\\g<name>` / `\\g<1>`, and escaped `\\\\`.\n"
                "2. In `Pattern.split(text, maxsplit=0)`, respect `maxsplit` (stop splitting after `maxsplit` splits "
                "and append remaining text intact)."
            ),
            mutations=(
                ("recore/matcher.py", "            out.append(_expand_replacement(repl, m))", "            out.append(repl)"),
                ("recore/matcher.py", "            if maxsplit and splits >= maxsplit:\n                break", "            pass"),
            ),
        ),
        HardTaskSpec(
            task_id="rx_07_charclass_negation_and_ranges",
            kind="compound_bug",
            category="charclass",
            title="Negated character classes [^...] fail to invert match and ranges exclude endpoint",
            description=(
                "Character class matching in `recore/charclass.py` has two bugs:\n"
                "1. `CharClass.matches` returns `hit` without inverting when `self.negated` is True.\n"
                "2. Character range `lo <= ch <= hi` excludes `hi` (`< hi`).\n\n"
                "Fix `CharClass.matches` in `recore/charclass.py`."
            ),
            mutations=(
                ("recore/charclass.py", "                    if lo <= ch <= hi:", "                    if lo <= ch < hi:"),
                ("recore/charclass.py", "        return (not hit) if self.negated else hit", "        return hit"),
            ),
        ),
        HardTaskSpec(
            task_id="rx_08_findall_tuple_capture_rules",
            kind="compound_bug",
            category="matcher_api",
            title="findall ignores capture groups instead of returning group string or tuple of groups",
            description=(
                "Per Python `re.findall` conventions, `Pattern.findall` should return:\n"
                "- Full matched strings when `num_groups == 0`;\n"
                "- Group 1 strings when `num_groups == 1`;\n"
                "- Tuples of all capture groups when `num_groups >= 2`.\n"
                "Currently it always returns the full match `m.group(0)` and `finditer` loops infinitely on zero-width matches.\n\n"
                "Fix `findall` and `finditer` in `recore/matcher.py`."
            ),
            mutations=(
                ("recore/matcher.py", "            if self.num_groups == 0:\n                res.append(m.group(0) or \"\")\n            elif self.num_groups == 1:\n                res.append(m.group(1) or \"\")\n            else:\n                res.append(tuple(g or \"\" for g in m.groups()))", "            res.append(m.group(0) or \"\")"),
            ),
        ),
        HardTaskSpec(
            task_id="rx_09_brace_quantifier_parsing",
            kind="compound_bug",
            category="parser",
            title="Brace quantifiers {m,n} ignore upper bound and {m} matches unlimited repetitions",
            description=(
                "In `recore/parser.py`, `_parse_brace_quant` drops the upper bound `mx` (returning `None`) and fails "
                "when `inner` is `{m,n}`.\n\n"
                "Fix `_parse_brace_quant` in `recore/parser.py`."
            ),
            mutations=(
                ("recore/parser.py", "            elif b.isdigit():\n                mx = int(b)\n                if mx < mn:\n                    raise RegexError(f\"Quantifier max < min: {{{inner}}}\")\n            else:\n                raise RegexError(f\"Invalid quantifier {{{inner}}}\")\n            return mn, mx", "            else:\n                mx = None\n            return mn, mx"),
                ("recore/parser.py", "        v = int(inner)\n        return v, v", "        v = int(inner)\n        return v, None"),
            ),
        ),
        HardTaskSpec(
            task_id="rx_10_backtracking_group_capture_reset",
            kind="compound_bug",
            category="engine",
            title="Group capture recording drops inner captures and alternation stops at first non-matching branch",
            description=(
                "In `recore/engine.py`, `eval_node`:\n"
                "1. For `Group`, records `(0, ep)` instead of `(pos, ep)`.\n"
                "2. For `Alt`, yields only from `node.branches[0]` instead of backtracking across all branches.\n\n"
                "Fix `Group` and `Alt` evaluation in `recore/engine.py`."
            ),
            mutations=(
                ("recore/engine.py", "                lst[node.group_idx - 1] = (pos, ep)", "                lst[node.group_idx - 1] = (0, ep)"),
                ("recore/engine.py", "    if isinstance(node, Alt):\n        for br in node.branches:\n            yield from eval_node(br, text, pos, caps, flags)\n        return", "    if isinstance(node, Alt):\n        yield from eval_node(node.branches[0], text, pos, caps, flags)\n        return"),
            ),
        ),
        HardTaskSpec(
            task_id="rx_11_multiline_dollar_anchor",
            kind="compound_bug",
            category="anchors",
            title="$ anchor ignores MULTILINE newlines and \\b treats word boundary opposite",
            description=(
                "In `recore/engine.py`, `_check_anchor`:\n"
                "1. `$` never matches before `\\n` under `MULTILINE`.\n"
                "2. `\\b` and `\\B` checks are inverted.\n\n"
                "Fix `_check_anchor` in `recore/engine.py`."
            ),
            mutations=(
                ("recore/engine.py", "        return bool(flags & MULTILINE) and text[pos] == \"\\n\"", "        return False"),
                ("recore/engine.py", "        return is_bound if kind == \"b\" else (not is_bound)", "        return (not is_bound) if kind == \"b\" else is_bound"),
            ),
        ),
        HardTaskSpec(
            task_id="rx_12_charclass_parser_negation_and_hyphen",
            kind="compound_bug",
            category="parser",
            title="Character class parser ignores leading ^ negation and fails to parse ranges like a-z",
            description=(
                "In `recore/parser.py`, `_parse_charclass` ignores the leading `^` negation flag and treats `-` literally "
                "instead of creating a `('range', (lo, hi))` entry.\n\n"
                "Fix `_parse_charclass` in `recore/parser.py`."
            ),
            mutations=(
                ("recore/parser.py", "        if self.peek() == \"^\":\n            negated = True\n            self.pos += 1", "        pass"),
                ("recore/parser.py", "            if kind == \"lit\" and self.pos + 1 < self.n and self.pat[self.pos] == \"-\" and self.pat[self.pos + 1] != \"]\":", "            if False:"),
            ),
        ),
        HardTaskSpec(
            task_id="rx_13_shorthand_classes_and_negated",
            kind="compound_bug",
            category="charclass",
            title="Shorthand escapes \\w and \\s fail on underscores/whitespace and \\D/\\W/\\S aren't negated",
            description=(
                "In `recore/charclass.py`, `_is_word` excludes `_` and `match_shorthand` does not invert `D`/`W`/`S`.\n\n"
                "Fix `_is_word` and `match_shorthand` in `recore/charclass.py`."
            ),
            mutations=(
                ("recore/charclass.py", "def _is_word(ch: str) -> bool:\n    return ch.isalnum() or ch == \"_\"", "def _is_word(ch: str) -> bool:\n    return ch.isalpha()"),
                ("recore/charclass.py", "    if code == \"s\":\n        return ch.isspace()", "    if code == \"s\":\n        return ch == \"\\t\""),
            ),
        ),
        HardTaskSpec(
            task_id="rx_14_named_group_parser",
            kind="feature_impl",
            category="parser",
            title="Implement (?P<name>...) named capturing groups in parser and Match.group(name)",
            description=(
                "Implement named capture groups `(?P<name>...)` across `recore/parser.py` and `recore/matcher.py`:\n"
                "1. Parse `(?P<name>...)`, validate `name.isidentifier()` and reject duplicate group names with `RegexError`, "
                "assign the next group index, and record `named_groups[name] = gidx`.\n"
                "2. Support `Match.group('name')` and `Match.groupdict()`."
            ),
            mutations=(
                ("recore/parser.py", "        if self.pat.startswith(\"?P<\", self.pos):\n            self.pos += 3\n            gt = self.pat.find(\">\", self.pos)\n            if gt < 0:\n                raise RegexError(f\"Unterminated group name at {start}\")\n            name = self.pat[self.pos : gt]\n            if not name or not name.isidentifier():\n                raise RegexError(f\"Invalid group name: {name!r}\")\n            self.pos = gt + 1", "        if False:\n            pass"),
            ),
        ),
        HardTaskSpec(
            task_id="rx_15_negative_lookahead_inversion",
            kind="compound_bug",
            category="lookahead",
            title="Negative lookahead (?!...) behaves like positive lookahead and positive consumes input",
            description=(
                "In `recore/engine.py`, `Lookahead`:\n"
                "1. Yields `_ep` (advancing the cursor!) instead of `pos` (zero-width) on positive lookahead.\n"
                "2. Inverts the negative lookahead check.\n\n"
                "Fix `Lookahead` handling in `recore/engine.py`."
            ),
            mutations=(
                ("recore/engine.py", "            if node.positive:\n                yield pos, _caps\n            break\n        if (not node.positive) and (not matched_any):\n            yield pos, caps", "            if node.positive:\n                yield _ep, _caps\n            break\n        if (not node.positive) and matched_any:\n            yield pos, caps"),
            ),
        ),
        HardTaskSpec(
            task_id="rx_16_backref_escape_parser",
            kind="compound_bug",
            category="parser",
            title="Escape parser treats \\1 as literal '1' instead of Backref and skips \\b anchor",
            description=(
                "In `recore/parser.py`, `_parse_escape` falls through to `Literal(ch)` for digits `1-9` and `b`/`B`.\n\n"
                "Fix `_parse_escape` in `recore/parser.py`."
            ),
            mutations=(
                ("recore/parser.py", "        if ch in \"bB\":\n            return Anchor(ch)\n        if ch.isdigit() and ch != \"0\":\n            idx = int(ch)\n            if idx > self.num_groups:\n                raise RegexError(f\"Invalid backreference \\\\{idx}\")\n            return Backref(idx)", "        pass"),
            ),
        ),
        HardTaskSpec(
            task_id="rx_17_finditer_zero_width_and_sub_tail",
            kind="compound_bug",
            category="matcher_api",
            title="sub() drops trailing unmatched suffix and finditer skips adjacent matches",
            description=(
                "In `recore/matcher.py`:\n"
                "1. `Pattern.sub` omits `text[last:]` after the final replacement, truncating strings.\n"
                "2. `Pattern.finditer` always increments `pos` by `end_pos + 1`, skipping immediately adjacent matches "
                "such as `<a><b><c>`.\n\n"
                "Fix `finditer` and `sub` in `recore/matcher.py`."
            ),
            mutations=(
                ("recore/matcher.py", "            pos = m.end_pos if m.end_pos > m.start_pos else m.end_pos + 1", "            pos = m.end_pos + 1"),
                ("recore/matcher.py", "        out.append(text[last:])\n        return \"\".join(out)", "        return \"\".join(out)"),
            ),
        ),
        HardTaskSpec(
            task_id="rx_18_repeat_min_rep_and_greedy_order",
            kind="compound_bug",
            category="engine",
            title="Greedy repetition stops at minimum count instead of longest match and drops min_rep bound",
            description=(
                "In `recore/engine.py`, greedy `Repeat` yields `cur_p` before recursing (behaving lazily!) and ignores `min_rep`.\n\n"
                "Fix greedy vs lazy ordering in `eval_node` for `Repeat`."
            ),
            mutations=(
                ("recore/engine.py", "            else:\n                # Greedy: try repeating MORE first, then backtrack to stopping at count >= min_rep!\n                if node.max_rep is None or count < node.max_rep:\n                    for np, nc in eval_node(node.node, text, cur_p, cur_c, flags):\n                        if np == cur_p and count >= node.min_rep:\n                            continue\n                        yield from _rep(count + 1, np, nc)\n                if count >= node.min_rep:\n                    yield cur_p, cur_c", "            else:\n                if count >= node.min_rep:\n                    yield cur_p, cur_c\n                if node.max_rep is None or count < node.max_rep:\n                    for np, nc in eval_node(node.node, text, cur_p, cur_c, flags):\n                        if np == cur_p:\n                            continue\n                        yield from _rep(count + 1, np, nc)"),
            ),
        ),
    ),
)
