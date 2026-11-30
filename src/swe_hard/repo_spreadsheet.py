"""Train Hard SWE Repo 9: `spreadsheet` — Multi-Sheet Spreadsheet Engine (Formulas, DAG Recalc, Cycle/Errors, Ref Shifting).

7 interconnected source files (~640 LOC) + passing `tests/test_smoke.py` + 18 hard multi-file tasks.
"""

from __future__ import annotations

from swe_hard.schema import HardRepoBlueprint, HardTaskSpec

_FILES: dict[str, str] = {
    "sheetcalc/__init__.py": (
        "from .errors import SheetError, ERR_DIV0, ERR_REF, ERR_NAME, ERR_VALUE, ERR_CYCLE, ERR_NA\n"
        "from .coords import CellRef, RangeRef, col_to_index, index_to_col, parse_cell_ref, shift_formula\n"
        "from .parser import parse_formula\n"
        "from .functions import BUILTIN_FUNCS\n"
        "from .workbook import Workbook\n\n"
        "__all__ = [\n"
        "    'SheetError', 'ERR_DIV0', 'ERR_REF', 'ERR_NAME', 'ERR_VALUE', 'ERR_CYCLE', 'ERR_NA',\n"
        "    'CellRef', 'RangeRef', 'col_to_index', 'index_to_col', 'parse_cell_ref', 'shift_formula',\n"
        "    'parse_formula', 'BUILTIN_FUNCS', 'Workbook',\n"
        "]\n"
    ),
    "sheetcalc/errors.py": r'''from __future__ import annotations
from dataclasses import dataclass


@dataclass(frozen=True)
class SheetError:
    code: str

    def __str__(self) -> str:
        return self.code


ERR_DIV0 = SheetError("#DIV/0!")
ERR_REF = SheetError("#REF!")
ERR_NAME = SheetError("#NAME?")
ERR_VALUE = SheetError("#VALUE!")
ERR_CYCLE = SheetError("#CYCLE!")
ERR_NA = SheetError("#N/A")
''',
    "sheetcalc/coords.py": r'''from __future__ import annotations
from dataclasses import dataclass
import re

_CELL_RE = re.compile(r"^(?:([A-Za-z_]\w*)!)?(\$?)([A-Za-z]+)(\$?)(\d+)$")
_TOKEN_REF_RE = re.compile(r"(?:([A-Za-z_]\w*)!)?(\$?)([A-Za-z]+)(\$?)(\d+)(?![A-Za-z0-9_(])")


def col_to_index(col: str) -> int:
    """Convert A->1, B->2, ..., Z->26, AA->27."""
    val = 0
    for ch in col.upper():
        if not ("A" <= ch <= "Z"):
            raise ValueError(f"Invalid column label: {col!r}")
        val = val * 26 + (ord(ch) - ord("A") + 1)
    return val


def index_to_col(idx: int) -> str:
    """Convert 1->A, 26->Z, 27->AA."""
    if idx <= 0:
        raise ValueError(f"Column index must be positive: {idx}")
    chars: list[str] = []
    n = idx
    while n > 0:
        n, rem = divmod(n - 1, 26)
        chars.append(chr(ord("A") + rem))
    return "".join(reversed(chars))


@dataclass(frozen=True)
class CellRef:
    col: int  # 1-based
    row: int  # 1-based
    sheet: str | None = None
    abs_col: bool = False
    abs_row: bool = False

    def a1(self) -> str:
        c = f"{'$' if self.abs_col else ''}{index_to_col(self.col)}"
        r = f"{'$' if self.abs_row else ''}{self.row}"
        return f"{self.sheet}!{c}{r}" if self.sheet else f"{c}{r}"

    def key(self, default_sheet: str) -> tuple[str, int, int]:
        return (self.sheet or default_sheet, self.row, self.col)


@dataclass(frozen=True)
class RangeRef:
    start: CellRef
    end: CellRef

    def expand(self, default_sheet: str) -> list[tuple[str, int, int]]:
        sh = self.start.sheet or self.end.sheet or default_sheet
        r1, r2 = min(self.start.row, self.end.row), max(self.start.row, self.end.row)
        c1, c2 = min(self.start.col, self.end.col), max(self.start.col, self.end.col)
        out: list[tuple[str, int, int]] = []
        for r in range(r1, r2 + 1):
            for c in range(c1, c2 + 1):
                out.append((sh, r, c))
        return out


def parse_cell_ref(text: str) -> CellRef:
    m = _CELL_RE.match(text.strip())
    if not m:
        raise ValueError(f"Invalid cell reference: {text!r}")
    sheet, abs_c, col_s, abs_r, row_s = m.groups()
    row = int(row_s)
    if row <= 0:
        raise ValueError(f"Invalid row number in {text!r}")
    return CellRef(
        col=col_to_index(col_s),
        row=row,
        sheet=sheet,
        abs_col=bool(abs_c),
        abs_row=bool(abs_r),
    )


def shift_formula(formula: str, *, drow: int = 0, dcol: int = 0) -> str:
    """Shift relative cell references in `formula` by `(drow, dcol)`, preserving `$` absolute anchors.

    If shifting pushes a reference to row <= 0 or col <= 0, replace that reference with `#REF!`.
    """
    if not formula.startswith("="):
        return formula

    def _repl(m: re.Match[str]) -> str:
        sheet, abs_c, col_s, abs_r, row_s = m.groups()
        c = col_to_index(col_s)
        r = int(row_s)
        new_c = c if abs_c else c + dcol
        new_r = r if abs_r else r + drow
        if new_c <= 0 or new_r <= 0:
            return "#REF!"
        prefix = f"{sheet}!" if sheet else ""
        return f"{prefix}{abs_c}{index_to_col(new_c)}{abs_r}{new_r}"

    # Avoid replacing inside double-quoted string literals
    out: list[str] = []
    i = 0
    n = len(formula)
    while i < n:
        if formula[i] == '"':
            j = i + 1
            while j < n and formula[j] != '"':
                j += 1
            out.append(formula[i : j + 1])
            i = j + 1
        else:
            j = formula.find('"', i)
            seg = formula[i:] if j < 0 else formula[i:j]
            out.append(_TOKEN_REF_RE.sub(_repl, seg))
            i = n if j < 0 else j
    return "".join(out)
''',
    "sheetcalc/parser.py": r'''from __future__ import annotations
from dataclasses import dataclass
from typing import Any
from .coords import CellRef, RangeRef, parse_cell_ref
from .errors import ERR_REF


class FNode:
    pass


@dataclass(frozen=True)
class FLit(FNode):
    value: Any


@dataclass(frozen=True)
class FCell(FNode):
    ref: CellRef


@dataclass(frozen=True)
class FRange(FNode):
    ref: RangeRef


@dataclass(frozen=True)
class FUnary(FNode):
    op: str
    expr: FNode


@dataclass(frozen=True)
class FBin(FNode):
    op: str
    left: FNode
    right: FNode


@dataclass(frozen=True)
class FCall(FNode):
    name: str
    args: tuple[FNode, ...]


def _tokenize(src: str) -> list[tuple[str, str]]:
    toks: list[tuple[str, str]] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        if ch.isspace():
            i += 1
            continue
        if src.startswith("#REF!", i):
            toks.append(("ERR", "#REF!"))
            i += 5
            continue
        if i + 2 <= n and src[i : i + 2] in ("<=", ">=", "<>"):
            toks.append(("OP", src[i : i + 2]))
            i += 2
            continue
        if ch in "+-*/^=<>&(),:":
            toks.append((ch if ch in "(),:" else "OP", ch))
            i += 1
            continue
        if ch == '"':
            i += 1
            buf = []
            while i < n and src[i] != '"':
                buf.append(src[i])
                i += 1
            if i >= n:
                raise ValueError("Unterminated string literal")
            i += 1
            toks.append(("STR", "".join(buf)))
            continue
        if ch.isdigit() or (ch == "." and i + 1 < n and src[i + 1].isdigit()):
            s = i
            while i < n and (src[i].isdigit() or src[i] == "."):
                i += 1
            toks.append(("NUM", src[s:i]))
            continue
        if ch.isalpha() or ch in "$_":
            s = i
            while i < n and (src[i].isalnum() or src[i] in "$_!"):
                i += 1
            toks.append(("IDENT", src[s:i]))
            continue
        raise ValueError(f"Unexpected char in formula: {ch!r}")
    toks.append(("EOF", ""))
    return toks


class _FParser:
    def __init__(self, toks: list[tuple[str, str]]) -> None:
        self.toks = toks
        self.pos = 0

    def peek(self, off: int = 0) -> tuple[str, str]:
        return self.toks[min(self.pos + off, len(self.toks) - 1)]

    def parse(self) -> FNode:
        node = self.parse_cmp()
        if self.peek()[0] != "EOF":
            raise ValueError(f"Unexpected token {self.peek()}")
        return node

    def parse_cmp(self) -> FNode:
        left = self.parse_concat()
        while self.peek()[0] == "OP" and self.peek()[1] in ("=", "<>", "<", "<=", ">", ">="):
            op = self.toks[self.pos][1]
            self.pos += 1
            left = FBin(op, left, self.parse_concat())
        return left

    def parse_concat(self) -> FNode:
        left = self.parse_add()
        while self.peek()[0] == "OP" and self.peek()[1] == "&":
            self.pos += 1
            left = FBin("&", left, self.parse_add())
        return left

    def parse_add(self) -> FNode:
        left = self.parse_mul()
        while self.peek()[0] == "OP" and self.peek()[1] in ("+", "-"):
            op = self.toks[self.pos][1]
            self.pos += 1
            left = FBin(op, left, self.parse_mul())
        return left

    def parse_mul(self) -> FNode:
        left = self.parse_pow()
        while self.peek()[0] == "OP" and self.peek()[1] in ("*", "/"):
            op = self.toks[self.pos][1]
            self.pos += 1
            left = FBin(op, left, self.parse_pow())
        return left

    def parse_pow(self) -> FNode:
        base = self.parse_unary()
        if self.peek()[0] == "OP" and self.peek()[1] == "^":
            self.pos += 1
            return FBin("^", base, self.parse_pow())
        return base

    def parse_unary(self) -> FNode:
        if self.peek()[0] == "OP" and self.peek()[1] in ("+", "-"):
            op = self.toks[self.pos][1]
            self.pos += 1
            return FUnary(op, self.parse_unary())
        return self.parse_primary()

    def parse_primary(self) -> FNode:
        kind, val = self.peek()
        if kind == "ERR":
            self.pos += 1
            return FLit(ERR_REF)
        if kind == "NUM":
            self.pos += 1
            return FLit(float(val) if "." in val else int(val))
        if kind == "STR":
            self.pos += 1
            return FLit(val)
        if kind == "(":
            self.pos += 1
            inner = self.parse_cmp()
            if self.peek()[0] != ")":
                raise ValueError("Missing closing ')'")
            self.pos += 1
            return inner
        if kind == "IDENT":
            self.pos += 1
            up = val.upper()
            if up == "TRUE":
                return FLit(True)
            if up == "FALSE":
                return FLit(False)
            if self.peek()[0] == "(":
                self.pos += 1
                args: list[FNode] = []
                if self.peek()[0] != ")":
                    while True:
                        args.append(self.parse_cmp())
                        if self.peek()[0] == ",":
                            self.pos += 1
                        else:
                            break
                if self.peek()[0] != ")":
                    raise ValueError(f"Unclosed call to {val}")
                self.pos += 1
                return FCall(up, tuple(args))
            ref1 = parse_cell_ref(val)
            if self.peek()[0] == ":":
                self.pos += 1
                _, val2 = self.peek()
                self.pos += 1
                ref2 = parse_cell_ref(val2)
                return FRange(RangeRef(ref1, ref2))
            return FCell(ref1)
        raise ValueError(f"Unexpected token {kind}({val!r})")


def parse_formula(formula: str) -> FNode:
    s = formula.strip()
    if s.startswith("="):
        s = s[1:]
    return _FParser(_tokenize(s)).parse()
''',
    "sheetcalc/functions.py": r'''from __future__ import annotations
from typing import Any
from .errors import ERR_DIV0, ERR_NA, ERR_VALUE, SheetError


def _flatten(args: list[Any]) -> list[Any]:
    out: list[Any] = []
    for a in args:
        if isinstance(a, list):
            for x in a:
                if isinstance(x, list):
                    out.extend(x)
                else:
                    out.append(x)
        else:
            out.append(a)
    return out


def _first_err(vals: list[Any]) -> SheetError | None:
    for v in vals:
        if isinstance(v, SheetError):
            return v
    return None


def _fn_sum(args: list[Any]) -> Any:
    flat = _flatten(args)
    err = _first_err(flat)
    if err is not None:
        return err
    nums = [v for v in flat if isinstance(v, (int, float)) and not isinstance(v, bool)]
    return sum(nums)


def _fn_average(args: list[Any]) -> Any:
    flat = _flatten(args)
    err = _first_err(flat)
    if err is not None:
        return err
    nums = [v for v in flat if isinstance(v, (int, float)) and not isinstance(v, bool)]
    if not nums:
        return ERR_DIV0
    return sum(nums) / len(nums)


def _fn_count(args: list[Any]) -> Any:
    flat = _flatten(args)
    return sum(1 for v in flat if isinstance(v, (int, float)) and not isinstance(v, bool))


def _fn_min(args: list[Any]) -> Any:
    flat = _flatten(args)
    err = _first_err(flat)
    if err is not None:
        return err
    nums = [v for v in flat if isinstance(v, (int, float)) and not isinstance(v, bool)]
    return min(nums) if nums else 0


def _fn_max(args: list[Any]) -> Any:
    flat = _flatten(args)
    err = _first_err(flat)
    if err is not None:
        return err
    nums = [v for v in flat if isinstance(v, (int, float)) and not isinstance(v, bool)]
    return max(nums) if nums else 0


def _match_criteria(val: Any, criteria: Any) -> bool:
    if isinstance(criteria, str):
        for op in (">=", "<=", "<>", ">", "<", "="):
            if criteria.startswith(op):
                rhs_s = criteria[len(op) :].strip()
                try:
                    rhs: Any = float(rhs_s)
                except ValueError:
                    rhs = rhs_s
                if val is None or isinstance(val, SheetError):
                    return False
                if op == "=":
                    return val == rhs
                if op == "<>":
                    return val != rhs
                if not isinstance(val, (int, float)) or not isinstance(rhs, (int, float)):
                    return False
                if op == ">":
                    return val > rhs
                if op == ">=":
                    return val >= rhs
                if op == "<":
                    return val < rhs
                if op == "<=":
                    return val <= rhs
    return val == criteria


def _fn_sumif(args: list[Any]) -> Any:
    if len(args) not in (2, 3):
        return ERR_VALUE
    crit_range = _flatten([args[0]])
    criteria = args[1]
    sum_range = _flatten([args[2]]) if len(args) == 3 else crit_range
    if len(crit_range) != len(sum_range):
        return ERR_VALUE
    total = 0.0
    for cv, sv in zip(crit_range, sum_range):
        if _match_criteria(cv, criteria):
            if isinstance(sv, SheetError):
                return sv
            if isinstance(sv, (int, float)) and not isinstance(sv, bool):
                total += sv
    return int(total) if total == int(total) else total


def _fn_vlookup(args: list[Any]) -> Any:
    """VLOOKUP(lookup_val, table_2d, col_index_1based[, exact_match_false=False])."""
    if len(args) not in (3, 4):
        return ERR_VALUE
    key, table, col_idx = args[0], args[1], args[2]
    approx = bool(args[3]) if len(args) == 4 else True
    if isinstance(key, SheetError):
        return key
    if not isinstance(table, list) or not table or not isinstance(table[0], list):
        return ERR_VALUE
    if not isinstance(col_idx, (int, float)) or int(col_idx) < 1 or int(col_idx) > len(table[0]):
        return ERR_VALUE
    ci = int(col_idx) - 1
    if not approx:
        for row in table:
            if row[0] == key:
                return row[ci]
        return ERR_NA
    # Approximate match: largest key <= lookup_val in sorted first column
    best = None
    for row in table:
        if row[0] is not None and not isinstance(row[0], SheetError) and row[0] <= key:
            best = row[ci]
    return best if best is not None else ERR_NA


BUILTIN_FUNCS = {
    "SUM": _fn_sum,
    "AVERAGE": _fn_average,
    "COUNT": _fn_count,
    "MIN": _fn_min,
    "MAX": _fn_max,
    "SUMIF": _fn_sumif,
    "VLOOKUP": _fn_vlookup,
}
''',
    "sheetcalc/workbook.py": r'''from __future__ import annotations
from typing import Any
from .coords import CellRef, parse_cell_ref, shift_formula
from .errors import ERR_CYCLE, ERR_DIV0, ERR_NAME, ERR_VALUE, SheetError
from .functions import BUILTIN_FUNCS
from .parser import FBin, FCall, FCell, FLit, FNode, FRange, FUnary, parse_formula

CellKey = tuple[str, int, int]  # (sheet, row, col)


class Workbook:
    """Multi-sheet spreadsheet engine with dependency tracking, cycle detection, error propagation, and copy-shift."""

    def __init__(self, default_sheet: str = "Sheet1") -> None:
        self.default_sheet = default_sheet
        self._raw: dict[CellKey, Any] = {}
        self._ast: dict[CellKey, FNode] = {}
        self._deps: dict[CellKey, set[CellKey]] = {}
        self._rev_deps: dict[CellKey, set[CellKey]] = {}
        self._cache: dict[CellKey, Any] = {}
        self.recalc_count: int = 0

    def _to_key(self, addr: str, sheet: str | None = None) -> CellKey:
        ref = parse_cell_ref(addr)
        return ref.key(sheet or self.default_sheet)

    def _extract_deps(self, node: FNode, cur_sheet: str) -> set[CellKey]:
        out: set[CellKey] = set()
        if isinstance(node, FCell):
            out.add(node.ref.key(cur_sheet))
        elif isinstance(node, FRange):
            out.update(node.ref.expand(cur_sheet))
        elif isinstance(node, FUnary):
            out.update(self._extract_deps(node.expr, cur_sheet))
        elif isinstance(node, FBin):
            out.update(self._extract_deps(node.left, cur_sheet))
            out.update(self._extract_deps(node.right, cur_sheet))
        elif isinstance(node, FCall):
            for a in node.args:
                out.update(self._extract_deps(a, cur_sheet))
        return out

    def _invalidate_transitive(self, start: CellKey) -> None:
        queue = [start]
        seen: set[CellKey] = set()
        while queue:
            k = queue.pop(0)
            if k in seen:
                continue
            seen.add(k)
            self._cache.pop(k, None)
            for dep in self._rev_deps.get(k, ()):
                if dep not in seen:
                    queue.append(dep)

    def set_cell(self, addr: str, value: Any, *, sheet: str | None = None) -> None:
        key = self._to_key(addr, sheet)
        # Clear old dependency edges
        for old_d in self._deps.pop(key, ()):
            self._rev_deps.get(old_d, set()).discard(key)
        self._ast.pop(key, None)

        self._raw[key] = value
        if isinstance(value, str) and value.startswith("="):
            node = parse_formula(value)
            self._ast[key] = node
            deps = self._extract_deps(node, key[0])
            self._deps[key] = deps
            for d in deps:
                self._rev_deps.setdefault(d, set()).add(key)

        self._invalidate_transitive(key)

    def copy_cell(self, src_addr: str, dst_addr: str, *, sheet: str | None = None) -> None:
        """Copy cell value/formula from `src_addr` to `dst_addr`, shifting relative refs by delta."""
        sh = sheet or self.default_sheet
        sref = parse_cell_ref(src_addr)
        dref = parse_cell_ref(dst_addr)
        raw = self._raw.get(sref.key(sh))
        if isinstance(raw, str) and raw.startswith("="):
            shifted = shift_formula(raw, drow=dref.row - sref.row, dcol=dref.col - sref.col)
            self.set_cell(dst_addr, shifted, sheet=dref.sheet or sh)
        else:
            self.set_cell(dst_addr, raw, sheet=dref.sheet or sh)

    def get_value(self, addr: str, *, sheet: str | None = None) -> Any:
        key = self._to_key(addr, sheet)
        return self._eval_key(key, visiting=set())

    def _eval_key(self, key: CellKey, visiting: set[CellKey]) -> Any:
        if key in visiting:
            return ERR_CYCLE
        if key in self._cache:
            return self._cache[key]
        raw = self._raw.get(key)
        if key not in self._ast:
            self._cache[key] = raw
            return raw
        self.recalc_count += 1
        visiting.add(key)
        try:
            val = self._eval_node(self._ast[key], key[0], visiting)
        finally:
            visiting.remove(key)
        # Do not poison cache for transient cycle stack entries unless truly cyclic
        if val != ERR_CYCLE or not visiting:
            self._cache[key] = val
        return val

    def _eval_node(self, node: FNode, cur_sheet: str, visiting: set[CellKey]) -> Any:
        if isinstance(node, FLit):
            return node.value
        if isinstance(node, FCell):
            return self._eval_key(node.ref.key(cur_sheet), visiting)
        if isinstance(node, FRange):
            sh = node.ref.start.sheet or node.ref.end.sheet or cur_sheet
            r1, r2 = min(node.ref.start.row, node.ref.end.row), max(node.ref.start.row, node.ref.end.row)
            c1, c2 = min(node.ref.start.col, node.ref.end.col), max(node.ref.start.col, node.ref.end.col)
            grid: list[list[Any]] = []
            for r in range(r1, r2 + 1):
                grid.append([self._eval_key((sh, r, c), visiting) for c in range(c1, c2 + 1)])
            return grid
        if isinstance(node, FUnary):
            v = self._eval_node(node.expr, cur_sheet, visiting)
            if isinstance(v, SheetError):
                return v
            v = 0 if v is None else v
            if not isinstance(v, (int, float)) or isinstance(v, bool):
                return ERR_VALUE
            return -v if node.op == "-" else +v
        if isinstance(node, FBin):
            lv = self._eval_node(node.left, cur_sheet, visiting)
            if isinstance(lv, SheetError):
                return lv
            rv = self._eval_node(node.right, cur_sheet, visiting)
            if isinstance(rv, SheetError):
                return rv
            op = node.op
            if op == "&":
                return ("" if lv is None else str(lv)) + ("" if rv is None else str(rv))
            if op in ("=", "<>", "<", "<=", ">", ">="):
                if op == "=":
                    return lv == rv
                if op == "<>":
                    return lv != rv
                try:
                    if op == "<":
                        return lv < rv
                    if op == "<=":
                        return lv <= rv
                    if op == ">":
                        return lv > rv
                    if op == ">=":
                        return lv >= rv
                except TypeError:
                    return ERR_VALUE
            a = 0 if lv is None else lv
            b = 0 if rv is None else rv
            if not isinstance(a, (int, float)) or isinstance(a, bool) or not isinstance(b, (int, float)) or isinstance(b, bool):
                return ERR_VALUE
            if op == "+":
                return a + b
            if op == "-":
                return a - b
            if op == "*":
                return a * b
            if op == "/":
                if b == 0:
                    return ERR_DIV0
                return a / b
            if op == "^":
                return a**b
        if isinstance(node, FCall):
            fname = node.name
            # Short-circuit IF and IFERROR!
            if fname == "IF":
                if len(node.args) not in (2, 3):
                    return ERR_VALUE
                cond = self._eval_node(node.args[0], cur_sheet, visiting)
                if isinstance(cond, SheetError):
                    return cond
                if cond:
                    return self._eval_node(node.args[1], cur_sheet, visiting)
                return self._eval_node(node.args[2], cur_sheet, visiting) if len(node.args) == 3 else False
            if fname == "IFERROR":
                if len(node.args) != 2:
                    return ERR_VALUE
                v = self._eval_node(node.args[0], cur_sheet, visiting)
                if isinstance(v, SheetError):
                    return self._eval_node(node.args[1], cur_sheet, visiting)
                return v
            fn = BUILTIN_FUNCS.get(fname)
            if fn is None:
                return ERR_NAME
            eval_args = [self._eval_node(a, cur_sheet, visiting) for a in node.args]
            return fn(eval_args)
        return ERR_VALUE
''',
    "tests/test_smoke.py": r'''from sheetcalc import Workbook


def test_smoke_basic_formula():
    wb = Workbook()
    wb.set_cell("A1", 10)
    wb.set_cell("A2", 20)
    wb.set_cell("A3", "=A1 + A2")
    assert wb.get_value("A3") == 30
''',
}

_HIDDEN_TESTS: dict[str, str] = {
    "tests/test_hidden.py": r'''import pytest
from sheetcalc import (
    ERR_CYCLE,
    ERR_DIV0,
    ERR_NA,
    ERR_NAME,
    ERR_REF,
    Workbook,
    col_to_index,
    index_to_col,
    shift_formula,
)


def test_column_base26_and_cross_sheet_ranges():
    assert col_to_index("Z") == 26 and col_to_index("AA") == 27 and col_to_index("AZ") == 52
    assert index_to_col(26) == "Z" and index_to_col(27) == "AA" and index_to_col(702) == "ZZ"

    wb = Workbook()
    wb.set_cell("A1", 5, sheet="Data")
    wb.set_cell("A2", 15, sheet="Data")
    wb.set_cell("B1", "=SUM(Data!A1:A2) * 2")
    assert wb.get_value("B1") == 40


def test_short_circuit_if_iferror_and_error_propagation():
    wb = Workbook()
    wb.set_cell("A1", 0)
    wb.set_cell("B1", "=10/A1")
    wb.set_cell("C1", "=B1 + 5")
    wb.set_cell("D1", "=IF(A1=0, 99, 10/A1)")
    wb.set_cell("E1", "=IFERROR(10/A1, -1)")
    wb.set_cell("F1", "=NO_SUCH_FN(1)")
    assert wb.get_value("B1") == ERR_DIV0
    assert wb.get_value("C1") == ERR_DIV0
    assert wb.get_value("D1") == 99
    assert wb.get_value("E1") == -1
    assert wb.get_value("F1") == ERR_NAME


def test_cycle_detection_and_incremental_invalidation():
    wb = Workbook()
    wb.set_cell("A1", 2)
    wb.set_cell("B1", "=A1 * 3")
    wb.set_cell("C1", "=B1 + 1")
    wb.set_cell("Z1", "=100 + 1")
    assert wb.get_value("C1") == 7 and wb.get_value("Z1") == 101
    c_before = wb.recalc_count
    # Reading cached values should NOT recalculate!
    assert wb.get_value("C1") == 7 and wb.recalc_count == c_before
    # Updating A1 invalidates B1 & C1, NOT unrelated Z1!
    wb.set_cell("A1", 10)
    assert wb.get_value("C1") == 31
    assert wb.get_value("Z1") == 101
    assert wb.recalc_count == c_before + 2  # only B1 and C1 recalculated!

    # Cycle detection
    wb.set_cell("X1", "=Y1 + 1")
    wb.set_cell("Y1", "=X1 + 1")
    assert wb.get_value("X1") == ERR_CYCLE


def test_copy_shift_absolute_relative_and_ref_error():
    assert shift_formula("=A1 + $B$2 + $C3 + D$4", drow=2, dcol=1) == "=B3 + $B$2 + $C5 + E$4"
    assert shift_formula('=A1 & "A1"', drow=1, dcol=0) == '=A2 & "A1"'
    assert shift_formula("=A1 + $B$1", drow=-1, dcol=0) == "=#REF! + $B$1"

    wb = Workbook()
    wb.set_cell("A1", 10)
    wb.set_cell("A2", 20)
    wb.set_cell("B1", 100)
    wb.set_cell("C1", "=A1 + $B$1")
    wb.copy_cell("C1", "C2")
    assert wb.get_value("C2") == 120
    wb.set_cell("D1", "=#REF! + 1")
    assert wb.get_value("D1") == ERR_REF


def test_sumif_and_vlookup_exact_and_approx():
    wb = Workbook()
    rows = [("apple", 10), ("banana", 25), ("apple", 15)]
    for i, (k, v) in enumerate(rows, start=1):
        wb.set_cell(f"A{i}", k)
        wb.set_cell(f"B{i}", v)
    wb.set_cell("C1", '=SUMIF(A1:A3, "apple", B1:B3)')
    wb.set_cell("C2", '=SUMIF(B1:B3, ">=15")')
    assert wb.get_value("C1") == 25
    assert wb.get_value("C2") == 40

    # VLOOKUP exact & approximate
    grades = [(0, "F"), (60, "D"), (70, "C"), (80, "B"), (90, "A")]
    for i, (s, g) in enumerate(grades, start=1):
        wb.set_cell(f"E{i}", s)
        wb.set_cell(f"F{i}", g)
    wb.set_cell("G1", "=VLOOKUP(85, E1:F5, 2, TRUE)")
    wb.set_cell("G2", "=VLOOKUP(85, E1:F5, 2, FALSE)")
    wb.set_cell("G3", "=VLOOKUP(80, E1:F5, 2, FALSE)")
    assert wb.get_value("G1") == "B"
    assert wb.get_value("G2") == ERR_NA
    assert wb.get_value("G3") == "B"
''',
}

REPO_SPREADSHEET = HardRepoBlueprint(
    repo_id="spreadsheet",
    split="train",
    summary="Multi-sheet spreadsheet engine with A1/base-26 coords, formula AST, DAG dirty invalidation, cycle/error propagation, copy-shift anchors, SUMIF, and VLOOKUP",
    files=_FILES,
    hidden_tests=_HIDDEN_TESTS,
    tasks=(
        HardTaskSpec(
            task_id="sh_01_base26_col_conversion",
            kind="compound_bug",
            category="coords",
            title="Multi-letter columns (AA, AZ, ZZ) convert wrong and cross-sheet ranges lose sheet prefix",
            description=(
                "Two coordinate/range bugs across `sheetcalc/coords.py` and `sheetcalc/workbook.py`:\n"
                "1. `index_to_col(26)` / `index_to_col(27)` produce off-by-one letters (`AA`/`BA`) because base-26 "
                "bijective conversion lacks `n - 1` adjustment.\n"
                "2. Cross-sheet ranges like `Data!A1:A2` evaluate on the current sheet instead of `Data`.\n\n"
                "Fix `index_to_col` and cross-sheet range evaluation."
            ),
            mutations=(
                ("sheetcalc/coords.py", "        n, rem = divmod(n - 1, 26)\n        chars.append(chr(ord(\"A\") + rem))", "        n, rem = divmod(n, 26)\n        chars.append(chr(ord(\"A\") + rem))"),
                ("sheetcalc/workbook.py", "            sh = node.ref.start.sheet or node.ref.end.sheet or cur_sheet", "            sh = cur_sheet"),
            ),
        ),
        HardTaskSpec(
            task_id="sh_02_if_iferror_short_circuit",
            kind="compound_bug",
            category="error_propagation",
            title="IF evaluates untaken branch triggering #DIV/0! and IFERROR fails to catch SheetError",
            description=(
                "Error handling in `sheetcalc/workbook.py` has two defects:\n"
                "1. `IF(A1=0, 99, 10/A1)` eagerly evaluates both branches before choosing, returning `#DIV/0!` instead of `99`.\n"
                "2. `IFERROR(10/A1, -1)` returns `#DIV/0!` instead of the fallback `-1`.\n\n"
                "Fix short-circuit evaluation for `IF` and `IFERROR` in `sheetcalc/workbook.py`."
            ),
            mutations=(
                ("sheetcalc/workbook.py", "            if fname == \"IF\":\n                if len(node.args) not in (2, 3):\n                    return ERR_VALUE\n                cond = self._eval_node(node.args[0], cur_sheet, visiting)\n                if isinstance(cond, SheetError):\n                    return cond\n                if cond:\n                    return self._eval_node(node.args[1], cur_sheet, visiting)\n                return self._eval_node(node.args[2], cur_sheet, visiting) if len(node.args) == 3 else False\n            if fname == \"IFERROR\":\n                if len(node.args) != 2:\n                    return ERR_VALUE\n                v = self._eval_node(node.args[0], cur_sheet, visiting)\n                if isinstance(v, SheetError):\n                    return self._eval_node(node.args[1], cur_sheet, visiting)\n                return v", "            if fname == \"IF\":\n                evals = [self._eval_node(a, cur_sheet, visiting) for a in node.args]\n                for x in evals:\n                    if isinstance(x, SheetError):\n                        return x\n                return evals[1] if evals[0] else (evals[2] if len(evals) > 2 else False)\n            if fname == \"IFERROR\":\n                return self._eval_node(node.args[0], cur_sheet, visiting)"),
            ),
        ),
        HardTaskSpec(
            task_id="sh_03_incremental_invalidation_and_cycles",
            kind="compound_bug",
            category="dag_recalc",
            title="Updating a cell fails to invalidate transitive dependents and circular formulas cause RecursionError",
            description=(
                "Dependency graph tracking in `sheetcalc/workbook.py` has two bugs:\n"
                "1. Updating `A1` only invalidates `A1` (or clears the entire workbook cache), leaving downstream `C1` stale "
                "or unnecessarily recalculating unrelated `Z1`.\n"
                "2. Circular references (`X1 = Y1 + 1`, `Y1 = X1 + 1`) hit `RecursionError` instead of returning `ERR_CYCLE`.\n\n"
                "Fix transitive cache invalidation and cycle detection in `sheetcalc/workbook.py`."
            ),
            mutations=(
                ("sheetcalc/workbook.py", "            for dep in self._rev_deps.get(k, ()):\n                if dep not in seen:\n                    queue.append(dep)", "            pass"),
                ("sheetcalc/workbook.py", "        if key in visiting:\n            return ERR_CYCLE", "        pass"),
            ),
        ),
        HardTaskSpec(
            task_id="sh_04_shift_formula_anchors_and_strings",
            kind="feature_impl",
            category="copy_shift",
            title="Implement shift_formula respecting $ absolute anchors, string literals, and #REF! bounds",
            description=(
                "Implement `shift_formula(formula, *, drow=0, dcol=0)` in `sheetcalc/coords.py`:\n"
                "1. Shift relative column/row coordinates by `(dcol, drow)` while leaving `$`-anchored components unchanged.\n"
                "2. Do NOT modify text inside double-quoted string literals (e.g. `=A1 & \"A1\"` -> `=A2 & \"A1\"`).\n"
                "3. If a shifted coordinate becomes `<= 0`, replace that cell reference with `#REF!`."
            ),
            mutations=(
                ("sheetcalc/coords.py", "        new_c = c if abs_c else c + dcol\n        new_r = r if abs_r else r + drow\n        if new_c <= 0 or new_r <= 0:\n            return \"#REF!\"\n        prefix = f\"{sheet}!\" if sheet else \"\"\n        return f\"{prefix}{abs_c}{index_to_col(new_c)}{abs_r}{new_r}\"", "        return f\"{index_to_col(max(1, c + dcol))}{max(1, r + drow)}\""),
                ("sheetcalc/coords.py", "        if formula[i] == '\"':\n            j = i + 1\n            while j < n and formula[j] != '\"':\n                j += 1\n            out.append(formula[i : j + 1])\n            i = j + 1\n        else:", "        if False:\n            pass\n        else:"),
            ),
        ),
        HardTaskSpec(
            task_id="sh_05_sumif_and_criteria_operators",
            kind="feature_impl",
            category="functions",
            title="Implement SUMIF with exact and comparison operator criteria (>=, <=, <>, >, <)",
            description=(
                "Implement `_match_criteria` and `_fn_sumif` in `sheetcalc/functions.py`:\n"
                "1. Support 2-arg `SUMIF(range, criteria)` and 3-arg `SUMIF(criteria_range, criteria, sum_range)`.\n"
                "2. Support exact matching (strings/numbers) AND comparison operator strings like `\">=15\"`, `\"<10\"`, `\"<>0\"`.\n"
                "3. Propagate any `SheetError` encountered in matched sum cells."
            ),
            mutations=(
                ("sheetcalc/functions.py", "def _fn_sumif(args: list[Any]) -> Any:\n    if len(args) not in (2, 3):\n        return ERR_VALUE\n    crit_range = _flatten([args[0]])\n    criteria = args[1]\n    sum_range = _flatten([args[2]]) if len(args) == 3 else crit_range\n    if len(crit_range) != len(sum_range):\n        return ERR_VALUE\n    total = 0.0\n    for cv, sv in zip(crit_range, sum_range):\n        if _match_criteria(cv, criteria):\n            if isinstance(sv, SheetError):\n                return sv\n            if isinstance(sv, (int, float)) and not isinstance(sv, bool):\n                total += sv\n    return int(total) if total == int(total) else total", "def _fn_sumif(args: list[Any]) -> Any:\n    return 0"),
            ),
        ),
        HardTaskSpec(
            task_id="sh_06_vlookup_exact_and_approx",
            kind="feature_impl",
            category="functions",
            title="Implement VLOOKUP supporting exact (FALSE) and sorted approximate (TRUE) lookups",
            description=(
                "Implement `_fn_vlookup` in `sheetcalc/functions.py`:\n"
                "1. Signature: `VLOOKUP(lookup_val, table_2d, col_index_1based[, approx=True])`.\n"
                "2. Validate `col_index` in `[1, num_cols]` (returning `ERR_VALUE` otherwise).\n"
                "3. When `approx=False`: return `row[col_index - 1]` for first row with `row[0] == lookup_val`, else `ERR_NA`.\n"
                "4. When `approx=True`: return `row[col_index - 1]` for the last row with `row[0] <= lookup_val`, else `ERR_NA`."
            ),
            mutations=(
                ("sheetcalc/functions.py", "def _fn_vlookup(args: list[Any]) -> Any:\n    \"\"\"VLOOKUP(lookup_val, table_2d, col_index_1based[, exact_match_false=False]).\"\"\"\n    if len(args) not in (3, 4):\n        return ERR_VALUE\n    key, table, col_idx = args[0], args[1], args[2]\n    approx = bool(args[3]) if len(args) == 4 else True\n    if isinstance(key, SheetError):\n        return key\n    if not isinstance(table, list) or not table or not isinstance(table[0], list):\n        return ERR_VALUE\n    if not isinstance(col_idx, (int, float)) or int(col_idx) < 1 or int(col_idx) > len(table[0]):\n        return ERR_VALUE\n    ci = int(col_idx) - 1\n    if not approx:\n        for row in table:\n            if row[0] == key:\n                return row[ci]\n        return ERR_NA\n    # Approximate match: largest key <= lookup_val in sorted first column\n    best = None\n    for row in table:\n        if row[0] is not None and not isinstance(row[0], SheetError) and row[0] <= key:\n            best = row[ci]\n    return best if best is not None else ERR_NA", "def _fn_vlookup(args: list[Any]) -> Any:\n    return ERR_NA"),
            ),
        ),
        HardTaskSpec(
            task_id="sh_07_error_propagation_div0_and_unknown_fn",
            kind="compound_bug",
            category="error_propagation",
            title="Division by zero raises ZeroDivisionError and unknown functions crash instead of #NAME?",
            description=(
                "Error propagation in `sheetcalc/workbook.py` crashes with Python exceptions instead of returning Excel errors:\n"
                "1. `10 / 0` raises `ZeroDivisionError` instead of returning `ERR_DIV0`.\n"
                "2. Binary operations fail to propagate `SheetError` from `left`/`right` operands.\n"
                "3. Unknown function calls crash instead of returning `ERR_NAME`.\n\n"
                "Fix error handling in `sheetcalc/workbook.py`."
            ),
            mutations=(
                ("sheetcalc/workbook.py", "            if op == \"/\":\n                if b == 0:\n                    return ERR_DIV0\n                return a / b", "            if op == \"/\":\n                return a / b"),
                ("sheetcalc/workbook.py", "            if fn is None:\n                return ERR_NAME", "            assert fn is not None"),
            ),
        ),
        HardTaskSpec(
            task_id="sh_08_copy_cell_formula_shift",
            kind="compound_bug",
            category="copy_shift",
            title="Workbook.copy_cell copies formulas verbatim without shifting relative cell references",
            description=(
                "Calling `wb.copy_cell('C1', 'C2')` copies `=A1 + $B$1` verbatim instead of shifting relative `A1` to `A2` "
                "while preserving `$B$1`.\n\n"
                "Fix `Workbook.copy_cell` in `sheetcalc/workbook.py`."
            ),
            mutations=(
                ("sheetcalc/workbook.py", "        if isinstance(raw, str) and raw.startswith(\"=\"):\n            shifted = shift_formula(raw, drow=dref.row - sref.row, dcol=dref.col - sref.col)\n            self.set_cell(dst_addr, shifted, sheet=dref.sheet or sh)", "        if isinstance(raw, str) and raw.startswith(\"=\"):\n            self.set_cell(dst_addr, raw, sheet=dref.sheet or sh)"),
            ),
        ),
        HardTaskSpec(
            task_id="sh_09_cache_clears_entire_workbook",
            kind="compound_bug",
            category="dag_recalc",
            title="set_cell wipes entire workbook cache causing unrelated cells to recalculate",
            description=(
                "Modifying cell `A1` clears `self._cache` globally (forcing unrelated cell `Z1` to recalculate!) instead "
                "of invalidating only `A1` and its transitive reverse dependents.\n\n"
                "Fix `_invalidate_transitive` and `_deps` registration in `sheetcalc/workbook.py`."
            ),
            mutations=(
                ("sheetcalc/workbook.py", "    def _invalidate_transitive(self, start: CellKey) -> None:\n        queue = [start]\n        seen: set[CellKey] = set()\n        while queue:\n            k = queue.pop(0)\n            if k in seen:\n                continue\n            seen.add(k)\n            self._cache.pop(k, None)\n            for dep in self._rev_deps.get(k, ()):\n                if dep not in seen:\n                    queue.append(dep)", "    def _invalidate_transitive(self, start: CellKey) -> None:\n        self._cache.clear()"),
            ),
        ),
        HardTaskSpec(
            task_id="sh_10_ref_error_literal_parsing",
            kind="compound_bug",
            category="parser",
            title="Formula parser rejects #REF! error literals and & string concatenation operator",
            description=(
                "Two parser issues in `sheetcalc/parser.py`:\n"
                "1. Formulas containing `#REF!` (produced when shifting a formula out of bounds) fail tokenization.\n"
                "2. String concatenation operator `&` is not handled in expression evaluation.\n\n"
                "Fix `#REF!` lexing/parsing and `&` evaluation."
            ),
            mutations=(
                ("sheetcalc/parser.py", "        if src.startswith(\"#REF!\", i):\n            toks.append((\"ERR\", \"#REF!\"))\n            i += 5\n            continue", "        pass"),
                ("sheetcalc/workbook.py", "            if op == \"&\":\n                return (\"\" if lv is None else str(lv)) + (\"\" if rv is None else str(rv))", "            if False:\n                return \"\""),
            ),
        ),
        HardTaskSpec(
            task_id="sh_11_range_2d_preservation_for_vlookup",
            kind="compound_bug",
            category="ranges",
            title="FRange flattens 2D tables into 1D list breaking VLOOKUP row/column indexing",
            description=(
                "In `sheetcalc/workbook.py`, evaluating an `FRange` like `E1:F5` returns a flat 1D list instead of a "
                "2D list of rows, breaking `VLOOKUP` table indexing.\n\n"
                "Fix `FRange` evaluation in `sheetcalc/workbook.py`."
            ),
            mutations=(
                ("sheetcalc/workbook.py", "            grid: list[list[Any]] = []\n            for r in range(r1, r2 + 1):\n                grid.append([self._eval_key((sh, r, c), visiting) for c in range(c1, c2 + 1)])\n            return grid", "            flat: list[Any] = []\n            for r in range(r1, r2 + 1):\n                for c in range(c1, c2 + 1):\n                    flat.append(self._eval_key((sh, r, c), visiting))\n            return flat"),
            ),
        ),
        HardTaskSpec(
            task_id="sh_12_sum_range_error_and_bool_handling",
            kind="compound_bug",
            category="functions",
            title="SUM ignores SheetError inside ranges and fails to flatten 2D range grids",
            description=(
                "In `sheetcalc/functions.py`, `_flatten` only unpacks 1 level (failing on 2D range matrices returned by "
                "`FRange`), causing `SUM(Data!A1:A2)` to return 0.\n\n"
                "Fix `_flatten` and `_fn_sum` in `sheetcalc/functions.py`."
            ),
            mutations=(
                ("sheetcalc/functions.py", "        if isinstance(a, list):\n            for x in a:\n                if isinstance(x, list):\n                    out.extend(x)\n                else:\n                    out.append(x)", "        if isinstance(a, list):\n            out.extend(a)"),
            ),
        ),
        HardTaskSpec(
            task_id="sh_13_vlookup_approx_vs_exact_flag",
            kind="compound_bug",
            category="functions",
            title="VLOOKUP ignores 4th exact/approx argument and uses 0-based col index instead of 1-based",
            description=(
                "In `sheetcalc/functions.py`, `_fn_vlookup` always performs approximate matching (ignoring `FALSE`) and "
                "indexes `row[int(col_idx)]` instead of `row[int(col_idx) - 1]`.\n\n"
                "Fix `_fn_vlookup` in `sheetcalc/functions.py`."
            ),
            mutations=(
                ("sheetcalc/functions.py", "    approx = bool(args[3]) if len(args) == 4 else True", "    approx = True"),
                ("sheetcalc/functions.py", "    ci = int(col_idx) - 1", "    ci = int(col_idx)"),
            ),
        ),
        HardTaskSpec(
            task_id="sh_14_sumif_criteria_comparison_ops",
            kind="compound_bug",
            category="functions",
            title="SUMIF criteria parser only checks equality and ignores >= / <= / <> numeric comparisons",
            description=(
                "In `sheetcalc/functions.py`, `_match_criteria` skips operator prefixes like `'>=15'`, causing "
                "`SUMIF(B1:B3, '>=15')` to return `0`.\n\n"
                "Fix `_match_criteria` in `sheetcalc/functions.py`."
            ),
            mutations=(
                ("sheetcalc/functions.py", "    if isinstance(criteria, str):\n        for op in (\">=\", \"<=\", \"<>\", \">\", \"<\", \"=\"):", "    if False:\n        for op in (\">=\",):"),
            ),
        ),
        HardTaskSpec(
            task_id="sh_15_parser_boolean_and_neg_literals",
            kind="compound_bug",
            category="parser",
            title="Formula parser treats TRUE/FALSE as cell references and breaks on unary minus (-1)",
            description=(
                "In `sheetcalc/parser.py`, `TRUE`/`FALSE` are passed to `parse_cell_ref` instead of returning boolean "
                "`FLit`, and `parse_unary` drops the `-` sign.\n\n"
                "Fix boolean literals and unary minus in `sheetcalc/parser.py`."
            ),
            mutations=(
                ("sheetcalc/parser.py", "            if up == \"TRUE\":\n                return FLit(True)\n            if up == \"FALSE\":\n                return FLit(False)", "            pass"),
                ("sheetcalc/parser.py", "        if self.peek()[0] == \"OP\" and self.peek()[1] in (\"+\", \"-\"):\n            op = self.toks[self.pos][1]\n            self.pos += 1\n            return FUnary(op, self.parse_unary())", "        if self.peek()[0] == \"OP\" and self.peek()[1] in (\"+\", \"-\"):\n            self.pos += 1\n            return self.parse_unary()"),
            ),
        ),
        HardTaskSpec(
            task_id="sh_16_dep_extraction_ignores_ranges",
            kind="compound_bug",
            category="dag_recalc",
            title="Dependency extraction skips FRange and FCall arguments leaving range formulas stale on edit",
            description=(
                "In `sheetcalc/workbook.py`, `_extract_deps` skips `FRange` and `FCall` nodes, so editing a cell inside "
                "`A1:A3` or inside a function call fails to invalidate dependent formulas.\n\n"
                "Fix `_extract_deps` in `sheetcalc/workbook.py`."
            ),
            mutations=(
                ("sheetcalc/workbook.py", "        elif isinstance(node, FRange):\n            out.update(node.ref.expand(cur_sheet))", "        elif isinstance(node, FRange):\n            pass"),
                ("sheetcalc/workbook.py", "        elif isinstance(node, FBin):\n            out.update(self._extract_deps(node.left, cur_sheet))\n            out.update(self._extract_deps(node.right, cur_sheet))", "        elif isinstance(node, FBin):\n            pass"),
            ),
        ),
        HardTaskSpec(
            task_id="sh_17_col_to_index_multichar_bug",
            kind="compound_bug",
            category="coords",
            title="col_to_index fails for multi-character columns (AA, AZ) and shift_formula drops sheet prefix",
            description=(
                "In `sheetcalc/coords.py`, `col_to_index` uses base 25 instead of 26, and `shift_formula` omits `$` "
                "anchor markers on output.\n\n"
                "Fix `col_to_index` and `shift_formula` in `sheetcalc/coords.py`."
            ),
            mutations=(
                ("sheetcalc/coords.py", "        val = val * 26 + (ord(ch) - ord(\"A\") + 1)", "        val = val * 25 + (ord(ch) - ord(\"A\") + 1)"),
                ("sheetcalc/coords.py", "        return f\"{prefix}{abs_c}{index_to_col(new_c)}{abs_r}{new_r}\"", "        return f\"{prefix}{index_to_col(new_c)}{new_r}\""),
            ),
        ),
        HardTaskSpec(
            task_id="sh_18_binop_error_propagation",
            kind="compound_bug",
            category="error_propagation",
            title="Binary operators turn upstream #DIV/0! into #VALUE! instead of propagating original error",
            description=(
                "In `sheetcalc/workbook.py`, `FBin` skips checking `isinstance(lv, SheetError)` / `isinstance(rv, SheetError)` "
                "before numeric type checks, turning `#DIV/0!` and `#REF!` into `#VALUE!`.\n\n"
                "Fix error propagation across `FBin` in `sheetcalc/workbook.py`."
            ),
            mutations=(
                ("sheetcalc/workbook.py", "            if isinstance(lv, SheetError):\n                return lv\n            rv = self._eval_node(node.right, cur_sheet, visiting)\n            if isinstance(rv, SheetError):\n                return rv", "            rv = self._eval_node(node.right, cur_sheet, visiting)"),
            ),
        ),
    ),
)
