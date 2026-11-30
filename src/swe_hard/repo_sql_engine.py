"""Train Hard SWE Repo 1: `sql_engine` — Relational SQL Engine with JOINs, GROUP BY, HAVING & 3-Valued NULL Logic.

7 interconnected source files (~700 LOC) + passing `tests/test_smoke.py` + 18 hard multi-file tasks.
"""

from __future__ import annotations

from swe_hard.schema import HardRepoBlueprint, HardTaskSpec

_FILES: dict[str, str] = {
    "minisql/__init__.py": (
        "from .lexer import SQLError, Token, tokenize\n"
        "from .ast_nodes import (\n"
        "    Expr, Literal, ColumnRef, BinOp, UnaryOp, IsNull, BetweenExpr, InExpr,\n"
        "    LikeExpr, CaseExpr, FuncCall, SelectItem, JoinClause, OrderItem,\n"
        "    SelectStmt, InsertStmt, UpdateStmt, DeleteStmt,\n"
        ")\n"
        "from .parser import parse_sql\n"
        "from .expr import eval_expr, sql_truthy, sql_and, sql_or, sql_not\n"
        "from .executor import Database, Table\n\n"
        "__all__ = [\n"
        "    'SQLError', 'Token', 'tokenize', 'parse_sql', 'eval_expr',\n"
        "    'sql_truthy', 'sql_and', 'sql_or', 'sql_not', 'Database', 'Table',\n"
        "]\n"
    ),
    "minisql/lexer.py": r'''from __future__ import annotations
from dataclasses import dataclass


class SQLError(Exception):
    """Raised on SQL lexing, parsing, or execution errors."""


@dataclass(frozen=True)
class Token:
    kind: str
    value: str
    pos: int


KEYWORDS = {
    "SELECT", "DISTINCT", "FROM", "WHERE", "JOIN", "INNER", "LEFT", "RIGHT", "CROSS", "OUTER",
    "ON", "AS", "GROUP", "BY", "HAVING", "ORDER", "ASC", "DESC", "NULLS", "FIRST", "LAST",
    "LIMIT", "OFFSET", "AND", "OR", "NOT", "IS", "NULL", "TRUE", "FALSE", "IN", "BETWEEN",
    "LIKE", "CASE", "WHEN", "THEN", "ELSE", "END", "INSERT", "INTO", "VALUES", "UPDATE",
    "SET", "DELETE",
}

_TWO_CHAR = {"!=", "<>", "<=", ">=", "||"}
_ONE_CHAR = {
    "(": "LPAREN", ")": "RPAREN", ",": "COMMA", ".": "DOT", ";": "SEMI",
    "*": "STAR", "+": "PLUS", "-": "MINUS", "/": "SLASH", "%": "PERCENT",
    "=": "OP", "<": "OP", ">": "OP",
}


def tokenize(sql: str) -> list[Token]:
    tokens: list[Token] = []
    i = 0
    n = len(sql)
    while i < n:
        ch = sql[i]
        if ch in " \t\r\n":
            i += 1
            continue
        if sql.startswith("--", i):
            while i < n and sql[i] != "\n":
                i += 1
            continue
        if i + 2 <= n and sql[i : i + 2] in _TWO_CHAR:
            op = sql[i : i + 2]
            tokens.append(Token("OP", "!=" if op == "<>" else op, i))
            i += 2
            continue
        if ch in _ONE_CHAR:
            tokens.append(Token(_ONE_CHAR[ch], ch, i))
            i += 1
            continue
        if ch == "'":
            start = i
            i += 1
            buf: list[str] = []
            while i < n:
                if sql[i] == "'":
                    if i + 1 < n and sql[i + 1] == "'":
                        buf.append("'")
                        i += 2
                    else:
                        i += 1
                        break
                else:
                    buf.append(sql[i])
                    i += 1
            else:
                raise SQLError(f"Unterminated string literal at {start}")
            tokens.append(Token("STRING", "".join(buf), start))
            continue
        if ch.isdigit():
            start = i
            while i < n and sql[i].isdigit():
                i += 1
            is_float = False
            if i < n and sql[i] == "." and i + 1 < n and sql[i + 1].isdigit():
                is_float = True
                i += 1
                while i < n and sql[i].isdigit():
                    i += 1
            tokens.append(Token("FLOAT" if is_float else "INT", sql[start:i], start))
            continue
        if ch.isalpha() or ch == "_":
            start = i
            while i < n and (sql[i].isalnum() or sql[i] == "_"):
                i += 1
            word = sql[start:i]
            up = word.upper()
            if up in KEYWORDS:
                tokens.append(Token("KW", up, start))
            else:
                tokens.append(Token("IDENT", word, start))
            continue
        raise SQLError(f"Unexpected character {ch!r} at {i}")
    tokens.append(Token("EOF", "", n))
    return tokens
''',
    "minisql/ast_nodes.py": r'''from __future__ import annotations
from dataclasses import dataclass
from typing import Any


class Expr:
    pass


@dataclass(frozen=True)
class Literal(Expr):
    value: Any


@dataclass(frozen=True)
class ColumnRef(Expr):
    name: str
    table: str | None = None


@dataclass(frozen=True)
class UnaryOp(Expr):
    op: str
    operand: Expr


@dataclass(frozen=True)
class BinOp(Expr):
    op: str
    left: Expr
    right: Expr


@dataclass(frozen=True)
class IsNull(Expr):
    expr: Expr
    negated: bool = False


@dataclass(frozen=True)
class BetweenExpr(Expr):
    expr: Expr
    low: Expr
    high: Expr
    negated: bool = False


@dataclass(frozen=True)
class InExpr(Expr):
    expr: Expr
    items: tuple[Expr, ...]
    negated: bool = False


@dataclass(frozen=True)
class LikeExpr(Expr):
    expr: Expr
    pattern: Expr
    negated: bool = False


@dataclass(frozen=True)
class CaseExpr(Expr):
    whens: tuple[tuple[Expr, Expr], ...]
    else_expr: Expr | None = None


@dataclass(frozen=True)
class FuncCall(Expr):
    name: str
    args: tuple[Expr, ...]
    distinct: bool = False
    star: bool = False


@dataclass(frozen=True)
class SelectItem:
    expr: Expr | None  # None means '*'
    alias: str | None = None
    table_star: str | None = None


@dataclass(frozen=True)
class JoinClause:
    join_type: str  # "INNER" | "LEFT" | "RIGHT" | "CROSS"
    table: str
    alias: str | None
    on_expr: Expr | None


@dataclass(frozen=True)
class OrderItem:
    expr: Expr
    desc: bool = False
    nulls_first: bool | None = None


@dataclass(frozen=True)
class SelectStmt:
    items: tuple[SelectItem, ...]
    from_table: str
    from_alias: str | None
    joins: tuple[JoinClause, ...]
    where: Expr | None
    group_by: tuple[Expr, ...]
    having: Expr | None
    order_by: tuple[OrderItem, ...]
    limit: int | None
    offset: int
    distinct: bool = False


@dataclass(frozen=True)
class InsertStmt:
    table: str
    columns: tuple[str, ...] | None
    rows: tuple[tuple[Expr, ...], ...]


@dataclass(frozen=True)
class UpdateStmt:
    table: str
    assignments: tuple[tuple[str, Expr], ...]
    where: Expr | None


@dataclass(frozen=True)
class DeleteStmt:
    table: str
    where: Expr | None
''',
    "minisql/parser.py": r'''from __future__ import annotations
from .ast_nodes import (
    BetweenExpr,
    BinOp,
    CaseExpr,
    ColumnRef,
    DeleteStmt,
    Expr,
    FuncCall,
    InExpr,
    InsertStmt,
    IsNull,
    JoinClause,
    LikeExpr,
    Literal,
    OrderItem,
    SelectItem,
    SelectStmt,
    UnaryOp,
    UpdateStmt,
)
from .lexer import SQLError, Token, tokenize


class _Parser:
    def __init__(self, tokens: list[Token]) -> None:
        self.tokens = tokens
        self.pos = 0

    def peek(self, off: int = 0) -> Token:
        return self.tokens[min(self.pos + off, len(self.tokens) - 1)]

    def match_kw(self, *kws: str) -> bool:
        t = self.peek()
        if t.kind == "KW" and t.value in kws:
            self.pos += 1
            return True
        return False

    def expect_kw(self, kw: str) -> Token:
        t = self.peek()
        if t.kind != "KW" or t.value != kw:
            raise SQLError(f"Expected keyword {kw}, got {t.value!r} at {t.pos}")
        self.pos += 1
        return t

    def expect(self, kind: str, value: str | None = None) -> Token:
        t = self.peek()
        if t.kind != kind or (value is not None and t.value != value):
            raise SQLError(f"Expected {kind} {value or ''}, got {t.kind}({t.value!r}) at {t.pos}")
        self.pos += 1
        return t

    def parse_stmt(self):
        t = self.peek()
        if t.kind == "KW" and t.value == "SELECT":
            stmt = self.parse_select()
        elif t.kind == "KW" and t.value == "INSERT":
            stmt = self.parse_insert()
        elif t.kind == "KW" and t.value == "UPDATE":
            stmt = self.parse_update()
        elif t.kind == "KW" and t.value == "DELETE":
            stmt = self.parse_delete()
        else:
            raise SQLError(f"Unsupported SQL statement starting with {t.value!r}")
        if self.peek().kind == "SEMI":
            self.pos += 1
        if self.peek().kind != "EOF":
            raise SQLError(f"Unexpected trailing token {self.peek().value!r}")
        return stmt

    def parse_select(self) -> SelectStmt:
        self.expect_kw("SELECT")
        distinct = self.match_kw("DISTINCT")
        items: list[SelectItem] = []
        while True:
            if self.peek().kind == "STAR":
                self.pos += 1
                items.append(SelectItem(None))
            elif self.peek().kind == "IDENT" and self.peek(1).kind == "DOT" and self.peek(2).kind == "STAR":
                tbl = self.expect("IDENT").value
                self.expect("DOT")
                self.expect("STAR")
                items.append(SelectItem(None, table_star=tbl))
            else:
                e = self.parse_expr()
                alias: str | None = None
                if self.match_kw("AS"):
                    alias = self.expect("IDENT").value
                elif self.peek().kind == "IDENT":
                    alias = self.expect("IDENT").value
                items.append(SelectItem(e, alias=alias))
            if self.peek().kind == "COMMA":
                self.pos += 1
            else:
                break

        self.expect_kw("FROM")
        from_table = self.expect("IDENT").value
        from_alias = self._maybe_alias()

        joins: list[JoinClause] = []
        while True:
            jt: str | None = None
            if self.match_kw("INNER"):
                self.expect_kw("JOIN")
                jt = "INNER"
            elif self.match_kw("LEFT"):
                self.match_kw("OUTER")
                self.expect_kw("JOIN")
                jt = "LEFT"
            elif self.match_kw("RIGHT"):
                self.match_kw("OUTER")
                self.expect_kw("JOIN")
                jt = "RIGHT"
            elif self.match_kw("CROSS"):
                self.expect_kw("JOIN")
                jt = "CROSS"
            elif self.match_kw("JOIN"):
                jt = "INNER"
            else:
                break
            jtable = self.expect("IDENT").value
            jalias = self._maybe_alias()
            on_expr: Expr | None = None
            if jt != "CROSS":
                self.expect_kw("ON")
                on_expr = self.parse_expr()
            joins.append(JoinClause(jt, jtable, jalias, on_expr))

        where = self.parse_expr() if self.match_kw("WHERE") else None

        group_by: list[Expr] = []
        if self.match_kw("GROUP"):
            self.expect_kw("BY")
            while True:
                group_by.append(self.parse_expr())
                if self.peek().kind == "COMMA":
                    self.pos += 1
                else:
                    break

        having = self.parse_expr() if self.match_kw("HAVING") else None

        order_by: list[OrderItem] = []
        if self.match_kw("ORDER"):
            self.expect_kw("BY")
            while True:
                oe = self.parse_expr()
                desc = False
                if self.match_kw("DESC"):
                    desc = True
                else:
                    self.match_kw("ASC")
                nf: bool | None = None
                if self.match_kw("NULLS"):
                    if self.match_kw("FIRST"):
                        nf = True
                    elif self.match_kw("LAST"):
                        nf = False
                    else:
                        raise SQLError("Expected FIRST or LAST after NULLS")
                order_by.append(OrderItem(oe, desc=desc, nulls_first=nf))
                if self.peek().kind == "COMMA":
                    self.pos += 1
                else:
                    break

        limit: int | None = None
        offset = 0
        if self.match_kw("LIMIT"):
            limit = int(self.expect("INT").value)
        if self.match_kw("OFFSET"):
            offset = int(self.expect("INT").value)

        return SelectStmt(
            items=tuple(items),
            from_table=from_table,
            from_alias=from_alias,
            joins=tuple(joins),
            where=where,
            group_by=tuple(group_by),
            having=having,
            order_by=tuple(order_by),
            limit=limit,
            offset=offset,
            distinct=distinct,
        )

    def _maybe_alias(self) -> str | None:
        if self.match_kw("AS"):
            return self.expect("IDENT").value
        if self.peek().kind == "IDENT":
            return self.expect("IDENT").value
        return None

    def parse_insert(self) -> InsertStmt:
        self.expect_kw("INSERT")
        self.expect_kw("INTO")
        tbl = self.expect("IDENT").value
        cols: tuple[str, ...] | None = None
        if self.peek().kind == "LPAREN":
            self.pos += 1
            clist = []
            while True:
                clist.append(self.expect("IDENT").value)
                if self.peek().kind == "COMMA":
                    self.pos += 1
                else:
                    break
            self.expect("RPAREN")
            cols = tuple(clist)
        self.expect_kw("VALUES")
        rows = []
        while True:
            self.expect("LPAREN")
            vals = []
            while True:
                vals.append(self.parse_expr())
                if self.peek().kind == "COMMA":
                    self.pos += 1
                else:
                    break
            self.expect("RPAREN")
            rows.append(tuple(vals))
            if self.peek().kind == "COMMA":
                self.pos += 1
            else:
                break
        return InsertStmt(tbl, cols, tuple(rows))

    def parse_update(self) -> UpdateStmt:
        self.expect_kw("UPDATE")
        tbl = self.expect("IDENT").value
        self.expect_kw("SET")
        assigns = []
        while True:
            col = self.expect("IDENT").value
            self.expect("OP", "=")
            val = self.parse_expr()
            assigns.append((col, val))
            if self.peek().kind == "COMMA":
                self.pos += 1
            else:
                break
        where = self.parse_expr() if self.match_kw("WHERE") else None
        return UpdateStmt(tbl, tuple(assigns), where)

    def parse_delete(self) -> DeleteStmt:
        self.expect_kw("DELETE")
        self.expect_kw("FROM")
        tbl = self.expect("IDENT").value
        where = self.parse_expr() if self.match_kw("WHERE") else None
        return DeleteStmt(tbl, where)

    def parse_expr(self) -> Expr:
        return self.parse_or()

    def parse_or(self) -> Expr:
        left = self.parse_and()
        while self.match_kw("OR"):
            left = BinOp("OR", left, self.parse_and())
        return left

    def parse_and(self) -> Expr:
        left = self.parse_not()
        while self.match_kw("AND"):
            left = BinOp("AND", left, self.parse_not())
        return left

    def parse_not(self) -> Expr:
        if self.match_kw("NOT"):
            return UnaryOp("NOT", self.parse_not())
        return self.parse_comparison()

    def parse_comparison(self) -> Expr:
        left = self.parse_add()
        if self.match_kw("IS"):
            neg = self.match_kw("NOT")
            self.expect_kw("NULL")
            return IsNull(left, negated=neg)
        neg = False
        if self.peek().kind == "KW" and self.peek().value == "NOT":
            if self.peek(1).kind == "KW" and self.peek(1).value in ("IN", "BETWEEN", "LIKE"):
                self.pos += 1
                neg = True
        if self.match_kw("BETWEEN"):
            lo = self.parse_add()
            self.expect_kw("AND")
            hi = self.parse_add()
            return BetweenExpr(left, lo, hi, negated=neg)
        if self.match_kw("IN"):
            self.expect("LPAREN")
            items = []
            while True:
                items.append(self.parse_expr())
                if self.peek().kind == "COMMA":
                    self.pos += 1
                else:
                    break
            self.expect("RPAREN")
            return InExpr(left, tuple(items), negated=neg)
        if self.match_kw("LIKE"):
            pat = self.parse_add()
            return LikeExpr(left, pat, negated=neg)
        if self.peek().kind == "OP" and self.peek().value in ("=", "!=", "<", "<=", ">", ">="):
            op = self.tokens[self.pos].value
            self.pos += 1
            return BinOp(op, left, self.parse_add())
        return left

    def parse_add(self) -> Expr:
        left = self.parse_mul()
        while self.peek().kind in ("PLUS", "MINUS") or (self.peek().kind == "OP" and self.peek().value == "||"):
            op = self.tokens[self.pos].value
            self.pos += 1
            left = BinOp(op, left, self.parse_mul())
        return left

    def parse_mul(self) -> Expr:
        left = self.parse_unary()
        while self.peek().kind in ("STAR", "SLASH", "PERCENT"):
            op = self.tokens[self.pos].value
            self.pos += 1
            left = BinOp(op, left, self.parse_unary())
        return left

    def parse_unary(self) -> Expr:
        if self.peek().kind == "MINUS":
            self.pos += 1
            return UnaryOp("-", self.parse_unary())
        if self.peek().kind == "PLUS":
            self.pos += 1
            return self.parse_unary()
        return self.parse_primary()

    def parse_primary(self) -> Expr:
        t = self.peek()
        if t.kind == "INT":
            self.pos += 1
            return Literal(int(t.value))
        if t.kind == "FLOAT":
            self.pos += 1
            return Literal(float(t.value))
        if t.kind == "STRING":
            self.pos += 1
            return Literal(t.value)
        if t.kind == "KW" and t.value == "NULL":
            self.pos += 1
            return Literal(None)
        if t.kind == "KW" and t.value == "TRUE":
            self.pos += 1
            return Literal(True)
        if t.kind == "KW" and t.value == "FALSE":
            self.pos += 1
            return Literal(False)
        if t.kind == "KW" and t.value == "CASE":
            return self.parse_case()
        if t.kind == "LPAREN":
            self.pos += 1
            e = self.parse_expr()
            self.expect("RPAREN")
            return e
        if t.kind == "IDENT":
            name = t.value
            self.pos += 1
            if self.peek().kind == "LPAREN":
                self.pos += 1
                if self.peek().kind == "STAR":
                    self.pos += 1
                    self.expect("RPAREN")
                    return FuncCall(name.upper(), (), star=True)
                distinct = self.match_kw("DISTINCT")
                args: list[Expr] = []
                if self.peek().kind != "RPAREN":
                    while True:
                        args.append(self.parse_expr())
                        if self.peek().kind == "COMMA":
                            self.pos += 1
                        else:
                            break
                self.expect("RPAREN")
                return FuncCall(name.upper(), tuple(args), distinct=distinct)
            if self.peek().kind == "DOT":
                self.pos += 1
                col = self.expect("IDENT").value
                return ColumnRef(name=col, table=name)
            return ColumnRef(name=name)
        raise SQLError(f"Unexpected token in expression: {t.kind}({t.value!r}) at {t.pos}")

    def parse_case(self) -> CaseExpr:
        self.expect_kw("CASE")
        whens = []
        while self.match_kw("WHEN"):
            cond = self.parse_expr()
            self.expect_kw("THEN")
            res = self.parse_expr()
            whens.append((cond, res))
        else_expr = self.parse_expr() if self.match_kw("ELSE") else None
        self.expect_kw("END")
        return CaseExpr(tuple(whens), else_expr)


def parse_sql(sql: str):
    return _Parser(tokenize(sql)).parse_stmt()
''',
    "minisql/expr.py": r'''from __future__ import annotations
import re
from typing import Any
from .ast_nodes import (
    BetweenExpr,
    BinOp,
    CaseExpr,
    ColumnRef,
    Expr,
    FuncCall,
    InExpr,
    IsNull,
    LikeExpr,
    Literal,
    UnaryOp,
)
from .lexer import SQLError

AGG_FUNCS = {"COUNT", "SUM", "AVG", "MIN", "MAX"}


def sql_and(a: Any, b: Any) -> bool | None:
    """SQL 3-valued AND: FALSE AND NULL -> FALSE; TRUE AND NULL -> NULL."""
    ba = None if a is None else bool(a)
    bb = None if b is None else bool(b)
    if ba is False or bb is False:
        return False
    if ba is None or bb is None:
        return None
    return True


def sql_or(a: Any, b: Any) -> bool | None:
    """SQL 3-valued OR: TRUE OR NULL -> TRUE; FALSE OR NULL -> NULL."""
    ba = None if a is None else bool(a)
    bb = None if b is None else bool(b)
    if ba is True or bb is True:
        return True
    if ba is None or bb is None:
        return None
    return False


def sql_not(a: Any) -> bool | None:
    """SQL 3-valued NOT: NOT NULL -> NULL."""
    if a is None:
        return None
    return not bool(a)


def sql_truthy(v: Any) -> bool:
    return v is True


def contains_aggregate(expr: Expr) -> bool:
    if isinstance(expr, FuncCall):
        if expr.name in AGG_FUNCS:
            return True
        return any(contains_aggregate(a) for a in expr.args)
    if isinstance(expr, BinOp):
        return contains_aggregate(expr.left) or contains_aggregate(expr.right)
    if isinstance(expr, UnaryOp):
        return contains_aggregate(expr.operand)
    if isinstance(expr, IsNull):
        return contains_aggregate(expr.expr)
    if isinstance(expr, BetweenExpr):
        return contains_aggregate(expr.expr) or contains_aggregate(expr.low) or contains_aggregate(expr.high)
    if isinstance(expr, InExpr):
        return contains_aggregate(expr.expr) or any(contains_aggregate(x) for x in expr.items)
    if isinstance(expr, LikeExpr):
        return contains_aggregate(expr.expr) or contains_aggregate(expr.pattern)
    if isinstance(expr, CaseExpr):
        return any(contains_aggregate(c) or contains_aggregate(v) for c, v in expr.whens) or (
            expr.else_expr is not None and contains_aggregate(expr.else_expr)
        )
    return False


def _like_match(text: str, pattern: str) -> bool:
    parts = []
    for ch in pattern:
        if ch == "%":
            parts.append(".*")
        elif ch == "_":
            parts.append(".")
        else:
            parts.append(re.escape(ch))
    return re.fullmatch("".join(parts), text, flags=re.DOTALL) is not None


def _lookup_column(row: dict[str, Any], col: ColumnRef) -> Any:
    if col.table is not None:
        qkey = f"{col.table}.{col.name}"
        if qkey in row:
            return row[qkey]
        raise SQLError(f"Unknown column: {qkey}")
    if col.name in row:
        return row[col.name]
    matches = [v for k, v in row.items() if k.endswith(f".{col.name}")]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise SQLError(f"Ambiguous column reference: {col.name}")
    raise SQLError(f"Unknown column: {col.name}")


def eval_expr(
    expr: Expr,
    row: dict[str, Any],
    *,
    group_rows: list[dict[str, Any]] | None = None,
) -> Any:
    if isinstance(expr, Literal):
        return expr.value
    if isinstance(expr, ColumnRef):
        return _lookup_column(row, expr)
    if isinstance(expr, UnaryOp):
        v = eval_expr(expr.operand, row, group_rows=group_rows)
        if expr.op == "NOT":
            return sql_not(v)
        if expr.op == "-":
            return None if v is None else -v
        raise SQLError(f"Unknown unary op: {expr.op}")
    if isinstance(expr, IsNull):
        v = eval_expr(expr.expr, row, group_rows=group_rows)
        return (v is not None) if expr.negated else (v is None)
    if isinstance(expr, BinOp):
        op = expr.op
        if op == "AND":
            return sql_and(
                eval_expr(expr.left, row, group_rows=group_rows),
                eval_expr(expr.right, row, group_rows=group_rows),
            )
        if op == "OR":
            return sql_or(
                eval_expr(expr.left, row, group_rows=group_rows),
                eval_expr(expr.right, row, group_rows=group_rows),
            )
        lv = eval_expr(expr.left, row, group_rows=group_rows)
        rv = eval_expr(expr.right, row, group_rows=group_rows)
        if lv is None or rv is None:
            return None
        if op == "=":
            return lv == rv
        if op == "!=":
            return lv != rv
        if op == "<":
            return lv < rv
        if op == "<=":
            return lv <= rv
        if op == ">":
            return lv > rv
        if op == ">=":
            return lv >= rv
        if op == "+":
            return lv + rv
        if op == "-":
            return lv - rv
        if op == "*":
            return lv * rv
        if op == "/":
            if rv == 0:
                raise SQLError("Division by zero")
            return lv / rv
        if op == "%":
            if rv == 0:
                raise SQLError("Modulo by zero")
            return lv % rv
        if op == "||":
            return f"{lv}{rv}"
        raise SQLError(f"Unknown binary op: {op}")
    if isinstance(expr, BetweenExpr):
        v = eval_expr(expr.expr, row, group_rows=group_rows)
        lo = eval_expr(expr.low, row, group_rows=group_rows)
        hi = eval_expr(expr.high, row, group_rows=group_rows)
        ge = None if (v is None or lo is None) else (v >= lo)
        le = None if (v is None or hi is None) else (v <= hi)
        res = sql_and(ge, le)
        return sql_not(res) if expr.negated else res
    if isinstance(expr, InExpr):
        v = eval_expr(expr.expr, row, group_rows=group_rows)
        if v is None:
            return None
        saw_null = False
        for item in expr.items:
            iv = eval_expr(item, row, group_rows=group_rows)
            if iv is None:
                saw_null = True
            elif v == iv:
                return False if expr.negated else True
        if saw_null:
            return None
        return True if expr.negated else False
    if isinstance(expr, LikeExpr):
        v = eval_expr(expr.expr, row, group_rows=group_rows)
        p = eval_expr(expr.pattern, row, group_rows=group_rows)
        if v is None or p is None:
            return None
        matched = _like_match(str(v), str(p))
        return (not matched) if expr.negated else matched
    if isinstance(expr, CaseExpr):
        for cond, res in expr.whens:
            if sql_truthy(eval_expr(cond, row, group_rows=group_rows)):
                return eval_expr(res, row, group_rows=group_rows)
        if expr.else_expr is not None:
            return eval_expr(expr.else_expr, row, group_rows=group_rows)
        return None
    if isinstance(expr, FuncCall):
        return _eval_func(expr, row, group_rows=group_rows)
    raise SQLError(f"Unsupported expression node: {expr!r}")


def _eval_func(
    fn: FuncCall,
    row: dict[str, Any],
    *,
    group_rows: list[dict[str, Any]] | None,
) -> Any:
    name = fn.name
    if name in AGG_FUNCS:
        if group_rows is None:
            raise SQLError(f"Aggregate function {name} requires grouping context")
        if name == "COUNT" and fn.star:
            return len(group_rows)
        if len(fn.args) != 1:
            raise SQLError(f"Aggregate {name} expects 1 argument")
        vals = [eval_expr(fn.args[0], r) for r in group_rows]
        non_null = [v for v in vals if v is not None]
        if fn.distinct:
            dedup: list[Any] = []
            seen: set[Any] = set()
            for v in non_null:
                if v not in seen:
                    seen.add(v)
                    dedup.append(v)
            non_null = dedup
        if name == "COUNT":
            return len(non_null)
        if not non_null:
            return None
        if name == "SUM":
            return sum(non_null)
        if name == "AVG":
            return sum(non_null) / len(non_null)
        if name == "MIN":
            return min(non_null)
        if name == "MAX":
            return max(non_null)

    eval_args = [eval_expr(a, row, group_rows=group_rows) for a in fn.args]
    if name == "COALESCE":
        for v in eval_args:
            if v is not None:
                return v
        return None
    if name == "LOWER":
        return None if eval_args[0] is None else str(eval_args[0]).lower()
    if name == "UPPER":
        return None if eval_args[0] is None else str(eval_args[0]).upper()
    if name == "LENGTH":
        return None if eval_args[0] is None else len(str(eval_args[0]))
    if name == "ABS":
        return None if eval_args[0] is None else abs(eval_args[0])
    if name == "ROUND":
        if eval_args[0] is None:
            return None
        ndigits = int(eval_args[1]) if len(eval_args) > 1 else 0
        return round(float(eval_args[0]), ndigits)
    raise SQLError(f"Unknown function: {name}")
''',
    "minisql/executor.py": r'''from __future__ import annotations
from functools import cmp_to_key
from typing import Any
from .ast_nodes import (
    ColumnRef,
    DeleteStmt,
    Expr,
    FuncCall,
    InsertStmt,
    OrderItem,
    SelectItem,
    SelectStmt,
    UpdateStmt,
)
from .expr import contains_aggregate, eval_expr, sql_truthy
from .lexer import SQLError
from .parser import parse_sql


class Table:
    def __init__(self, name: str, columns: list[str], rows: list[dict[str, Any]] | None = None) -> None:
        self.name = name
        self.columns = list(columns)
        self.rows: list[dict[str, Any]] = []
        for r in rows or []:
            self.rows.append({c: r.get(c) for c in self.columns})


class Database:
    """In-memory relational SQL engine supporting JOINs, GROUP BY, HAVING, 3-valued NULLs, and DML."""

    def __init__(self) -> None:
        self.tables: dict[str, Table] = {}

    def create_table(self, name: str, columns: list[str], rows: list[dict[str, Any]] | None = None) -> Table:
        tbl = Table(name, columns, rows)
        self.tables[name] = tbl
        return tbl

    def execute(self, sql: str) -> Any:
        stmt = parse_sql(sql)
        if isinstance(stmt, SelectStmt):
            return self._exec_select(stmt)
        if isinstance(stmt, InsertStmt):
            return self._exec_insert(stmt)
        if isinstance(stmt, UpdateStmt):
            return self._exec_update(stmt)
        if isinstance(stmt, DeleteStmt):
            return self._exec_delete(stmt)
        raise SQLError(f"Unsupported statement: {stmt!r}")

    def _get_table(self, name: str) -> Table:
        if name not in self.tables:
            raise SQLError(f"Unknown table: {name}")
        return self.tables[name]

    def _qualify_row(self, alias: str, cols: list[str], row: dict[str, Any] | None) -> dict[str, Any]:
        return {f"{alias}.{c}": (None if row is None else row.get(c)) for c in cols}

    def _exec_insert(self, stmt: InsertStmt) -> int:
        tbl = self._get_table(stmt.table)
        cols = list(stmt.columns) if stmt.columns is not None else list(tbl.columns)
        for c in cols:
            if c not in tbl.columns:
                raise SQLError(f"Unknown column {c!r} in table {tbl.name!r}")
        for val_exprs in stmt.rows:
            if len(val_exprs) != len(cols):
                raise SQLError("INSERT value count does not match column count")
            row = {c: None for c in tbl.columns}
            for c, e in zip(cols, val_exprs, strict=True):
                row[c] = eval_expr(e, {})
            tbl.rows.append(row)
        return len(stmt.rows)

    def _exec_update(self, stmt: UpdateStmt) -> int:
        tbl = self._get_table(stmt.table)
        updated = 0
        for r in tbl.rows:
            if stmt.where is None or sql_truthy(eval_expr(stmt.where, r)):
                new_vals = {col: eval_expr(expr, r) for col, expr in stmt.assignments}
                for col, val in new_vals.items():
                    if col not in tbl.columns:
                        raise SQLError(f"Unknown column {col!r} in table {tbl.name!r}")
                    r[col] = val
                updated += 1
        return updated

    def _exec_delete(self, stmt: DeleteStmt) -> int:
        tbl = self._get_table(stmt.table)
        kept = []
        deleted = 0
        for r in tbl.rows:
            if stmt.where is None or sql_truthy(eval_expr(stmt.where, r)):
                deleted += 1
            else:
                kept.append(r)
        tbl.rows = kept
        return deleted

    def _item_label(self, item: SelectItem, idx: int) -> str:
        if item.alias:
            return item.alias
        if isinstance(item.expr, ColumnRef):
            return item.expr.name
        if isinstance(item.expr, FuncCall):
            return item.expr.name.lower()
        return f"col_{idx}"

    def _exec_select(self, stmt: SelectStmt) -> list[dict[str, Any]]:
        base_tbl = self._get_table(stmt.from_table)
        base_alias = stmt.from_alias or base_tbl.name
        schema_order: list[tuple[str, list[str]]] = [(base_alias, list(base_tbl.columns))]
        working: list[dict[str, Any]] = [self._qualify_row(base_alias, base_tbl.columns, r) for r in base_tbl.rows]

        # Execute JOINs in sequence
        for j in stmt.joins:
            rtbl = self._get_table(j.table)
            ralias = j.alias or rtbl.name
            right_rows = [self._qualify_row(ralias, rtbl.columns, r) for r in rtbl.rows]
            null_right = self._qualify_row(ralias, rtbl.columns, None)
            null_left: dict[str, Any] = {}
            for a, cols in schema_order:
                for c in cols:
                    null_left[f"{a}.{c}"] = None

            next_working: list[dict[str, Any]] = []
            if j.join_type == "CROSS":
                for lr in working:
                    for rr in right_rows:
                        next_working.append({**lr, **rr})
            elif j.join_type == "INNER":
                assert j.on_expr is not None
                for lr in working:
                    for rr in right_rows:
                        comb = {**lr, **rr}
                        if sql_truthy(eval_expr(j.on_expr, comb)):
                            next_working.append(comb)
            elif j.join_type == "LEFT":
                assert j.on_expr is not None
                for lr in working:
                    matched = False
                    for rr in right_rows:
                        comb = {**lr, **rr}
                        if sql_truthy(eval_expr(j.on_expr, comb)):
                            next_working.append(comb)
                            matched = True
                    if not matched:
                        next_working.append({**lr, **null_right})
            elif j.join_type == "RIGHT":
                assert j.on_expr is not None
                for rr in right_rows:
                    matched = False
                    for lr in working:
                        comb = {**lr, **rr}
                        if sql_truthy(eval_expr(j.on_expr, comb)):
                            next_working.append(comb)
                            matched = True
                    if not matched:
                        next_working.append({**null_left, **rr})
            schema_order.append((ralias, list(rtbl.columns)))
            working = next_working

        # WHERE filtering (strict 3-valued truthiness: only True passes, NULL/False excluded)
        if stmt.where is not None:
            working = [r for r in working if sql_truthy(eval_expr(stmt.where, r))]

        # Grouping / Aggregation
        has_agg = bool(stmt.group_by) or stmt.having is not None or any(
            it.expr is not None and contains_aggregate(it.expr) for it in stmt.items
        )

        projected_pairs: list[tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]] | None]] = []
        if has_agg:
            groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
            if stmt.group_by:
                for r in working:
                    key = tuple(eval_expr(g, r) for g in stmt.group_by)
                    groups.setdefault(key, []).append(r)
            else:
                # Aggregate query with no GROUP BY over empty input returns 1 row (e.g. COUNT(*)=0)!
                groups[()] = list(working)

            for _gkey, grows in groups.items():
                rep = grows[0] if grows else {}
                if stmt.having is not None and not sql_truthy(eval_expr(stmt.having, rep, group_rows=grows)):
                    continue
                proj = self._project_row(stmt.items, schema_order, rep, group_rows=grows)
                projected_pairs.append((proj, {**rep, **proj}, grows))
        else:
            for r in working:
                proj = self._project_row(stmt.items, schema_order, r, group_rows=None)
                projected_pairs.append((proj, {**r, **proj}, None))

        # DISTINCT
        if stmt.distinct:
            seen_rows: set[tuple[tuple[str, Any], ...]] = set()
            deduped = []
            for proj, ctx, grows in projected_pairs:
                sig = tuple(proj.items())
                if sig not in seen_rows:
                    seen_rows.add(sig)
                    deduped.append((proj, ctx, grows))
            projected_pairs = deduped

        # ORDER BY with NULLS FIRST / NULLS LAST (default: NULLS LAST for ASC, NULLS FIRST for DESC or configurable)
        if stmt.order_by:
            projected_pairs = self._sort_rows(projected_pairs, stmt.order_by)

        out = [p for p, _, _ in projected_pairs]
        if stmt.offset:
            out = out[stmt.offset :]
        if stmt.limit is not None:
            out = out[: stmt.limit]
        return out

    def _project_row(
        self,
        items: tuple[SelectItem, ...],
        schema_order: list[tuple[str, list[str]]],
        row: dict[str, Any],
        *,
        group_rows: list[dict[str, Any]] | None,
    ) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for idx, item in enumerate(items):
            if item.expr is None:
                for alias, cols in schema_order:
                    if item.table_star is not None and alias != item.table_star:
                        continue
                    for c in cols:
                        key = c if c not in out else f"{alias}.{c}"
                        out[key] = row.get(f"{alias}.{c}")
            else:
                label = self._item_label(item, idx)
                out[label] = eval_expr(item.expr, row, group_rows=group_rows)
        return out

    def _sort_rows(
        self,
        pairs: list[tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]] | None]],
        order_by: tuple[OrderItem, ...],
    ) -> list[tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]] | None]]:
        keyed = [
            (
                [eval_expr(oi.expr, ctx, group_rows=grows) for oi in order_by],
                idx,
                pair,
            )
            for idx, pair in enumerate(pairs)
            for _proj, ctx, grows in [pair]
        ]

        def cmp_items(a: tuple[list[Any], int, Any], b: tuple[list[Any], int, Any]) -> int:
            va_list, ia, _ = a
            vb_list, ib, _ = b
            for oi, va, vb in zip(order_by, va_list, vb_list, strict=True):
                if va is None and vb is None:
                    continue
                if va is None or vb is None:
                    # Default: NULLS LAST for ASC, NULLS LAST for DESC unless explicitly NULLS FIRST
                    nf = oi.nulls_first if oi.nulls_first is not None else False
                    if va is None:
                        return -1 if nf else 1
                    return 1 if nf else -1
                if va != vb:
                    c = -1 if va < vb else 1
                    return -c if oi.desc else c
            return -1 if ia < ib else (1 if ia > ib else 0)

        keyed.sort(key=cmp_to_key(cmp_items))
        return [pair for _, _, pair in keyed]
''',
    "tests/test_smoke.py": r'''from minisql import Database


def test_smoke_basic_select_where():
    db = Database()
    db.create_table("users", ["id", "name", "age"], [
        {"id": 1, "name": "Alice", "age": 30},
        {"id": 2, "name": "Bob", "age": 20},
    ])
    rows = db.execute("SELECT name FROM users WHERE age > 25")
    assert rows == [{"name": "Alice"}]
''',
}

_HIDDEN_TESTS: dict[str, str] = {
    "tests/test_hidden.py": r'''import pytest
from minisql import Database, SQLError


def _sample_db() -> Database:
    db = Database()
    db.create_table("depts", ["id", "name"], [
        {"id": 1, "name": "eng"},
        {"id": 2, "name": "hr"},
        {"id": 3, "name": "legal"},
    ])
    db.create_table("emps", ["id", "name", "dept_id", "salary", "bonus"], [
        {"id": 1, "name": "Alice", "dept_id": 1, "salary": 100, "bonus": 10},
        {"id": 2, "name": "Bob", "dept_id": 1, "salary": 200, "bonus": None},
        {"id": 3, "name": "Cara", "dept_id": 2, "salary": 100, "bonus": 20},
        {"id": 4, "name": "Dan", "dept_id": None, "salary": 80, "bonus": None},
    ])
    return db


def test_three_valued_null_logic():
    db = _sample_db()
    # NULL = NULL is UNKNOWN (falsy in WHERE); FALSE OR TRUE -> TRUE; NULL AND FALSE -> FALSE; NOT NULL -> UNKNOWN!
    r1 = db.execute("SELECT name FROM emps WHERE bonus = NULL")
    assert r1 == []
    r2 = db.execute("SELECT name FROM emps WHERE NOT (bonus = 10)")
    assert [r["name"] for r in r2] == ["Cara"]
    r3 = db.execute("SELECT name FROM emps WHERE (bonus = 10) OR salary = 200")
    assert [r["name"] for r in r3] == ["Alice", "Bob"]
    r4 = db.execute("SELECT name FROM emps WHERE NOT ((bonus = 10) AND salary = 999)")
    assert len(r4) == 4  # NULL AND FALSE == FALSE, NOT FALSE == TRUE!


def test_left_right_inner_cross_joins():
    db = _sample_db()
    lj = db.execute(
        "SELECT e.name AS ename, d.name AS dname FROM emps e LEFT JOIN depts d ON e.dept_id = d.id ORDER BY e.id"
    )
    assert lj == [
        {"ename": "Alice", "dname": "eng"},
        {"ename": "Bob", "dname": "eng"},
        {"ename": "Cara", "dname": "hr"},
        {"ename": "Dan", "dname": None},
    ]
    rj = db.execute(
        "SELECT e.name AS ename, d.name AS dname FROM emps e RIGHT JOIN depts d ON e.dept_id = d.id ORDER BY d.id, e.id"
    )
    assert rj[-1] == {"ename": None, "dname": "legal"}
    assert len(rj) == 4


def test_groupby_having_count_distinct_and_empty_agg():
    db = _sample_db()
    res = db.execute(
        "SELECT dept_id, COUNT(*) AS cnt, COUNT(bonus) AS bcnt, COUNT(DISTINCT salary) AS dsal, SUM(salary) AS tot "
        "FROM emps GROUP BY dept_id HAVING COUNT(*) >= 1 AND SUM(salary) >= 100 ORDER BY tot DESC"
    )
    assert res == [
        {"dept_id": 1, "cnt": 2, "bcnt": 1, "dsal": 2, "tot": 300},
        {"dept_id": 2, "cnt": 1, "bcnt": 1, "dsal": 1, "tot": 100},
    ]
    # Aggregate over empty filtered set returns 1 row with COUNT(*)=0, SUM=None!
    empty_agg = db.execute("SELECT COUNT(*) AS c, SUM(salary) AS s FROM emps WHERE salary > 9999")
    assert empty_agg == [{"c": 0, "s": None}]
    # Aggregate nested inside BinOp without GROUP BY + NULL group key preserved
    expr_agg = db.execute("SELECT SUM(salary) + 5 AS s FROM emps")
    assert expr_agg == [{"s": 485}]
    null_grp = db.execute("SELECT dept_id, COUNT(*) AS c FROM emps GROUP BY dept_id")
    assert any(r["dept_id"] is None and r["c"] == 1 for r in null_grp)


def test_in_not_in_between_like_with_nulls():
    db = _sample_db()
    # NOT IN with NULL in list MUST evaluate to UNKNOWN (never True!)
    assert db.execute("SELECT name FROM emps WHERE id NOT IN (1, NULL)") == []
    assert [r["name"] for r in db.execute("SELECT name FROM emps WHERE id IN (1, NULL)")] == ["Alice"]
    assert [r["name"] for r in db.execute("SELECT name FROM emps WHERE salary BETWEEN 90 AND 150 ORDER BY id")] == ["Alice", "Cara"]
    assert [r["name"] for r in db.execute("SELECT name FROM emps WHERE name LIKE '_a%' ORDER BY id")] == ["Cara", "Dan"]


def test_case_when_coalesce_concat_and_order_nulls():
    db = _sample_db()
    r = db.execute(
        "SELECT name, CASE WHEN bonus IS NULL THEN 'none' WHEN bonus >= 15 THEN 'hi' ELSE 'lo' END AS tier, "
        "COALESCE(bonus, 0) + salary AS comp FROM emps ORDER BY bonus ASC NULLS FIRST, id ASC"
    )
    assert [x["name"] for x in r] == ["Bob", "Dan", "Alice", "Cara"]
    assert r[0]["tier"] == "none" and r[0]["comp"] == 200
    assert r[2]["tier"] == "lo" and r[3]["tier"] == "hi"

    r_last = db.execute("SELECT name FROM emps ORDER BY bonus DESC NULLS LAST, id ASC")
    assert [x["name"] for x in r_last] == ["Cara", "Alice", "Bob", "Dan"]


def test_distinct_limit_offset_and_escaped_strings():
    db = _sample_db()
    res = db.execute("SELECT DISTINCT salary FROM emps ORDER BY salary ASC LIMIT 2 OFFSET 1")
    assert res == [{"salary": 100}, {"salary": 200}]
    db.execute("INSERT INTO depts (id, name) VALUES (4, 'R''n''D')")
    assert db.execute("SELECT name FROM depts WHERE id = 4") == [{"name": "R'n'D"}]


def test_update_delete_and_ambiguous_col():
    db = _sample_db()
    cnt = db.execute("UPDATE emps SET salary = salary + 50 WHERE bonus IS NOT NULL")
    assert cnt == 2
    assert db.execute("SELECT salary FROM emps WHERE id = 1") == [{"salary": 150}]
    dcnt = db.execute("DELETE FROM emps WHERE dept_id IS NULL")
    assert dcnt == 1 and len(db.tables["emps"].rows) == 3
    with pytest.raises(SQLError):
        db.execute("SELECT name FROM emps e INNER JOIN depts d ON e.dept_id = d.id")
''',
}

REPO_SQL_ENGINE = HardRepoBlueprint(
    repo_id="sql_engine",
    split="train",
    summary="Relational SQL engine with lexer, parser, 3-valued NULL logic, INNER/LEFT/RIGHT/CROSS JOINs, GROUP BY, HAVING, CASE, and DML",
    files=_FILES,
    hidden_tests=_HIDDEN_TESTS,
    tasks=(
        HardTaskSpec(
            task_id="sql_01_three_valued_and_or_not",
            kind="compound_bug",
            category="null_logic",
            title="Boolean predicates with NULL values violate SQL three-valued logic",
            description=(
                "Queries filtering rows containing NULL columns return wrong rows under compound boolean expressions:\n"
                "1. `NOT (NULL = 10)` evaluates to `True` instead of `UNKNOWN` (excluding the row in `WHERE`).\n"
                "2. `(NULL = 10) AND FALSE` evaluates to `UNKNOWN` instead of `FALSE` (so `NOT (NULL AND FALSE)` "
                "fails to return `True`).\n"
                "3. `(NULL = 10) OR TRUE` returns `UNKNOWN` instead of `TRUE`.\n\n"
                "Fix SQL three-valued logic for `AND`, `OR`, `NOT`, and `=` comparisons across `minisql/expr.py`."
            ),
            mutations=(
                ("minisql/expr.py", "def sql_and(a: Any, b: Any) -> bool | None:\n    \"\"\"SQL 3-valued AND: FALSE AND NULL -> FALSE; TRUE AND NULL -> NULL.\"\"\"\n    ba = None if a is None else bool(a)\n    bb = None if b is None else bool(b)\n    if ba is False or bb is False:\n        return False\n    if ba is None or bb is None:\n        return None\n    return True", "def sql_and(a: Any, b: Any) -> bool | None:\n    if a is None or b is None:\n        return None\n    return bool(a) and bool(b)"),
                ("minisql/expr.py", "def sql_or(a: Any, b: Any) -> bool | None:\n    \"\"\"SQL 3-valued OR: TRUE OR NULL -> TRUE; FALSE OR NULL -> NULL.\"\"\"\n    ba = None if a is None else bool(a)\n    bb = None if b is None else bool(b)\n    if ba is True or bb is True:\n        return True\n    if ba is None or bb is None:\n        return None\n    return False", "def sql_or(a: Any, b: Any) -> bool | None:\n    if a is None or b is None:\n        return None\n    return bool(a) or bool(b)"),
                ("minisql/expr.py", "def sql_not(a: Any) -> bool | None:\n    \"\"\"SQL 3-valued NOT: NOT NULL -> NULL.\"\"\"\n    if a is None:\n        return None\n    return not bool(a)", "def sql_not(a: Any) -> bool | None:\n    return not bool(a)"),
            ),
        ),
        HardTaskSpec(
            task_id="sql_02_left_right_join_null_padding",
            kind="compound_bug",
            category="joins",
            title="LEFT JOIN drops unmatched rows and RIGHT JOIN omits unmatched right rows / NULL padding",
            description=(
                "Outer joins are behaving inconsistently:\n"
                "1. `LEFT JOIN` drops left rows with NULL or unmatched join keys instead of emitting them padded with NULL right columns.\n"
                "2. `RIGHT JOIN` fails to emit unmatched right rows padded with NULL left columns.\n"
                "3. Qualified column selection after outer joins misses NULL-padded columns.\n\n"
                "Fix outer join execution in `minisql/executor.py`."
            ),
            mutations=(
                ("minisql/executor.py", "                    if not matched:\n                        next_working.append({**lr, **null_right})", "                    pass"),
                ("minisql/executor.py", "                    if not matched:\n                        next_working.append({**null_left, **rr})", "                    pass"),
            ),
        ),
        HardTaskSpec(
            task_id="sql_03_having_and_empty_aggregate",
            kind="compound_bug",
            category="aggregation",
            title="HAVING filter is ignored and aggregate queries over empty sets return 0 rows instead of 1",
            description=(
                "Aggregate query execution has two bugs:\n"
                "1. `HAVING` predicates (e.g. `HAVING SUM(salary) >= 100`) are parsed but never applied to filter groups.\n"
                "2. When `SELECT COUNT(*) AS c, SUM(salary) AS s FROM emps WHERE salary > 9999` matches 0 input rows "
                "(with no `GROUP BY`), it returns `[]` instead of the SQL-standard single row `[{'c': 0, 's': None}]`.\n\n"
                "Fix group filtering and ungrouped empty-input aggregation in `minisql/executor.py`."
            ),
            mutations=(
                ("minisql/executor.py", "            else:\n                # Aggregate query with no GROUP BY over empty input returns 1 row (e.g. COUNT(*)=0)!\n                groups[()] = list(working)", "            elif working:\n                groups[()] = list(working)"),
                ("minisql/executor.py", "                if stmt.having is not None and not sql_truthy(eval_expr(stmt.having, rep, group_rows=grows)):\n                    continue", "                pass"),
            ),
        ),
        HardTaskSpec(
            task_id="sql_04_count_distinct_and_null_skip",
            kind="compound_bug",
            category="aggregation",
            title="COUNT(col) counts NULL values and COUNT(DISTINCT col) ignores DISTINCT modifier",
            description=(
                "Aggregate function evaluation in `minisql/expr.py` and `minisql/parser.py` has two defects:\n"
                "1. `COUNT(col)` counts rows where `col` is `NULL` instead of counting only non-NULL values (whereas `COUNT(*)` counts all rows).\n"
                "2. `COUNT(DISTINCT col)` fails to deduplicate repeated values before counting.\n\n"
                "Fix aggregate parsing and evaluation across `parser.py` and `expr.py`."
            ),
            mutations=(
                ("minisql/expr.py", "        if fn.distinct:\n            dedup: list[Any] = []\n            seen: set[Any] = set()\n            for v in non_null:\n                if v not in seen:\n                    seen.add(v)\n                    dedup.append(v)\n            non_null = dedup\n        if name == \"COUNT\":\n            return len(non_null)", "        if name == \"COUNT\":\n            return len(vals)"),
            ),
        ),
        HardTaskSpec(
            task_id="sql_05_not_in_with_null_semantics",
            kind="compound_bug",
            category="null_logic",
            title="IN and NOT IN expressions mishandle NULL items and BETWEEN ignores negation",
            description=(
                "Two SQL predicate semantics bugs:\n"
                "1. Per SQL three-valued logic, `x NOT IN (1, NULL)` MUST return `NULL` (UNKNOWN, so filtered out by WHERE) "
                "when `x != 1`, NOT `True`, while `1 IN (1, NULL)` MUST still return `True`.\n"
                "2. `BETWEEN` and `NOT BETWEEN` fail to propagate NULL bounds properly under 3-valued logic.\n\n"
                "Fix `InExpr` and `BetweenExpr` evaluation in `minisql/expr.py`."
            ),
            mutations=(
                ("minisql/expr.py", "        saw_null = False\n        for item in expr.items:\n            iv = eval_expr(item, row, group_rows=group_rows)\n            if iv is None:\n                saw_null = True\n            elif v == iv:\n                return False if expr.negated else True\n        if saw_null:\n            return None\n        return True if expr.negated else False", "        vals = [eval_expr(item, row, group_rows=group_rows) for item in expr.items]\n        matched = v in vals\n        return (not matched) if expr.negated else matched"),
                ("minisql/expr.py", "        ge = None if (v is None or lo is None) else (v >= lo)\n        le = None if (v is None or hi is None) else (v <= hi)\n        res = sql_and(ge, le)\n        return sql_not(res) if expr.negated else res", "        if v is None or lo is None or hi is None:\n            return False\n        res = lo <= v <= hi\n        return (not res) if expr.negated else res"),
            ),
        ),
        HardTaskSpec(
            task_id="sql_06_order_by_nulls_first_last",
            kind="feature_impl",
            category="sorting",
            title="Implement ORDER BY with NULLS FIRST / NULLS LAST and multi-column mixed ASC/DESC",
            description=(
                "Implement full multi-column `ORDER BY` with optional `NULLS FIRST` / `NULLS LAST` across "
                "`minisql/parser.py` and `minisql/executor.py`:\n"
                "1. Parse optional `NULLS FIRST` or `NULLS LAST` after `ASC`/`DESC` on each `ORDER BY` item.\n"
                "2. Sort stably across multiple keys with independent `ASC`/`DESC` directions and NULL placement "
                "(defaulting to `NULLS LAST` when unspecified), without raising `TypeError` when comparing `None` with numbers/strings."
            ),
            mutations=(
                ("minisql/parser.py", "                nf: bool | None = None\n                if self.match_kw(\"NULLS\"):\n                    if self.match_kw(\"FIRST\"):\n                        nf = True\n                    elif self.match_kw(\"LAST\"):\n                        nf = False\n                    else:\n                        raise SQLError(\"Expected FIRST or LAST after NULLS\")", "                nf: bool | None = None"),
                ("minisql/executor.py", "                if va is None or vb is None:\n                    # Default: NULLS LAST for ASC, NULLS LAST for DESC unless explicitly NULLS FIRST\n                    nf = oi.nulls_first if oi.nulls_first is not None else False\n                    if va is None:\n                        return -1 if nf else 1\n                    return 1 if nf else -1", "                if va is None or vb is None:\n                    return 0"),
            ),
        ),
        HardTaskSpec(
            task_id="sql_07_case_when_and_coalesce",
            kind="feature_impl",
            category="expressions",
            title="Implement CASE WHEN ... THEN ... ELSE ... END and COALESCE/scalar functions",
            description=(
                "Implement searched `CASE WHEN cond THEN expr ... [ELSE expr] END` and `COALESCE(...)` across "
                "`minisql/parser.py` and `minisql/expr.py`:\n"
                "1. Parse `CASE WHEN ... THEN ... [ELSE ...] END` into `CaseExpr`.\n"
                "2. Evaluate `WHEN` branches in order using SQL truthiness (`sql_truthy`, so `NULL` conditions do NOT match), "
                "falling back to `ELSE` (or `None` if omitted).\n"
                "3. Implement `COALESCE(a, b, ...)` returning the first non-NULL argument (or `None` if all are NULL)."
            ),
            mutations=(
                ("minisql/parser.py", "    def parse_case(self) -> CaseExpr:\n        self.expect_kw(\"CASE\")\n        whens = []\n        while self.match_kw(\"WHEN\"):\n            cond = self.parse_expr()\n            self.expect_kw(\"THEN\")\n            res = self.parse_expr()\n            whens.append((cond, res))\n        else_expr = self.parse_expr() if self.match_kw(\"ELSE\") else None\n        self.expect_kw(\"END\")\n        return CaseExpr(tuple(whens), else_expr)", "    def parse_case(self) -> CaseExpr:\n        raise SQLError(\"CASE expression not implemented\")"),
                ("minisql/expr.py", "    if name == \"COALESCE\":\n        for v in eval_args:\n            if v is not None:\n                return v\n        return None", "    if name == \"COALESCE\":\n        return eval_args[0] if eval_args else None"),
            ),
        ),
        HardTaskSpec(
            task_id="sql_08_like_wildcards_and_escapes",
            kind="compound_bug",
            category="string_matching",
            title="LIKE pattern matching breaks on '_' single-char wildcard, regex metachars, and SQL escaped quotes",
            description=(
                "String lexing and `LIKE` queries have two bugs across `minisql/lexer.py` and `minisql/expr.py`:\n"
                "1. SQL doubled single-quotes inside string literals (e.g. `'R''n''D'`) terminate the string early instead "
                "of decoding to a literal apostrophe `'`.\n"
                "2. `LIKE` fails to treat `_` as matching a single character and does not anchor/escape regex metacharacters.\n\n"
                "Fix string literal unescaping in `lexer.py` and `_like_match` in `expr.py`."
            ),
            mutations=(
                ("minisql/lexer.py", "                if sql[i] == \"'\":\n                    if i + 1 < n and sql[i + 1] == \"'\":\n                        buf.append(\"'\")\n                        i += 2\n                    else:\n                        i += 1\n                        break", "                if sql[i] == \"'\":\n                    i += 1\n                    break"),
                ("minisql/expr.py", "def _like_match(text: str, pattern: str) -> bool:\n    parts = []\n    for ch in pattern:\n        if ch == \"%\":\n            parts.append(\".*\")\n        elif ch == \"_\":\n            parts.append(\".\")\n        else:\n            parts.append(re.escape(ch))\n    return re.fullmatch(\"\".join(parts), text, flags=re.DOTALL) is not None", "def _like_match(text: str, pattern: str) -> bool:\n    return pattern.replace(\"%\", \"\") in text"),
            ),
        ),
        HardTaskSpec(
            task_id="sql_09_distinct_limit_offset_order",
            kind="compound_bug",
            category="query_pipeline",
            title="DISTINCT, LIMIT, and OFFSET interact in wrong order when paginating sorted queries",
            description=(
                "Paginated queries like `SELECT DISTINCT salary FROM emps ORDER BY salary ASC LIMIT 2 OFFSET 1` return wrong rows:\n"
                "1. `DISTINCT` is skipped or applied after `LIMIT`/`OFFSET`.\n"
                "2. `LIMIT` is applied before `OFFSET` (leaving too few rows or empty result instead of slicing `[offset : offset + limit]`).\n\n"
                "Fix DISTINCT, ORDER BY, OFFSET, and LIMIT execution order in `minisql/executor.py`."
            ),
            mutations=(
                ("minisql/executor.py", "        if stmt.distinct:\n            seen_rows: set[tuple[tuple[str, Any], ...]] = set()\n            deduped = []\n            for proj, ctx, grows in projected_pairs:\n                sig = tuple(proj.items())\n                if sig not in seen_rows:\n                    seen_rows.add(sig)\n                    deduped.append((proj, ctx, grows))\n            projected_pairs = deduped", "        pass"),
                ("minisql/executor.py", "        if stmt.offset:\n            out = out[stmt.offset :]\n        if stmt.limit is not None:\n            out = out[: stmt.limit]", "        if stmt.limit is not None:\n            out = out[: stmt.limit]\n        if stmt.offset:\n            out = out[stmt.offset :]"),
            ),
        ),
        HardTaskSpec(
            task_id="sql_10_ambiguous_col_and_dml_update_delete",
            kind="compound_bug",
            category="dml_resolution",
            title="Joined queries allow ambiguous unqualified columns and UPDATE/DELETE mishandle WHERE predicates",
            description=(
                "Three issues across `minisql/expr.py` and `minisql/executor.py`:\n"
                "1. Selecting an unqualified column name present in multiple joined tables (e.g. `name` in both `emps` and `depts`) "
                "silently picks the first table instead of raising `SQLError`.\n"
                "2. `UPDATE ... SET ... WHERE ...` fails to return the exact updated row count or updates non-matching rows.\n"
                "3. `DELETE FROM ... WHERE ...` deletes rows where `WHERE` evaluates to NULL.\n\n"
                "Fix column ambiguity detection and DML execution."
            ),
            mutations=(
                ("minisql/expr.py", "    if len(matches) == 1:\n        return matches[0]\n    if len(matches) > 1:\n        raise SQLError(f\"Ambiguous column reference: {col.name}\")", "    if matches:\n        return matches[0]"),
                ("minisql/executor.py", "            if stmt.where is None or sql_truthy(eval_expr(stmt.where, r)):\n                deleted += 1\n            else:\n                kept.append(r)", "            if stmt.where is None or eval_expr(stmt.where, r) is not False:\n                deleted += 1\n            else:\n                kept.append(r)"),
            ),
        ),
        HardTaskSpec(
            task_id="sql_11_insert_column_subset_and_multirow",
            kind="feature_impl",
            category="dml_insert",
            title="Implement INSERT INTO with explicit column list, default NULLs, and multi-row VALUES",
            description=(
                "Implement full `INSERT INTO table [(col1, col2, ...)] VALUES (...), (...)` across `parser.py` and `executor.py`:\n"
                "1. Support optional column list (setting unspecified table columns to `None`), rejecting unknown column names "
                "or value/column length mismatches with `SQLError`.\n"
                "2. Support inserting multiple comma-separated value tuples in one statement and return the inserted row count."
            ),
            mutations=(
                ("minisql/executor.py", "    def _exec_insert(self, stmt: InsertStmt) -> int:\n        tbl = self._get_table(stmt.table)\n        cols = list(stmt.columns) if stmt.columns is not None else list(tbl.columns)\n        for c in cols:\n            if c not in tbl.columns:\n                raise SQLError(f\"Unknown column {c!r} in table {tbl.name!r}\")\n        for val_exprs in stmt.rows:\n            if len(val_exprs) != len(cols):\n                raise SQLError(\"INSERT value count does not match column count\")\n            row = {c: None for c in tbl.columns}\n            for c, e in zip(cols, val_exprs, strict=True):\n                row[c] = eval_expr(e, {})\n            tbl.rows.append(row)\n        return len(stmt.rows)", "    def _exec_insert(self, stmt: InsertStmt) -> int:\n        raise SQLError(\"INSERT not implemented\")"),
            ),
        ),
        HardTaskSpec(
            task_id="sql_12_update_atomic_rhs_eval",
            kind="feature_impl",
            category="dml_update",
            title="Implement UPDATE ... SET ... WHERE ... with snapshot RHS evaluation and column validation",
            description=(
                "Implement `Database._exec_update` in `minisql/executor.py`:\n"
                "1. For each row matching `stmt.where` (using `sql_truthy`; all rows if `where is None`), evaluate all "
                "assignment RHS expressions against the row's pre-update values, validate that every LHS column exists "
                "(raising `SQLError` if not), apply updates, and return the count of modified rows."
            ),
            mutations=(
                ("minisql/executor.py", "    def _exec_update(self, stmt: UpdateStmt) -> int:\n        tbl = self._get_table(stmt.table)\n        updated = 0\n        for r in tbl.rows:\n            if stmt.where is None or sql_truthy(eval_expr(stmt.where, r)):\n                new_vals = {col: eval_expr(expr, r) for col, expr in stmt.assignments}\n                for col, val in new_vals.items():\n                    if col not in tbl.columns:\n                        raise SQLError(f\"Unknown column {col!r} in table {tbl.name!r}\")\n                    r[col] = val\n                updated += 1\n        return updated", "    def _exec_update(self, stmt: UpdateStmt) -> int:\n        raise SQLError(\"UPDATE not implemented\")"),
            ),
        ),
        HardTaskSpec(
            task_id="sql_13_is_null_and_is_not_null_parser",
            kind="compound_bug",
            category="parser_nulls",
            title="IS NULL / IS NOT NULL predicates inverted and NULL comparisons return Python equality",
            description=(
                "Null predicates are failing across `minisql/parser.py` and `minisql/expr.py`:\n"
                "1. `IS NOT NULL` and `IS NULL` return inverted results.\n"
                "2. `bonus = NULL` evaluates to `True` for NULL rows instead of `None` (`UNKNOWN`).\n\n"
                "Fix `IsNull` and NULL binary comparison propagation."
            ),
            mutations=(
                ("minisql/expr.py", "    if isinstance(expr, IsNull):\n        v = eval_expr(expr.expr, row, group_rows=group_rows)\n        return (v is not None) if expr.negated else (v is None)", "    if isinstance(expr, IsNull):\n        v = eval_expr(expr.expr, row, group_rows=group_rows)\n        return (v is None) if expr.negated else (v is not None)"),
                ("minisql/expr.py", "        if lv is None or rv is None:\n            return None", "        if lv is None and rv is None:\n            return op == \"=\""),
            ),
        ),
        HardTaskSpec(
            task_id="sql_14_join_alias_and_qualified_star",
            kind="compound_bug",
            category="joins",
            title="Table aliases in JOIN queries fail to resolve qualified columns and SELECT aliases",
            description=(
                "Joined queries using table aliases (e.g. `FROM emps e LEFT JOIN depts d ON e.dept_id = d.id`) fail:\n"
                "1. Table aliases without `AS` (`emps e`) are not parsed for `FROM` / `JOIN` tables.\n"
                "2. `SELECT e.name AS ename` ignores the column alias `ename`.\n\n"
                "Fix table/column alias parsing and projection across `parser.py` and `executor.py`."
            ),
            mutations=(
                ("minisql/parser.py", "    def _maybe_alias(self) -> str | None:\n        if self.match_kw(\"AS\"):\n            return self.expect(\"IDENT\").value\n        if self.peek().kind == \"IDENT\":\n            return self.expect(\"IDENT\").value\n        return None", "    def _maybe_alias(self) -> str | None:\n        if self.match_kw(\"AS\"):\n            return self.expect(\"IDENT\").value\n        return None"),
                ("minisql/executor.py", "    def _item_label(self, item: SelectItem, idx: int) -> str:\n        if item.alias:\n            return item.alias", "    def _item_label(self, item: SelectItem, idx: int) -> str:\n        if False:\n            return str(item.alias)"),
            ),
        ),
        HardTaskSpec(
            task_id="sql_15_arithmetic_null_and_operator_prec",
            kind="compound_bug",
            category="expressions",
            title="Arithmetic with NULL crashes instead of returning NULL and OR binds tighter than AND",
            description=(
                "Expression parsing and evaluation have two bugs:\n"
                "1. `OR` binds tighter than `AND` (violating standard SQL operator precedence where `AND` > `OR`).\n"
                "2. Adding or multiplying with a `NULL` operand raises `TypeError` instead of returning `NULL`.\n\n"
                "Fix operator precedence in `minisql/parser.py` and arithmetic NULL propagation in `minisql/expr.py`."
            ),
            mutations=(
                ("minisql/parser.py", "    def parse_or(self) -> Expr:\n        left = self.parse_and()\n        while self.match_kw(\"OR\"):\n            left = BinOp(\"OR\", left, self.parse_and())\n        return left\n\n    def parse_and(self) -> Expr:\n        left = self.parse_not()\n        while self.match_kw(\"AND\"):\n            left = BinOp(\"AND\", left, self.parse_not())\n        return left", "    def parse_or(self) -> Expr:\n        left = self.parse_not()\n        while self.peek().kind == \"KW\" and self.peek().value in (\"AND\", \"OR\"):\n            op = self.tokens[self.pos].value\n            self.pos += 1\n            left = BinOp(op, left, self.parse_not())\n        return left\n\n    def parse_and(self) -> Expr:\n        return self.parse_not()"),
                ("minisql/expr.py", "        if op == \"+\":\n            return lv + rv", "        if op == \"+\":\n            return lv - rv"),
            ),
        ),
        HardTaskSpec(
            task_id="sql_16_groupby_key_and_agg_detection",
            kind="compound_bug",
            category="aggregation",
            title="GROUP BY collapses all rows into one group and nested aggregates in expressions go undetected",
            description=(
                "Grouping and aggregate detection fail on complex queries:\n"
                "1. `GROUP BY dept_id` groups all rows under the same key or drops NULL group keys.\n"
                "2. `contains_aggregate(expr)` fails to recurse into binary/comparison expressions (such as `HAVING COUNT(*) >= 1`).\n\n"
                "Fix aggregate AST detection in `expr.py` and group bucketing in `executor.py`."
            ),
            mutations=(
                ("minisql/expr.py", "    if isinstance(expr, BinOp):\n        return contains_aggregate(expr.left) or contains_aggregate(expr.right)", "    if isinstance(expr, BinOp):\n        return False"),
                ("minisql/executor.py", "                for r in working:\n                    key = tuple(eval_expr(g, r) for g in stmt.group_by)\n                    groups.setdefault(key, []).append(r)", "                for r in working:\n                    key = tuple(eval_expr(g, r) for g in stmt.group_by)\n                    if all(k is not None for k in key):\n                        groups.setdefault(key, []).append(r)"),
            ),
        ),
        HardTaskSpec(
            task_id="sql_17_orderby_alias_reference",
            kind="compound_bug",
            category="sorting",
            title="ORDER BY referencing projected SELECT alias fails with Unknown column error",
            description=(
                "Queries like `SELECT dept_id, SUM(salary) AS tot FROM emps GROUP BY dept_id ORDER BY tot DESC` "
                "fail because `ORDER BY` evaluates expressions only against raw pre-projection table columns without "
                "exposing projected SELECT aliases (and loses `group_rows` context for aggregate `ORDER BY` expressions).\n\n"
                "Fix `ORDER BY` evaluation context in `minisql/executor.py`."
            ),
            mutations=(
                ("minisql/executor.py", "                projected_pairs.append((proj, {**rep, **proj}, grows))", "                projected_pairs.append((proj, rep, None))"),
                ("minisql/executor.py", "                projected_pairs.append((proj, {**r, **proj}, None))", "                projected_pairs.append((proj, r, None))"),
            ),
        ),
        HardTaskSpec(
            task_id="sql_18_full_right_join_implementation",
            kind="feature_impl",
            category="joins",
            title="Implement RIGHT JOIN and CROSS JOIN across parser and executor",
            description=(
                "Add full `RIGHT [OUTER] JOIN ... ON ...` and `CROSS JOIN ...` support across `minisql/parser.py` and "
                "`minisql/executor.py`:\n"
                "1. Parse `RIGHT [OUTER] JOIN table [alias] ON expr` and `CROSS JOIN table [alias]` (no `ON` clause).\n"
                "2. Execute `RIGHT JOIN` emitting every matching `(left, right)` pair, plus every unmatched right row "
                "padded with `None` for all previously joined left-table columns.\n"
                "3. Execute `CROSS JOIN` emitting the Cartesian product of left and right rows."
            ),
            mutations=(
                ("minisql/parser.py", "            elif self.match_kw(\"RIGHT\"):\n                self.match_kw(\"OUTER\")\n                self.expect_kw(\"JOIN\")\n                jt = \"RIGHT\"\n            elif self.match_kw(\"CROSS\"):\n                self.expect_kw(\"JOIN\")\n                jt = \"CROSS\"", "            elif False:\n                jt = \"RIGHT\""),
                ("minisql/executor.py", "            elif j.join_type == \"RIGHT\":\n                assert j.on_expr is not None\n                for rr in right_rows:\n                    matched = False\n                    for lr in working:\n                        comb = {**lr, **rr}\n                        if sql_truthy(eval_expr(j.on_expr, comb)):\n                            next_working.append(comb)\n                            matched = True\n                    if not matched:\n                        next_working.append({**null_left, **rr})", "            elif j.join_type == \"RIGHT\":\n                raise SQLError(\"RIGHT JOIN not implemented\")"),
            ),
        ),
    ),
)
