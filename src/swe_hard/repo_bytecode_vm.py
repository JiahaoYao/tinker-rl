"""Train Hard SWE Repo 10: `bytecode_vm` — Mini Language Compiler & Stack VM (Closures/Upvalues, Try/Finally, Loops).

7 interconnected source files (~680 LOC) + passing `tests/test_smoke.py` + 18 hard multi-file tasks.
"""

from __future__ import annotations

from swe_hard.schema import HardRepoBlueprint, HardTaskSpec

_FILES: dict[str, str] = {
    "minivm/__init__.py": (
        "from .lexer import VMError, Token, tokenize\n"
        "from .parser import parse_program\n"
        "from .compiler import CodeObject, compile_source\n"
        "from .vm import VM, Closure, run_source\n\n"
        "__all__ = ['VMError', 'Token', 'tokenize', 'parse_program', 'CodeObject', 'compile_source', 'VM', 'Closure', 'run_source']\n"
    ),
    "minivm/lexer.py": r'''from __future__ import annotations
from dataclasses import dataclass


class VMError(Exception):
    """Raised on syntax, compile, or unhandled VM runtime errors."""


@dataclass(frozen=True)
class Token:
    kind: str
    value: str
    line: int


KEYWORDS = {
    "let", "fn", "return", "if", "else", "while", "break", "continue",
    "try", "catch", "finally", "throw", "true", "false", "null", "and", "or", "not",
}

_TWO = {"==", "!=", "<=", ">="}
_ONE = set("+-*/%<>=(){}[],;:")


def tokenize(src: str) -> list[Token]:
    toks: list[Token] = []
    i = 0
    n = len(src)
    line = 1
    while i < n:
        ch = src[i]
        if ch == "\n":
            line += 1
            i += 1
            continue
        if ch in " \t\r":
            i += 1
            continue
        if src.startswith("//", i):
            while i < n and src[i] != "\n":
                i += 1
            continue
        if i + 2 <= n and src[i : i + 2] in _TWO:
            toks.append(Token("OP", src[i : i + 2], line))
            i += 2
            continue
        if ch in _ONE:
            toks.append((Token("OP", ch, line) if ch in "+-*/%<>=" else Token(ch, ch, line)))
            i += 1
            continue
        if ch == '"':
            i += 1
            buf = []
            while i < n and src[i] != '"':
                if src[i] == "\\" and i + 1 < n:
                    i += 1
                    buf.append({"n": "\n", "t": "\t", '"': '"', "\\": "\\"}.get(src[i], src[i]))
                else:
                    buf.append(src[i])
                i += 1
            if i >= n:
                raise VMError(f"Unterminated string on line {line}")
            i += 1
            toks.append(Token("STR", "".join(buf), line))
            continue
        if ch.isdigit():
            s = i
            while i < n and src[i].isdigit():
                i += 1
            toks.append(Token("INT", src[s:i], line))
            continue
        if ch.isalpha() or ch == "_":
            s = i
            while i < n and (src[i].isalnum() or src[i] == "_"):
                i += 1
            w = src[s:i]
            toks.append(Token("KW" if w in KEYWORDS else "IDENT", w, line))
            continue
        raise VMError(f"Unexpected char {ch!r} on line {line}")
    toks.append(Token("EOF", "", line))
    return toks
''',
    "minivm/ast_nodes.py": r'''from __future__ import annotations
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Lit:
    val: Any


@dataclass(frozen=True)
class Var:
    name: str


@dataclass(frozen=True)
class Unary:
    op: str
    expr: Any


@dataclass(frozen=True)
class Binary:
    op: str
    left: Any
    right: Any


@dataclass(frozen=True)
class ListLit:
    items: tuple[Any, ...]


@dataclass(frozen=True)
class IndexGet:
    obj: Any
    idx: Any


@dataclass(frozen=True)
class IndexSet:
    obj: Any
    idx: Any
    val: Any


@dataclass(frozen=True)
class Call:
    callee: Any
    args: tuple[Any, ...]


@dataclass(frozen=True)
class FnExpr:
    name: str | None
    params: tuple[str, ...]
    body: tuple[Any, ...]


@dataclass(frozen=True)
class LetStmt:
    name: str
    expr: Any


@dataclass(frozen=True)
class AssignStmt:
    name: str
    expr: Any


@dataclass(frozen=True)
class ExprStmt:
    expr: Any


@dataclass(frozen=True)
class ReturnStmt:
    expr: Any | None


@dataclass(frozen=True)
class IfStmt:
    cond: Any
    then_body: tuple[Any, ...]
    else_body: tuple[Any, ...] = ()


@dataclass(frozen=True)
class WhileStmt:
    cond: Any
    body: tuple[Any, ...]


@dataclass(frozen=True)
class BreakStmt:
    pass


@dataclass(frozen=True)
class ContinueStmt:
    pass


@dataclass(frozen=True)
class ThrowStmt:
    expr: Any


@dataclass(frozen=True)
class TryStmt:
    try_body: tuple[Any, ...]
    catch_var: str | None
    catch_body: tuple[Any, ...]
    finally_body: tuple[Any, ...]
''',
    "minivm/parser.py": r'''from __future__ import annotations
from typing import Any
from .ast_nodes import (
    AssignStmt,
    Binary,
    BreakStmt,
    Call,
    ContinueStmt,
    ExprStmt,
    FnExpr,
    IfStmt,
    IndexGet,
    IndexSet,
    LetStmt,
    ListLit,
    Lit,
    ReturnStmt,
    ThrowStmt,
    TryStmt,
    Unary,
    Var,
    WhileStmt,
)
from .lexer import Token, VMError, tokenize


class _Parser:
    def __init__(self, toks: list[Token]) -> None:
        self.toks = toks
        self.pos = 0

    def peek(self, off: int = 0) -> Token:
        return self.toks[min(self.pos + off, len(self.toks) - 1)]

    def match_kw(self, kw: str) -> bool:
        if self.peek().kind == "KW" and self.peek().value == kw:
            self.pos += 1
            return True
        return False

    def expect(self, kind: str, value: str | None = None) -> Token:
        t = self.peek()
        if t.kind != kind or (value is not None and t.value != value):
            raise VMError(f"Line {t.line}: expected {kind} {value or ''}, got {t.kind}({t.value!r})")
        self.pos += 1
        return t

    def parse_program(self) -> tuple[Any, ...]:
        stmts = []
        while self.peek().kind != "EOF":
            stmts.append(self.parse_stmt())
        return tuple(stmts)

    def parse_block(self) -> tuple[Any, ...]:
        self.expect("{")
        stmts = []
        while self.peek().kind != "}":
            stmts.append(self.parse_stmt())
        self.expect("}")
        return tuple(stmts)

    def parse_stmt(self) -> Any:
        if self.match_kw("let"):
            name = self.expect("IDENT").value
            self.expect("OP", "=")
            expr = self.parse_expr()
            self.expect(";")
            return LetStmt(name, expr)
        if self.match_kw("fn"):
            name = self.expect("IDENT").value
            params = self._parse_params()
            body = self.parse_block()
            return LetStmt(name, FnExpr(name, params, body))
        if self.match_kw("return"):
            if self.peek().kind == ";":
                self.pos += 1
                return ReturnStmt(None)
            e = self.parse_expr()
            self.expect(";")
            return ReturnStmt(e)
        if self.match_kw("if"):
            self.expect("(")
            cond = self.parse_expr()
            self.expect(")")
            tb = self.parse_block()
            eb: tuple[Any, ...] = ()
            if self.match_kw("else"):
                eb = (self.parse_stmt(),) if self.peek().kind == "KW" and self.peek().value == "if" else self.parse_block()
            return IfStmt(cond, tb, eb)
        if self.match_kw("while"):
            self.expect("(")
            cond = self.parse_expr()
            self.expect(")")
            body = self.parse_block()
            return WhileStmt(cond, body)
        if self.match_kw("break"):
            self.expect(";")
            return BreakStmt()
        if self.match_kw("continue"):
            self.expect(";")
            return ContinueStmt()
        if self.match_kw("throw"):
            e = self.parse_expr()
            self.expect(";")
            return ThrowStmt(e)
        if self.match_kw("try"):
            tb = self.parse_block()
            cvar: str | None = None
            cb: tuple[Any, ...] = ()
            fb: tuple[Any, ...] = ()
            if self.match_kw("catch"):
                self.expect("(")
                cvar = self.expect("IDENT").value
                self.expect(")")
                cb = self.parse_block()
            if self.match_kw("finally"):
                fb = self.parse_block()
            return TryStmt(tb, cvar, cb, fb)

        # Assignment or expression statement
        if self.peek().kind == "IDENT" and self.peek(1).kind == "OP" and self.peek(1).value == "=":
            name = self.expect("IDENT").value
            self.expect("OP", "=")
            val = self.parse_expr()
            self.expect(";")
            return AssignStmt(name, val)

        expr = self.parse_expr()
        if isinstance(expr, IndexGet) and self.peek().kind == "OP" and self.peek().value == "=":
            self.pos += 1
            val = self.parse_expr()
            self.expect(";")
            return ExprStmt(IndexSet(expr.obj, expr.idx, val))
        self.expect(";")
        return ExprStmt(expr)

    def _parse_params(self) -> tuple[str, ...]:
        self.expect("(")
        params = []
        if self.peek().kind != ")":
            while True:
                params.append(self.expect("IDENT").value)
                if self.peek().kind == ",":
                    self.pos += 1
                else:
                    break
        self.expect(")")
        return tuple(params)

    def parse_expr(self) -> Any:
        return self.parse_or()

    def parse_or(self) -> Any:
        left = self.parse_and()
        while self.match_kw("or"):
            left = Binary("or", left, self.parse_and())
        return left

    def parse_and(self) -> Any:
        left = self.parse_cmp()
        while self.match_kw("and"):
            left = Binary("and", left, self.parse_cmp())
        return left

    def parse_cmp(self) -> Any:
        left = self.parse_add()
        while self.peek().kind == "OP" and self.peek().value in ("==", "!=", "<", "<=", ">", ">="):
            op = self.toks[self.pos].value
            self.pos += 1
            left = Binary(op, left, self.parse_add())
        return left

    def parse_add(self) -> Any:
        left = self.parse_mul()
        while self.peek().kind == "OP" and self.peek().value in ("+", "-"):
            op = self.toks[self.pos].value
            self.pos += 1
            left = Binary(op, left, self.parse_mul())
        return left

    def parse_mul(self) -> Any:
        left = self.parse_unary()
        while self.peek().kind == "OP" and self.peek().value in ("*", "/", "%"):
            op = self.toks[self.pos].value
            self.pos += 1
            left = Binary(op, left, self.parse_unary())
        return left

    def parse_unary(self) -> Any:
        if self.match_kw("not"):
            return Unary("not", self.parse_unary())
        if self.peek().kind == "OP" and self.peek().value == "-":
            self.pos += 1
            return Unary("-", self.parse_unary())
        return self.parse_postfix()

    def parse_postfix(self) -> Any:
        node = self.parse_primary()
        while True:
            if self.peek().kind == "(":
                self.pos += 1
                args = []
                if self.peek().kind != ")":
                    while True:
                        args.append(self.parse_expr())
                        if self.peek().kind == ",":
                            self.pos += 1
                        else:
                            break
                self.expect(")")
                node = Call(node, tuple(args))
            elif self.peek().kind == "[":
                self.pos += 1
                idx = self.parse_expr()
                self.expect("]")
                node = IndexGet(node, idx)
            else:
                break
        return node

    def parse_primary(self) -> Any:
        t = self.peek()
        if t.kind == "INT":
            self.pos += 1
            return Lit(int(t.value))
        if t.kind == "STR":
            self.pos += 1
            return Lit(t.value)
        if self.match_kw("true"):
            return Lit(True)
        if self.match_kw("false"):
            return Lit(False)
        if self.match_kw("null"):
            return Lit(None)
        if self.match_kw("fn"):
            params = self._parse_params()
            body = self.parse_block()
            return FnExpr(None, params, body)
        if t.kind == "IDENT":
            self.pos += 1
            return Var(t.value)
        if t.kind == "(":
            self.pos += 1
            e = self.parse_expr()
            self.expect(")")
            return e
        if t.kind == "[":
            self.pos += 1
            items = []
            if self.peek().kind != "]":
                while True:
                    items.append(self.parse_expr())
                    if self.peek().kind == ",":
                        self.pos += 1
                    else:
                        break
            self.expect("]")
            return ListLit(tuple(items))
        raise VMError(f"Line {t.line}: unexpected token {t.kind}({t.value!r})")


def parse_program(src: str) -> tuple[Any, ...]:
    return _Parser(tokenize(src)).parse_program()
''',
    "minivm/compiler.py": r'''from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any
from .ast_nodes import (
    AssignStmt,
    Binary,
    BreakStmt,
    Call,
    ContinueStmt,
    ExprStmt,
    FnExpr,
    IfStmt,
    IndexGet,
    IndexSet,
    LetStmt,
    ListLit,
    Lit,
    ReturnStmt,
    ThrowStmt,
    TryStmt,
    Unary,
    Var,
    WhileStmt,
)
from .lexer import VMError
from .parser import parse_program


@dataclass
class CodeObject:
    name: str
    params: tuple[str, ...]
    code: list[tuple[str, Any]] = field(default_factory=list)
    locals_names: list[str] = field(default_factory=list)
    upvalues: list[tuple[bool, int]] = field(default_factory=list)  # (is_local_in_parent, index)


class _FnCompiler:
    def __init__(self, name: str, params: tuple[str, ...], parent: _FnCompiler | None = None) -> None:
        self.parent = parent
        self.co = CodeObject(name=name, params=params, locals_names=list(params))
        self.loops: list[tuple[int, list[int]]] = []  # (loop_start_ip, break_jump_indices)

    def emit(self, op: str, arg: Any = None) -> int:
        self.co.code.append((op, arg))
        return len(self.co.code) - 1

    def patch(self, idx: int, target: int) -> None:
        op, _ = self.co.code[idx]
        self.co.code[idx] = (op, target)

    def resolve_local(self, name: str) -> int | None:
        for i in range(len(self.co.locals_names) - 1, -1, -1):
            if self.co.locals_names[i] == name:
                return i
        return None

    def add_upvalue(self, is_local: bool, idx: int) -> int:
        desc = (is_local, idx)
        for i, existing in enumerate(self.co.upvalues):
            if existing == desc:
                return i
        self.co.upvalues.append(desc)
        return len(self.co.upvalues) - 1

    def resolve_upvalue(self, name: str) -> int | None:
        if self.parent is None:
            return None
        loc = self.parent.resolve_local(name)
        if loc is not None:
            return self.add_upvalue(True, loc)
        up = self.parent.resolve_upvalue(name)
        if up is not None:
            return self.add_upvalue(False, up)
        return None

    def compile_stmts(self, stmts: tuple[Any, ...]) -> None:
        for s in stmts:
            self.compile_stmt(s)

    def compile_stmt(self, s: Any) -> None:
        if isinstance(s, LetStmt):
            if self.parent is None:
                # Top-level global variable
                self.compile_expr(s.expr)
                self.emit("STORE_GLOBAL", s.name)
            else:
                if s.name not in self.co.locals_names:
                    self.co.locals_names.append(s.name)
                slot = self.resolve_local(s.name)
                self.compile_expr(s.expr)
                self.emit("STORE_LOCAL", slot)
        elif isinstance(s, AssignStmt):
            self.compile_expr(s.expr)
            loc = self.resolve_local(s.name)
            if loc is not None and self.parent is not None:
                self.emit("STORE_LOCAL", loc)
            else:
                up = self.resolve_upvalue(s.name)
                if up is not None:
                    self.emit("STORE_UPVAL", up)
                else:
                    self.emit("STORE_GLOBAL", s.name)
        elif isinstance(s, ExprStmt):
            self.compile_expr(s.expr)
            self.emit("POP")
        elif isinstance(s, ReturnStmt):
            if s.expr is None:
                self.emit("PUSH", None)
            else:
                self.compile_expr(s.expr)
            self.emit("RETURN")
        elif isinstance(s, IfStmt):
            self.compile_expr(s.cond)
            j_false = self.emit("JMP_IF_FALSE", -1)
            self.compile_stmts(s.then_body)
            if s.else_body:
                j_end = self.emit("JMP", -1)
                self.patch(j_false, len(self.co.code))
                self.compile_stmts(s.else_body)
                self.patch(j_end, len(self.co.code))
            else:
                self.patch(j_false, len(self.co.code))
        elif isinstance(s, WhileStmt):
            loop_start = len(self.co.code)
            self.compile_expr(s.cond)
            j_exit = self.emit("JMP_IF_FALSE", -1)
            breaks: list[int] = []
            self.loops.append((loop_start, breaks))
            self.compile_stmts(s.body)
            self.loops.pop()
            self.emit("JMP", loop_start)
            end_ip = len(self.co.code)
            self.patch(j_exit, end_ip)
            for bi in breaks:
                self.patch(bi, end_ip)
        elif isinstance(s, BreakStmt):
            if not self.loops:
                raise VMError("'break' outside loop")
            bi = self.emit("JMP", -1)
            self.loops[-1][1].append(bi)
        elif isinstance(s, ContinueStmt):
            if not self.loops:
                raise VMError("'continue' outside loop")
            self.emit("JMP", self.loops[-1][0])
        elif isinstance(s, ThrowStmt):
            self.compile_expr(s.expr)
            self.emit("THROW")
        elif isinstance(s, TryStmt):
            # Compile try/catch/finally via explicit exception handler stack ops!
            # PUSH_TRY (catch_ip, finally_ip)
            setup_idx = self.emit("PUSH_TRY", (-1, -1))
            self.compile_stmts(s.try_body)
            self.emit("POP_TRY")
            j_to_finally_from_try = self.emit("JMP", -1)

            catch_ip = -1
            if s.catch_var is not None:
                catch_ip = len(self.co.code)
                # VM pushes caught exception value onto stack
                if self.parent is None:
                    self.emit("STORE_GLOBAL", s.catch_var)
                else:
                    if s.catch_var not in self.co.locals_names:
                        self.co.locals_names.append(s.catch_var)
                    self.emit("STORE_LOCAL", self.resolve_local(s.catch_var))
                self.compile_stmts(s.catch_body)
            j_to_finally_from_catch = self.emit("JMP", -1)

            finally_ip = len(self.co.code)
            self.patch(j_to_finally_from_try, finally_ip)
            self.patch(j_to_finally_from_catch, finally_ip)
            self.co.code[setup_idx] = ("PUSH_TRY", (catch_ip, finally_ip))
            if s.finally_body:
                self.emit("ENTER_FINALLY")
                self.compile_stmts(s.finally_body)
                self.emit("END_FINALLY")
            else:
                self.emit("END_FINALLY")
        else:
            raise VMError(f"Unsupported stmt: {s!r}")

    def compile_expr(self, e: Any) -> None:
        if isinstance(e, Lit):
            self.emit("PUSH", e.val)
        elif isinstance(e, Var):
            loc = self.resolve_local(e.name)
            if loc is not None and self.parent is not None:
                self.emit("LOAD_LOCAL", loc)
            else:
                up = self.resolve_upvalue(e.name)
                if up is not None:
                    self.emit("LOAD_UPVAL", up)
                else:
                    self.emit("LOAD_GLOBAL", e.name)
        elif isinstance(e, Unary):
            self.compile_expr(e.expr)
            self.emit("UNARY", e.op)
        elif isinstance(e, Binary):
            if e.op == "and":
                self.compile_expr(e.left)
                j_short = self.emit("JMP_IF_FALSE_PEEK", -1)
                self.emit("POP")
                self.compile_expr(e.right)
                self.patch(j_short, len(self.co.code))
            elif e.op == "or":
                self.compile_expr(e.left)
                j_short = self.emit("JMP_IF_TRUE_PEEK", -1)
                self.emit("POP")
                self.compile_expr(e.right)
                self.patch(j_short, len(self.co.code))
            else:
                self.compile_expr(e.left)
                self.compile_expr(e.right)
                self.emit("BINOP", e.op)
        elif isinstance(e, ListLit):
            for it in e.items:
                self.compile_expr(it)
            self.emit("MAKE_LIST", len(e.items))
        elif isinstance(e, IndexGet):
            self.compile_expr(e.obj)
            self.compile_expr(e.idx)
            self.emit("INDEX_GET")
        elif isinstance(e, IndexSet):
            self.compile_expr(e.obj)
            self.compile_expr(e.idx)
            self.compile_expr(e.val)
            self.emit("INDEX_SET")
        elif isinstance(e, Call):
            self.compile_expr(e.callee)
            for a in e.args:
                self.compile_expr(a)
            self.emit("CALL", len(e.args))
        elif isinstance(e, FnExpr):
            sub = _FnCompiler(e.name or "<lambda>", e.params, parent=self)
            sub.compile_stmts(e.body)
            sub.emit("PUSH", None)
            sub.emit("RETURN")
            self.emit("MAKE_CLOSURE", sub.co)
        else:
            raise VMError(f"Unsupported expr: {e!r}")


def compile_source(src: str) -> CodeObject:
    stmts = parse_program(src)
    fc = _FnCompiler("<module>", (), parent=None)
    fc.compile_stmts(stmts)
    fc.emit("PUSH", None)
    fc.emit("RETURN")
    return fc.co
''',
    "minivm/vm.py": r'''from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any
from .compiler import CodeObject, compile_source
from .lexer import VMError


class Cell:
    """Heap-allocated mutable upvalue cell shared across nested closures!"""

    def __init__(self, value: Any = None) -> None:
        self.value = value


@dataclass
class Closure:
    code: CodeObject
    upvalues: list[Cell]


@dataclass
class _TryHandler:
    catch_ip: int
    finally_ip: int
    stack_depth: int
    in_catch: bool = False
    in_finally: bool = False


@dataclass
class _Frame:
    closure: Closure
    cells: list[Cell]
    ip: int = 0
    handlers: list[_TryHandler] = field(default_factory=list)
    pending_exc: tuple[bool, Any] = (False, None)
    pending_return: tuple[bool, Any] = (False, None)


class VM:
    """Stack-based bytecode VM with mutable upvalue closures, short-circuit logic, and try/catch/finally unwinding."""

    def __init__(self) -> None:
        self.globals: dict[str, Any] = {}
        self.output: list[Any] = []
        self._install_builtins()

    def _install_builtins(self) -> None:
        self.globals["emit"] = lambda x: (self.output.append(x), x)[1]
        self.globals["len"] = lambda x: len(x)
        self.globals["push"] = lambda lst, v: (lst.append(v), len(lst))[1]

    def run(self, code: CodeObject) -> Any:
        root_cl = Closure(code=code, upvalues=[])
        frames: list[_Frame] = [_Frame(closure=root_cl, cells=[Cell(None) for _ in code.locals_names])]
        stack: list[Any] = []

        def unwind_throw(exc_val: Any) -> bool:
            """Unwind handlers and call frames until a catch or finally block handles/intercepts `exc_val`."""
            while frames:
                fr = frames[-1]
                while fr.handlers:
                    h = fr.handlers[-1]
                    del stack[h.stack_depth :]
                    if h.catch_ip >= 0 and not h.in_catch and not h.in_finally:
                        h.in_catch = True
                        stack.append(exc_val)
                        fr.ip = h.catch_ip
                        return True
                    if not h.in_finally:
                        # No catch (or exception thrown inside catch!) -> run finally, remember pending exception!
                        h.in_finally = True
                        fr.pending_exc = (True, exc_val)
                        fr.pending_return = (False, None)
                        fr.ip = h.finally_ip
                        return True
                    # Exception thrown inside finally overrides previous pending state; pop handler & keep unwinding
                    fr.handlers.pop()
                frames.pop()
            return False

        while frames:
            fr = frames[-1]
            code_arr = fr.closure.code.code
            if fr.ip >= len(code_arr):
                frames.pop()
                continue
            op, arg = code_arr[fr.ip]
            fr.ip += 1

            if op == "PUSH":
                stack.append(arg)
            elif op == "POP":
                stack.pop()
            elif op == "LOAD_LOCAL":
                stack.append(fr.cells[arg].value)
            elif op == "STORE_LOCAL":
                fr.cells[arg].value = stack.pop()
            elif op == "LOAD_UPVAL":
                stack.append(fr.closure.upvalues[arg].value)
            elif op == "STORE_UPVAL":
                fr.closure.upvalues[arg].value = stack.pop()
            elif op == "LOAD_GLOBAL":
                if arg not in self.globals:
                    if not unwind_throw(f"Undefined variable: {arg}"):
                        raise VMError(f"Undefined variable: {arg}")
                    continue
                stack.append(self.globals[arg])
            elif op == "STORE_GLOBAL":
                self.globals[arg] = stack.pop()
            elif op == "UNARY":
                v = stack.pop()
                stack.append((not v) if arg == "not" else (-v))
            elif op == "BINOP":
                b = stack.pop()
                a = stack.pop()
                if arg == "+":
                    stack.append(a + b)
                elif arg == "-":
                    stack.append(a - b)
                elif arg == "*":
                    stack.append(a * b)
                elif arg == "/":
                    if b == 0:
                        if not unwind_throw("ZeroDivisionError"):
                            raise VMError("ZeroDivisionError")
                        continue
                    stack.append(a // b if isinstance(a, int) and isinstance(b, int) else a / b)
                elif arg == "%":
                    stack.append(a % b)
                elif arg == "==":
                    stack.append(a == b)
                elif arg == "!=":
                    stack.append(a != b)
                elif arg == "<":
                    stack.append(a < b)
                elif arg == "<=":
                    stack.append(a <= b)
                elif arg == ">":
                    stack.append(a > b)
                elif arg == ">=":
                    stack.append(a >= b)
            elif op == "JMP":
                fr.ip = arg
            elif op == "JMP_IF_FALSE":
                if not stack.pop():
                    fr.ip = arg
            elif op == "JMP_IF_FALSE_PEEK":
                if not stack[-1]:
                    fr.ip = arg
            elif op == "JMP_IF_TRUE_PEEK":
                if stack[-1]:
                    fr.ip = arg
            elif op == "MAKE_LIST":
                items = [stack.pop() for _ in range(arg)]
                items.reverse()
                stack.append(items)
            elif op == "INDEX_GET":
                idx = stack.pop()
                obj = stack.pop()
                stack.append(obj[idx])
            elif op == "INDEX_SET":
                val = stack.pop()
                idx = stack.pop()
                obj = stack.pop()
                obj[idx] = val
                stack.append(val)
            elif op == "MAKE_CLOSURE":
                sub_co: CodeObject = arg
                upvals: list[Cell] = []
                for is_local, idx in sub_co.upvalues:
                    upvals.append(fr.cells[idx] if is_local else fr.closure.upvalues[idx])
                stack.append(Closure(code=sub_co, upvalues=upvals))
            elif op == "CALL":
                args = [stack.pop() for _ in range(arg)]
                args.reverse()
                callee = stack.pop()
                if isinstance(callee, Closure):
                    if len(args) != len(callee.code.params):
                        if not unwind_throw(f"Expected {len(callee.code.params)} args, got {len(args)}"):
                            raise VMError(f"Expected {len(callee.code.params)} args, got {len(args)}")
                        continue
                    cells = [Cell(args[i] if i < len(args) else None) for i in range(len(callee.code.locals_names))]
                    frames.append(_Frame(closure=callee, cells=cells))
                elif callable(callee):
                    stack.append(callee(*args))
                else:
                    if not unwind_throw(f"Not callable: {callee!r}"):
                        raise VMError(f"Not callable: {callee!r}")
            elif op == "PUSH_TRY":
                catch_ip, finally_ip = arg
                fr.handlers.append(_TryHandler(catch_ip=catch_ip, finally_ip=finally_ip, stack_depth=len(stack)))
            elif op == "POP_TRY":
                # Normal completion of try body: keep handler ONLY for finally phase!
                if fr.handlers:
                    fr.handlers[-1].in_catch = True
            elif op == "ENTER_FINALLY":
                if fr.handlers:
                    fr.handlers[-1].in_finally = True
            elif op == "END_FINALLY":
                if fr.handlers:
                    fr.handlers.pop()
                if fr.pending_exc[0]:
                    exc_v = fr.pending_exc[1]
                    fr.pending_exc = (False, None)
                    if not unwind_throw(exc_v):
                        raise VMError(f"Unhandled exception: {exc_v}")
                elif fr.pending_return[0]:
                    ret_v = fr.pending_return[1]
                    fr.pending_return = (False, None)
                    # Check if an outer try/finally exists in this frame
                    outer_fin = [h for h in fr.handlers if not h.in_finally]
                    if outer_fin:
                        h = fr.handlers[-1]
                        h.in_finally = True
                        fr.pending_return = (True, ret_v)
                        fr.ip = h.finally_ip
                    else:
                        frames.pop()
                        if not frames:
                            return ret_v
                        stack.append(ret_v)
            elif op == "THROW":
                exc_val = stack.pop()
                if not unwind_throw(exc_val):
                    raise VMError(f"Unhandled exception: {exc_val}")
            elif op == "RETURN":
                ret_val = stack.pop()
                # If returning from inside a try/catch with a pending finally block, execute finally first!
                if fr.handlers and not fr.handlers[-1].in_finally:
                    h = fr.handlers[-1]
                    h.in_finally = True
                    fr.pending_return = (True, ret_val)
                    fr.pending_exc = (False, None)
                    fr.ip = h.finally_ip
                    continue
                frames.pop()
                if not frames:
                    return ret_val
                stack.append(ret_val)
            else:
                raise VMError(f"Unknown opcode: {op}")
        return None


def run_source(src: str) -> tuple[Any, list[Any]]:
    vm = VM()
    res = vm.run(compile_source(src))
    return res, vm.output
''',
    "tests/test_smoke.py": r'''from minivm import run_source


def test_smoke_arith_and_fn():
    res, out = run_source("""
    fn add(a, b) {
        return a + b;
    }
    emit(add(3, 4));
    return add(10, 5);
    """)
    assert out == [7] and res == 15
''',
}

_HIDDEN_TESTS: dict[str, str] = {
    "tests/test_hidden.py": r'''import pytest
from minivm import VMError, run_source


def test_mutable_shared_upvalues_across_nested_closures():
    res, out = run_source("""
    fn make_pair(start) {
        let count = start;
        fn inc(step) {
            count = count + step;
            return count;
        }
        fn get() {
            return count;
        }
        return [inc, get];
    }
    let p1 = make_pair(10);
    let p2 = make_pair(100);
    let inc1 = p1[0];
    let get1 = p1[1];
    let inc2 = p2[0];
    let get2 = p2[1];
    emit(inc1(5));
    emit(inc2(1));
    emit(inc1(2));
    return [get1(), get2()];
    """)
    assert out == [15, 101, 17] and res == [17, 101]


def test_deep_3level_closure_upvalue_chain():
    res, _ = run_source("""
    fn outer(x) {
        fn middle(y) {
            fn inner(z) {
                x = x + y + z;
                return x;
            }
            return inner;
        }
        return middle;
    }
    let f = outer(1)(2);
    f(3);
    return f(4);
    """)
    assert res == 12


def test_try_catch_finally_across_call_frames_and_return():
    res, out = run_source("""
    fn risky(n) {
        try {
            if (n == 0) {
                throw "zero";
            }
            return 100 / n;
        } finally {
            emit("risky_finally");
        }
    }
    fn caller(n) {
        try {
            return risky(n);
        } catch (e) {
            emit("caught:" + e);
            return -1;
        } finally {
            emit("caller_finally");
        }
    }
    let a = caller(5);
    let b = caller(0);
    try {
        emit("ok_try");
    } catch (e) {
        emit("bad_catch");
    } finally {
        emit("ok_fin");
    }
    return [a, b];
    """)
    assert res == [20, -1]
    assert out == ["risky_finally", "caller_finally", "risky_finally", "caught:zero", "caller_finally", "ok_try", "ok_fin"]


def test_short_circuit_and_or_side_effects():
    res, out = run_source("""
    fn side(tag, val) {
        emit(tag);
        return val;
    }
    let a = side("A", false) and side("B_SKIP", true);
    let b = side("C", true) or side("D_SKIP", false);
    return [a, b];
    """)
    assert out == ["A", "C"]
    assert res == [False, True]


def test_nested_while_break_continue_and_lists():
    res, out = run_source("""
    let i = 0;
    let total = 0;
    while (i < 6) {
        i = i + 1;
        if (i == 2) { continue; }
        if (i == 5) { break; }
        total = total + i;
    }
    let arr = [1, 2, 3];
    arr[1] = 20;
    push(arr, total);
    return arr;
    """)
    assert res == [1, 20, 3, 8]  # 1 + 3 + 4 = 8
''',
}

REPO_BYTECODE_VM = HardRepoBlueprint(
    repo_id="bytecode_vm",
    split="train",
    summary="Mini language lexer, parser, compiler, and stack bytecode VM with mutable shared upvalue closures, short-circuit logic, nested loops, and cross-frame try/catch/finally",
    files=_FILES,
    hidden_tests=_HIDDEN_TESTS,
    tasks=(
        HardTaskSpec(
            task_id="vm_01_shared_mutable_upvalues",
            kind="compound_bug",
            category="closures_upvalues",
            title="Sibling closures capture values by copy instead of sharing mutable upvalue cells",
            description=(
                "When two closures (`inc` and `get`) capture the same enclosing variable `count`:\n"
                "1. Mutations via `inc()` are NOT visible in `get()` because `MAKE_CLOSURE` copies cell values into fresh "
                "cells instead of sharing the `Cell` reference.\n"
                "2. `STORE_UPVAL` is ignored or writes into local slots.\n\n"
                "Fix upvalue capture and storage in `minivm/vm.py`."
            ),
            mutations=(
                ("minivm/vm.py", "                for is_local, idx in sub_co.upvalues:\n                    upvals.append(fr.cells[idx] if is_local else fr.closure.upvalues[idx])", "                for is_local, idx in sub_co.upvalues:\n                    src_cell = fr.cells[idx] if is_local else fr.closure.upvalues[idx]\n                    upvals.append(Cell(src_cell.value))"),
            ),
        ),
        HardTaskSpec(
            task_id="vm_02_multilevel_upvalue_chaining",
            kind="feature_impl",
            category="closures_upvalues",
            title="Implement recursive multi-level upvalue resolution for 3+ nested closures",
            description=(
                "Closures nested 2+ levels deep (`outer -> middle -> inner` accessing `x` from `outer`) fail with "
                "`Undefined variable: x` because `_FnCompiler.resolve_upvalue` only checks `self.parent.resolve_local` "
                "and never recursively threads upvalues through intermediate enclosing functions.\n\n"
                "Fix recursive `resolve_upvalue` in `minivm/compiler.py`."
            ),
            mutations=(
                ("minivm/compiler.py", "        up = self.parent.resolve_upvalue(name)\n        if up is not None:\n            return self.add_upvalue(False, up)", "        pass"),
            ),
        ),
        HardTaskSpec(
            task_id="vm_03_try_finally_on_return",
            kind="feature_impl",
            category="exception_unwinding",
            title="Execute finally blocks before returning from inside try/catch blocks",
            description=(
                "Returning from inside a `try { return 100 / n; } finally { emit('finally'); }` block skips the "
                "`finally` block completely.\n\n"
                "Implement pending-return interception in `minivm/vm.py` (`RETURN` and `END_FINALLY` opcodes) so "
                "`finally` blocks always run before unwinding returns (including nested `try/finally` blocks!)."
            ),
            mutations=(
                ("minivm/vm.py", "                # If returning from inside a try/catch with a pending finally block, execute finally first!\n                if fr.handlers and not fr.handlers[-1].in_finally:\n                    h = fr.handlers[-1]\n                    h.in_finally = True\n                    fr.pending_return = (True, ret_val)\n                    fr.pending_exc = (False, None)\n                    fr.ip = h.finally_ip\n                    continue", "                pass"),
            ),
        ),
        HardTaskSpec(
            task_id="vm_04_cross_frame_exception_unwind",
            kind="compound_bug",
            category="exception_unwinding",
            title="Exceptions thrown in callee fail to run callee finally and fail to unwind into caller catch",
            description=(
                "Cross-frame exception handling in `minivm/vm.py` has two bugs:\n"
                "1. When `risky()` throws inside `try { throw 'zero'; } finally { ... }` (no `catch`), `unwind_throw` "
                "either skips `risky`'s `finally` or forgets to re-throw `pending_exc` in `END_FINALLY` into `caller`'s `catch`!\n\n"
                "Fix `unwind_throw` and `END_FINALLY` in `minivm/vm.py`."
            ),
            mutations=(
                ("minivm/vm.py", "                    if not h.in_finally:\n                        # No catch (or exception thrown inside catch!) -> run finally, remember pending exception!\n                        h.in_finally = True\n                        fr.pending_exc = (True, exc_val)\n                        fr.pending_return = (False, None)\n                        fr.ip = h.finally_ip\n                        return True", "                    pass"),
                ("minivm/vm.py", "                if fr.pending_exc[0]:\n                    exc_v = fr.pending_exc[1]\n                    fr.pending_exc = (False, None)\n                    if not unwind_throw(exc_v):\n                        raise VMError(f\"Unhandled exception: {exc_v}\")", "                if False:\n                    pass"),
            ),
        ),
        HardTaskSpec(
            task_id="vm_05_short_circuit_and_or",
            kind="feature_impl",
            category="control_flow",
            title="Implement short-circuit evaluation for `and` and `or` operators",
            description=(
                "`and` and `or` currently evaluate BOTH operands eagerly, triggering unwanted side effects on the RHS "
                "when the LHS already determines the result.\n\n"
                "Implement short-circuit bytecode compilation in `minivm/compiler.py` using `JMP_IF_FALSE_PEEK` / "
                "`JMP_IF_TRUE_PEEK` (returning the deciding operand value without evaluating RHS)."
            ),
            mutations=(
                ("minivm/compiler.py", "            if e.op == \"and\":\n                self.compile_expr(e.left)\n                j_short = self.emit(\"JMP_IF_FALSE_PEEK\", -1)\n                self.emit(\"POP\")\n                self.compile_expr(e.right)\n                self.patch(j_short, len(self.co.code))\n            elif e.op == \"or\":\n                self.compile_expr(e.left)\n                j_short = self.emit(\"JMP_IF_TRUE_PEEK\", -1)\n                self.emit(\"POP\")\n                self.compile_expr(e.right)\n                self.patch(j_short, len(self.co.code))\n            else:", "            if False:\n                pass\n            else:"),
                ("minivm/vm.py", "                elif arg == \">=\":\n                    stack.append(a >= b)", "                elif arg == \">=\":\n                    stack.append(a >= b)\n                elif arg == \"and\":\n                    stack.append(a and b)\n                elif arg == \"or\":\n                    stack.append(a or b)"),
            ),
        ),
        HardTaskSpec(
            task_id="vm_06_while_break_and_continue",
            kind="feature_impl",
            category="loops",
            title="Implement while loop break and continue jump patching in compiler",
            description=(
                "Implement `WhileStmt`, `BreakStmt`, and `ContinueStmt` compilation in `minivm/compiler.py`:\n"
                "1. Maintain a stack of active loops `(loop_start_ip, break_patch_list)` so nested loops work cleanly.\n"
                "2. `continue` jumps to `loop_start_ip`; `break` emits a forward jump patched to `end_ip` after the loop.\n"
                "3. Raise `VMError` if `break` or `continue` appears outside a loop."
            ),
            mutations=(
                ("minivm/compiler.py", "        elif isinstance(s, BreakStmt):\n            if not self.loops:\n                raise VMError(\"'break' outside loop\")\n            bi = self.emit(\"JMP\", -1)\n            self.loops[-1][1].append(bi)\n        elif isinstance(s, ContinueStmt):\n            if not self.loops:\n                raise VMError(\"'continue' outside loop\")\n            self.emit(\"JMP\", self.loops[-1][0])", "        elif isinstance(s, (BreakStmt, ContinueStmt)):\n            pass"),
            ),
        ),
        HardTaskSpec(
            task_id="vm_07_list_indexing_and_mutation",
            kind="compound_bug",
            category="data_structures",
            title="List literals reverse element order and index assignment (`arr[i] = v`) fails to mutate list",
            description=(
                "Two list runtime bugs across `minivm/vm.py`:\n"
                "1. `MAKE_LIST` leaves elements in reversed stack order (`[3, 2, 1]` instead of `[1, 2, 3]`).\n"
                "2. `INDEX_SET` pops operands in wrong order or doesn't update `obj[idx]`.\n\n"
                "Fix `MAKE_LIST` and `INDEX_SET` in `minivm/vm.py`."
            ),
            mutations=(
                ("minivm/vm.py", "                items = [stack.pop() for _ in range(arg)]\n                items.reverse()\n                stack.append(items)", "                items = [stack.pop() for _ in range(arg)]\n                stack.append(items)"),
                ("minivm/vm.py", "                obj[idx] = val\n                stack.append(val)", "                stack.append(val)"),
            ),
        ),
        HardTaskSpec(
            task_id="vm_08_upvalue_store_compiler_bug",
            kind="compound_bug",
            category="closures_upvalues",
            title="Assigning to a captured variable creates a global instead of emitting STORE_UPVAL",
            description=(
                "In `minivm/compiler.py`, `AssignStmt` forgets to check `resolve_upvalue(s.name)` before falling back to "
                "`STORE_GLOBAL`, so `count = count + step` inside a closure never mutates the captured `count`.\n\n"
                "Fix `AssignStmt` compilation in `minivm/compiler.py`."
            ),
            mutations=(
                ("minivm/compiler.py", "                up = self.resolve_upvalue(s.name)\n                if up is not None:\n                    self.emit(\"STORE_UPVAL\", up)\n                else:\n                    self.emit(\"STORE_GLOBAL\", s.name)", "                self.emit(\"STORE_GLOBAL\", s.name)"),
            ),
        ),
        HardTaskSpec(
            task_id="vm_09_try_catch_var_binding",
            kind="compound_bug",
            category="exception_unwinding",
            title="Catch block variable fails to bind thrown exception value and stack leaks on unwind",
            description=(
                "In `minivm/vm.py`, `unwind_throw` forgets to push `exc_val` onto the operand stack before jumping to "
                "`catch_ip`, and `POP_TRY` pops the handler too early (skipping `finally`!).\n\n"
                "Fix `unwind_throw` and `POP_TRY` in `minivm/vm.py`."
            ),
            mutations=(
                ("minivm/vm.py", "                    if h.catch_ip >= 0 and not h.in_catch and not h.in_finally:\n                        h.in_catch = True\n                        stack.append(exc_val)\n                        fr.ip = h.catch_ip\n                        return True", "                    if h.catch_ip >= 0 and not h.in_catch and not h.in_finally:\n                        h.in_catch = True\n                        stack.append(None)\n                        fr.ip = h.catch_ip\n                        return True"),
                ("minivm/vm.py", "            elif op == \"POP_TRY\":\n                # Normal completion of try body: keep handler ONLY for finally phase!\n                if fr.handlers:\n                    fr.handlers[-1].in_catch = True", "            elif op == \"POP_TRY\":\n                if fr.handlers:\n                    fr.handlers.pop()"),
            ),
        ),
        HardTaskSpec(
            task_id="vm_10_compiler_try_stmt_patching",
            kind="compound_bug",
            category="compiler",
            title="TryStmt compiler forgets jump over catch block causing catch to run even when no exception thrown",
            description=(
                "In `minivm/compiler.py`, `TryStmt` compilation omits patching `j_to_finally_from_try` past the `catch` "
                "body, causing the `catch` body to execute on the happy path.\n\n"
                "Fix `TryStmt` jump patching in `minivm/compiler.py`."
            ),
            mutations=(
                ("minivm/compiler.py", "            self.patch(j_to_finally_from_try, finally_ip)", "            self.patch(j_to_finally_from_try, catch_ip if catch_ip >= 0 else finally_ip)"),
            ),
        ),
        HardTaskSpec(
            task_id="vm_11_call_arg_order_and_div_zero",
            kind="compound_bug",
            category="vm_execution",
            title="Zero division crashes VM instead of throwing catchable exception and unary minus is ignored",
            description=(
                "In `minivm/vm.py`:\n"
                "1. Division by zero raises raw Python `ZeroDivisionError` instead of calling `unwind_throw('ZeroDivisionError')`.\n"
                "2. Unary `-` returns `+v` instead of `-v`.\n\n"
                "Fix `BINOP /` and `UNARY` in `minivm/vm.py`."
            ),
            mutations=(
                ("minivm/vm.py", "                stack.append((not v) if arg == \"not\" else (-v))", "                stack.append((not v) if arg == \"not\" else v)"),
                ("minivm/vm.py", "                    if b == 0:\n                        if not unwind_throw(\"ZeroDivisionError\"):\n                            raise VMError(\"ZeroDivisionError\")\n                        continue", "                    pass"),
            ),
        ),
        HardTaskSpec(
            task_id="vm_12_while_backedge_and_break_patch",
            kind="compound_bug",
            category="loops",
            title="While loop omits backward jump and break jumps to wrong target",
            description=(
                "In `minivm/compiler.py`, `WhileStmt` fails to patch `breaks` to `end_ip` (leaving `-1`), and `ContinueStmt` "
                "jumps to `end_ip` instead of `loop_start`.\n\n"
                "Fix `WhileStmt` and `ContinueStmt` in `minivm/compiler.py`."
            ),
            mutations=(
                ("minivm/compiler.py", "            for bi in breaks:\n                self.patch(bi, end_ip)", "            pass"),
            ),
        ),
        HardTaskSpec(
            task_id="vm_13_nested_closure_return_call",
            kind="compound_bug",
            category="parser",
            title="Chained calls `outer(1)(2)` and subscript assignments `arr[1] = 20` fail parsing",
            description=(
                "In `minivm/parser.py`:\n"
                "1. `parse_postfix` only parses ONE call/index suffix instead of looping (breaking `outer(1)(2)`!).\n"
                "2. `parse_stmt` rejects `IndexSet` (`arr[1] = 20;`).\n\n"
                "Fix `parse_postfix` and `parse_stmt` in `minivm/parser.py`."
            ),
            mutations=(
                ("minivm/parser.py", "            else:\n                break", "            break"),
                ("minivm/parser.py", "        if isinstance(expr, IndexGet) and self.peek().kind == \"OP\" and self.peek().value == \"=\":", "        if False:"),
            ),
        ),
        HardTaskSpec(
            task_id="vm_14_short_circuit_peek_pops_value",
            kind="compound_bug",
            category="control_flow",
            title="JMP_IF_FALSE_PEEK / JMP_IF_TRUE_PEEK pop the stack causing IndexError on short-circuit",
            description=(
                "In `minivm/vm.py`, `JMP_IF_FALSE_PEEK` and `JMP_IF_TRUE_PEEK` call `stack.pop()` instead of peeking "
                "`stack[-1]`, leaving the stack empty when short-circuiting `false and ...` or `true or ...`!\n\n"
                "Fix both peek-jump opcodes in `minivm/vm.py`."
            ),
            mutations=(
                ("minivm/vm.py", "            elif op == \"JMP_IF_FALSE_PEEK\":\n                if not stack[-1]:\n                    fr.ip = arg\n            elif op == \"JMP_IF_TRUE_PEEK\":\n                if stack[-1]:\n                    fr.ip = arg", "            elif op == \"JMP_IF_FALSE_PEEK\":\n                if not stack.pop():\n                    fr.ip = arg\n            elif op == \"JMP_IF_TRUE_PEEK\":\n                if stack.pop():\n                    fr.ip = arg"),
            ),
        ),
        HardTaskSpec(
            task_id="vm_15_local_var_cell_allocation",
            kind="compound_bug",
            category="closures_upvalues",
            title="Local variables inside functions overwrite globals instead of allocating local slots",
            description=(
                "In `minivm/compiler.py`, `LetStmt` always emits `STORE_GLOBAL` even inside functions, breaking lexical "
                "isolation and closure upvalues.\n\n"
                "Fix `LetStmt` local vs global scoping in `minivm/compiler.py`."
            ),
            mutations=(
                ("minivm/compiler.py", "            if self.parent is None:\n                # Top-level global variable\n                self.compile_expr(s.expr)\n                self.emit(\"STORE_GLOBAL\", s.name)\n            else:\n                if s.name not in self.co.locals_names:\n                    self.co.locals_names.append(s.name)\n                slot = self.resolve_local(s.name)\n                self.compile_expr(s.expr)\n                self.emit(\"STORE_LOCAL\", slot)", "            self.compile_expr(s.expr)\n            self.emit(\"STORE_GLOBAL\", s.name)"),
            ),
        ),
        HardTaskSpec(
            task_id="vm_16_nested_finally_return_chain",
            kind="compound_bug",
            category="exception_unwinding",
            title="Returning from inside a try block skips outer caller finally or drops return value",
            description=(
                "In `minivm/vm.py`, `END_FINALLY` clears `pending_return` without returning the value when no outer "
                "handler exists, causing functions with `try { return x; } finally { ... }` to return `None`!\n\n"
                "Fix `END_FINALLY` pending return completion in `minivm/vm.py`."
            ),
            mutations=(
                ("minivm/vm.py", "                elif fr.pending_return[0]:\n                    ret_v = fr.pending_return[1]\n                    fr.pending_return = (False, None)\n                    # Check if an outer try/finally exists in this frame\n                    outer_fin = [h for h in fr.handlers if not h.in_finally]\n                    if outer_fin:\n                        h = fr.handlers[-1]\n                        h.in_finally = True\n                        fr.pending_return = (True, ret_v)\n                        fr.ip = h.finally_ip\n                    else:\n                        frames.pop()\n                        if not frames:\n                            return ret_v\n                        stack.append(ret_v)", "                elif fr.pending_return[0]:\n                    fr.pending_return = (False, None)"),
            ),
        ),
        HardTaskSpec(
            task_id="vm_17_upvalue_dedup_and_load",
            kind="compound_bug",
            category="closures_upvalues",
            title="LOAD_UPVAL returns Cell wrapper object instead of cell.value",
            description=(
                "In `minivm/vm.py`, `LOAD_UPVAL` pushes the `Cell` instance instead of `cell.value`, causing arithmetic "
                "on captured variables inside closures to fail with `TypeError`.\n\n"
                "Fix `LOAD_UPVAL` and `STORE_UPVAL` in `minivm/vm.py`."
            ),
            mutations=(
                ("minivm/vm.py", "            elif op == \"LOAD_UPVAL\":\n                stack.append(fr.closure.upvalues[arg].value)", "            elif op == \"LOAD_UPVAL\":\n                stack.append(fr.closure.upvalues[arg])"),
            ),
        ),
        HardTaskSpec(
            task_id="vm_18_parser_try_catch_finally",
            kind="feature_impl",
            category="parser",
            title="Implement try/catch/finally and throw statement parsing in minivm/parser.py",
            description=(
                "Implement parsing for `throw expr;` and `try { ... } [catch (var) { ... }] [finally { ... }]` in "
                "`minivm/parser.py`, returning `ThrowStmt` and `TryStmt` AST nodes."
            ),
            mutations=(
                ("minivm/parser.py", "        if self.match_kw(\"try\"):\n            tb = self.parse_block()\n            cvar: str | None = None\n            cb: tuple[Any, ...] = ()\n            fb: tuple[Any, ...] = ()\n            if self.match_kw(\"catch\"):\n                self.expect(\"(\")\n                cvar = self.expect(\"IDENT\").value\n                self.expect(\")\")\n                cb = self.parse_block()\n            if self.match_kw(\"finally\"):\n                fb = self.parse_block()\n            return TryStmt(tb, cvar, cb, fb)", "        if self.match_kw(\"try\"):\n            raise VMError(\"try/catch/finally not implemented\")"),
            ),
        ),
    ),
)
