"""Train Hard SWE Repo 5: `template_engine` — Jinja-like Templates with Inheritance, Macros, Scoping & Autoescape.

7 interconnected source files (~640 LOC) + passing `tests/test_smoke.py` + 18 hard multi-file tasks.
"""

from __future__ import annotations

from swe_hard.schema import HardRepoBlueprint, HardTaskSpec

_FILES: dict[str, str] = {
    "jinjax/__init__.py": (
        "from .markup import Markup, escape_html\n"
        "from .lexer import TemplateError, Token, lex_template\n"
        "from .parser import parse_template\n"
        "from .filters import DEFAULT_FILTERS\n"
        "from .runtime import Environment, DictLoader\n\n"
        "__all__ = [\n"
        "    'Markup', 'escape_html', 'TemplateError', 'Token', 'lex_template',\n"
        "    'parse_template', 'DEFAULT_FILTERS', 'Environment', 'DictLoader',\n"
        "]\n"
    ),
    "jinjax/markup.py": r'''from __future__ import annotations
from typing import Any


class Markup(str):
    """String subclass marked safe from HTML autoescaping."""

    def __html__(self) -> str:
        return str(self)


def escape_html(value: Any) -> str:
    """Escape HTML special characters unless `value` is already `Markup`."""
    if isinstance(value, Markup):
        return str(value)
    if value is None:
        return ""
    s = str(value)
    return (
        s.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&#x27;")
    )
''',
    "jinjax/lexer.py": r'''from __future__ import annotations
from dataclasses import dataclass


class TemplateError(Exception):
    """Raised on template lexing, parsing, or runtime errors."""


@dataclass(frozen=True)
class Token:
    kind: str  # "TEXT" | "VAR" | "BLOCK"
    value: str
    strip_left: bool = False
    strip_right: bool = False


def lex_template(source: str) -> list[Token]:
    """Tokenize Jinja-like template supporting {{ ... }}, {% ... %}, {# ... #}, and %- / -% whitespace trim."""
    raw_tokens: list[Token] = []
    pos = 0
    n = len(source)

    while pos < n:
        # Find earliest tag opener
        candidates = []
        for opener, closer, kind in (("{{", "}}", "VAR"), ("{%", "%}", "BLOCK"), ("{#", "#}", "COMMENT")):
            idx = source.find(opener, pos)
            if idx >= 0:
                candidates.append((idx, opener, closer, kind))
        if not candidates:
            raw_tokens.append(Token("TEXT", source[pos:]))
            break
        idx, opener, closer, kind = min(candidates, key=lambda c: c[0])
        if idx > pos:
            raw_tokens.append(Token("TEXT", source[pos:idx]))
        end = source.find(closer, idx + 2)
        if end < 0:
            raise TemplateError(f"Unclosed template tag {opener} at offset {idx}")
        inner = source[idx + 2 : end]
        strip_l = inner.startswith("-")
        if strip_l:
            inner = inner[1:]
        strip_r = inner.endswith("-")
        if strip_r:
            inner = inner[:-1]
        inner = inner.strip()
        if kind != "COMMENT":
            raw_tokens.append(Token(kind, inner, strip_left=strip_l, strip_right=strip_r))
        else:
            # Comments with strip markers still trim adjacent whitespace
            if strip_l or strip_r:
                raw_tokens.append(Token("COMMENT", "", strip_left=strip_l, strip_right=strip_r))
        pos = end + 2

    # Apply whitespace trimming (`{%-` trims trailing whitespace of previous TEXT; `-%}` trims leading of next TEXT)
    tokens = list(raw_tokens)
    for i, tok in enumerate(tokens):
        if tok.strip_left and i > 0 and tokens[i - 1].kind == "TEXT":
            tokens[i - 1] = Token("TEXT", tokens[i - 1].value.rstrip())
        if tok.strip_right and i + 1 < len(tokens) and tokens[i + 1].kind == "TEXT":
            tokens[i + 1] = Token("TEXT", tokens[i + 1].value.lstrip())
    return [t for t in tokens if t.kind != "COMMENT"]
''',
    "jinjax/ast_nodes.py": r'''from __future__ import annotations
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class TextNode:
    text: str


@dataclass(frozen=True)
class VarNode:
    expr: str


@dataclass(frozen=True)
class SetNode:
    name: str
    expr: str


@dataclass(frozen=True)
class IfNode:
    branches: tuple[tuple[str, tuple[Any, ...]], ...]  # (cond_expr, body)
    else_body: tuple[Any, ...] = ()


@dataclass(frozen=True)
class ForNode:
    target: str
    iter_expr: str
    body: tuple[Any, ...]
    else_body: tuple[Any, ...] = ()


@dataclass(frozen=True)
class BlockNode:
    name: str
    body: tuple[Any, ...]


@dataclass(frozen=True)
class ExtendsNode:
    parent_expr: str


@dataclass(frozen=True)
class IncludeNode:
    template_expr: str


@dataclass(frozen=True)
class MacroNode:
    name: str
    params: tuple[tuple[str, str | None], ...]  # (param_name, default_expr | None)
    body: tuple[Any, ...]


@dataclass(frozen=True)
class TemplateAST:
    nodes: tuple[Any, ...]
''',
    "jinjax/parser.py": r'''from __future__ import annotations
import re
from typing import Any
from .ast_nodes import (
    BlockNode,
    ExtendsNode,
    ForNode,
    IfNode,
    IncludeNode,
    MacroNode,
    SetNode,
    TemplateAST,
    TextNode,
    VarNode,
)
from .lexer import TemplateError, Token, lex_template

_MACRO_RE = re.compile(r"^macro\s+([A-Za-z_]\w*)\s*\((.*)\)$")
_FOR_RE = re.compile(r"^for\s+([A-Za-z_]\w*)\s+in\s+(.+)$")
_SET_RE = re.compile(r"^set\s+([A-Za-z_]\w*)\s*=\s*(.+)$")
_BLOCK_RE = re.compile(r"^block\s+([A-Za-z_]\w*)$")


def _split_top_level(text: str, sep: str = ",") -> list[str]:
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    quote: str | None = None
    for ch in text:
        if quote:
            buf.append(ch)
            if ch == quote:
                quote = None
        elif ch in ("'", '"'):
            quote = ch
            buf.append(ch)
        elif ch in "([{":
            depth += 1
            buf.append(ch)
        elif ch in ")]}":
            depth -= 1
            buf.append(ch)
        elif ch == sep and depth == 0:
            parts.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


class _Parser:
    def __init__(self, tokens: list[Token]) -> None:
        self.tokens = tokens
        self.pos = 0

    def parse_body(self, stop_tags: set[str]) -> tuple[list[Any], str | None]:
        nodes: list[Any] = []
        while self.pos < len(self.tokens):
            tok = self.tokens[self.pos]
            if tok.kind == "TEXT":
                self.pos += 1
                if tok.value:
                    nodes.append(TextNode(tok.value))
                continue
            if tok.kind == "VAR":
                self.pos += 1
                nodes.append(VarNode(tok.value))
                continue
            # BLOCK token
            tag = tok.value
            head = tag.split(None, 1)[0] if tag else ""
            if head in stop_tags:
                return nodes, tag
            self.pos += 1
            if head == "if":
                nodes.append(self._parse_if(tag[2:].strip()))
            elif head == "for":
                nodes.append(self._parse_for(tag))
            elif head == "block":
                m = _BLOCK_RE.match(tag)
                if not m:
                    raise TemplateError(f"Invalid block tag: {tag!r}")
                body, end = self.parse_body({"endblock"})
                if end is None:
                    raise TemplateError(f"Unclosed block {m.group(1)!r}")
                self.pos += 1
                nodes.append(BlockNode(m.group(1), tuple(body)))
            elif head == "extends":
                nodes.append(ExtendsNode(tag[7:].strip()))
            elif head == "include":
                nodes.append(IncludeNode(tag[7:].strip()))
            elif head == "set":
                m = _SET_RE.match(tag)
                if not m:
                    raise TemplateError(f"Invalid set tag: {tag!r}")
                nodes.append(SetNode(m.group(1), m.group(2).strip()))
            elif head == "macro":
                nodes.append(self._parse_macro(tag))
            else:
                raise TemplateError(f"Unknown block tag: {tag!r}")
        return nodes, None

    def _parse_if(self, first_cond: str) -> IfNode:
        branches: list[tuple[str, tuple[Any, ...]]] = []
        cur_cond = first_cond
        else_body: tuple[Any, ...] = ()
        while True:
            body, stop = self.parse_body({"elif", "else", "endif"})
            if stop is None:
                raise TemplateError("Unclosed {% if %} block")
            self.pos += 1
            branches.append((cur_cond, tuple(body)))
            head = stop.split(None, 1)[0]
            if head == "elif":
                cur_cond = stop[4:].strip()
            elif head == "else":
                eb, stop2 = self.parse_body({"endif"})
                if stop2 is None:
                    raise TemplateError("Unclosed {% else %} block")
                self.pos += 1
                else_body = tuple(eb)
                break
            else:  # endif
                break
        return IfNode(tuple(branches), else_body)

    def _parse_for(self, tag: str) -> ForNode:
        m = _FOR_RE.match(tag)
        if not m:
            raise TemplateError(f"Invalid for tag: {tag!r}")
        target, iter_expr = m.group(1), m.group(2).strip()
        body, stop = self.parse_body({"else", "endfor"})
        if stop is None:
            raise TemplateError("Unclosed {% for %} block")
        self.pos += 1
        else_body: tuple[Any, ...] = ()
        if stop.split(None, 1)[0] == "else":
            eb, stop2 = self.parse_body({"endfor"})
            if stop2 is None:
                raise TemplateError("Unclosed {% for ... else %} block")
            self.pos += 1
            else_body = tuple(eb)
        return ForNode(target, iter_expr, tuple(body), else_body)

    def _parse_macro(self, tag: str) -> MacroNode:
        m = _MACRO_RE.match(tag)
        if not m:
            raise TemplateError(f"Invalid macro tag: {tag!r}")
        mname = m.group(1)
        raw_params = m.group(2).strip()
        params: list[tuple[str, str | None]] = []
        if raw_params:
            for item in _split_top_level(raw_params, ","):
                if "=" in item:
                    pn, pd = item.split("=", 1)
                    params.append((pn.strip(), pd.strip()))
                else:
                    params.append((item.strip(), None))
        body, stop = self.parse_body({"endmacro"})
        if stop is None:
            raise TemplateError(f"Unclosed macro {mname!r}")
        self.pos += 1
        return MacroNode(mname, tuple(params), tuple(body))


def parse_template(source: str) -> TemplateAST:
    tokens = lex_template(source)
    p = _Parser(tokens)
    nodes, trailing = p.parse_body(set())
    if trailing is not None:
        raise TemplateError(f"Unexpected closing tag: {trailing!r}")
    return TemplateAST(tuple(nodes))
''',
    "jinjax/filters.py": r'''from __future__ import annotations
from typing import Any, Callable
from .markup import Markup, escape_html


def _f_upper(v: Any) -> str:
    return str(v).upper()


def _f_lower(v: Any) -> str:
    return str(v).lower()


def _f_trim(v: Any) -> str:
    return str(v).strip()


def _f_length(v: Any) -> int:
    return len(v)


def _f_default(v: Any, default_val: Any = "", boolean: bool = False) -> Any:
    if boolean:
        return v if v else default_val
    return default_val if v is None else v


def _f_join(v: Any, sep: str = "") -> str:
    return str(sep).join(str(x) for x in v)


def _f_safe(v: Any) -> Markup:
    return Markup(str(v))


def _f_escape(v: Any) -> Markup:
    return Markup(escape_html(v))


def _f_replace(v: Any, old: str, new: str) -> str:
    return str(v).replace(str(old), str(new))


DEFAULT_FILTERS: dict[str, Callable[..., Any]] = {
    "upper": _f_upper,
    "lower": _f_lower,
    "trim": _f_trim,
    "length": _f_length,
    "default": _f_default,
    "join": _f_join,
    "safe": _f_safe,
    "escape": _f_escape,
    "replace": _f_replace,
}
''',
    "jinjax/runtime.py": r'''from __future__ import annotations
import ast
from typing import Any, Callable
from .ast_nodes import (
    BlockNode,
    ExtendsNode,
    ForNode,
    IfNode,
    IncludeNode,
    MacroNode,
    SetNode,
    TemplateAST,
    TextNode,
    VarNode,
)
from .filters import DEFAULT_FILTERS
from .lexer import TemplateError
from .markup import Markup, escape_html
from .parser import _split_top_level, parse_template


class DictLoader:
    def __init__(self, templates: dict[str, str]) -> None:
        self.templates = dict(templates)

    def get_source(self, name: str) -> str:
        if name not in self.templates:
            raise TemplateError(f"Template not found: {name!r}")
        return self.templates[name]


class _Scope:
    """Lexical scope chain: reads walk outward, `set` writes to current frame only."""

    def __init__(self, initial: dict[str, Any] | None = None, parent: _Scope | None = None) -> None:
        self.frame: dict[str, Any] = dict(initial or {})
        self.parent = parent

    def push(self, extra: dict[str, Any] | None = None) -> _Scope:
        return _Scope(extra, parent=self)

    def get(self, name: str) -> Any:
        cur: _Scope | None = self
        while cur is not None:
            if name in cur.frame:
                return cur.frame[name]
            cur = cur.parent
        return None

    def set_local(self, name: str, val: Any) -> None:
        self.frame[name] = val

    def to_dict(self) -> dict[str, Any]:
        chain = []
        cur: _Scope | None = self
        while cur is not None:
            chain.append(cur.frame)
            cur = cur.parent
        merged: dict[str, Any] = {}
        for fr in reversed(chain):
            merged.update(fr)
        return merged


class _LoopContext:
    def __init__(self, index0: int, length: int) -> None:
        self.index0 = index0
        self.index = index0 + 1
        self.revindex = length - index0
        self.revindex0 = length - index0 - 1
        self.first = index0 == 0
        self.last = index0 == length - 1
        self.length = length

    def cycle(self, *items: Any) -> Any:
        return items[self.index0 % len(items)]


class _AttrDictWrapper:
    """Allows Jinja-style `obj.field` access on dicts as well as regular attributes."""

    def __init__(self, obj: Any) -> None:
        self._obj = obj


def _eval_python_ast(node: ast.AST, env_map: dict[str, Any]) -> Any:
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        return env_map.get(node.id)
    if isinstance(node, ast.List):
        return [_eval_python_ast(e, env_map) for e in node.elts]
    if isinstance(node, ast.Tuple):
        return tuple(_eval_python_ast(e, env_map) for e in node.elts)
    if isinstance(node, ast.Dict):
        return {
            _eval_python_ast(k, env_map): _eval_python_ast(v, env_map)
            for k, v in zip(node.keys, node.values)
            if k is not None
        }
    if isinstance(node, ast.Attribute):
        obj = _eval_python_ast(node.value, env_map)
        if obj is None:
            return None
        if isinstance(obj, dict) and node.attr in obj:
            return obj[node.attr]
        return getattr(obj, node.attr, None)
    if isinstance(node, ast.Subscript):
        obj = _eval_python_ast(node.value, env_map)
        key = _eval_python_ast(node.slice, env_map)
        return obj[key]
    if isinstance(node, ast.UnaryOp):
        v = _eval_python_ast(node.operand, env_map)
        if isinstance(node.op, ast.Not):
            return not v
        if isinstance(node.op, ast.USub):
            return -v
        if isinstance(node.op, ast.UAdd):
            return +v
    if isinstance(node, ast.BoolOp):
        if isinstance(node.op, ast.And):
            res: Any = True
            for val in node.values:
                res = _eval_python_ast(val, env_map)
                if not res:
                    return res
            return res
        if isinstance(node.op, ast.Or):
            res = False
            for val in node.values:
                res = _eval_python_ast(val, env_map)
                if res:
                    return res
            return res
    if isinstance(node, ast.BinOp):
        l = _eval_python_ast(node.left, env_map)
        r = _eval_python_ast(node.right, env_map)
        if isinstance(node.op, ast.Add):
            return l + r
        if isinstance(node.op, ast.Sub):
            return l - r
        if isinstance(node.op, ast.Mult):
            return l * r
        if isinstance(node.op, ast.Div):
            return l / r
        if isinstance(node.op, ast.FloorDiv):
            return l // r
        if isinstance(node.op, ast.Mod):
            return l % r
    if isinstance(node, ast.Compare):
        left = _eval_python_ast(node.left, env_map)
        for op, comp in zip(node.ops, node.comparators):
            right = _eval_python_ast(comp, env_map)
            ok = False
            if isinstance(op, ast.Eq):
                ok = left == right
            elif isinstance(op, ast.NotEq):
                ok = left != right
            elif isinstance(op, ast.Lt):
                ok = left < right
            elif isinstance(op, ast.LtE):
                ok = left <= right
            elif isinstance(op, ast.Gt):
                ok = left > right
            elif isinstance(op, ast.GtE):
                ok = left >= right
            elif isinstance(op, ast.In):
                ok = left in right
            elif isinstance(op, ast.NotIn):
                ok = left not in right
            elif isinstance(op, ast.Is):
                ok = left is right
            elif isinstance(op, ast.IsNot):
                ok = left is not right
            if not ok:
                return False
            left = right
        return True
    if isinstance(node, ast.IfExp):
        return (
            _eval_python_ast(node.body, env_map)
            if _eval_python_ast(node.test, env_map)
            else _eval_python_ast(node.orelse, env_map)
        )
    if isinstance(node, ast.Call):
        fn = _eval_python_ast(node.func, env_map)
        if not callable(fn):
            raise TemplateError(f"Object is not callable in template expression")
        args = [_eval_python_ast(a, env_map) for a in node.args]
        kwargs = {kw.arg: _eval_python_ast(kw.value, env_map) for kw in node.keywords if kw.arg is not None}
        return fn(*args, **kwargs)
    raise TemplateError(f"Unsupported expression construct: {type(node).__name__}")


class Environment:
    """Jinja-like rendering engine with multi-level extends/super(), macros, scoping, and HTML autoescape."""

    def __init__(
        self,
        loader: DictLoader | None = None,
        *,
        autoescape: bool = True,
        filters: dict[str, Callable[..., Any]] | None = None,
    ) -> None:
        self.loader = loader or DictLoader({})
        self.autoescape = autoescape
        self.filters = dict(DEFAULT_FILTERS)
        if filters:
            self.filters.update(filters)

    def eval_expr(self, expr: str, scope: _Scope) -> Any:
        # Split pipe filters (`val | upper | replace('a', 'b')`) at top level
        stages = _split_top_level(expr, "|")
        if not stages:
            return None
        env_map = scope.to_dict()
        tree = ast.parse(stages[0], mode="eval")
        val = _eval_python_ast(tree.body, env_map)

        for flt in stages[1:]:
            flt_expr = flt.strip()
            if "(" in flt_expr and flt_expr.endswith(")"):
                fname, raw_args = flt_expr.split("(", 1)
                fname = fname.strip()
                call_ast = ast.parse(f"_f({raw_args}", mode="eval").body
                assert isinstance(call_ast, ast.Call)
                args = [_eval_python_ast(a, env_map) for a in call_ast.args]
                kwargs = {kw.arg: _eval_python_ast(kw.value, env_map) for kw in call_ast.keywords if kw.arg}
            else:
                fname, args, kwargs = flt_expr, [], {}
            fn = self.filters.get(fname)
            if fn is None:
                raise TemplateError(f"Unknown template filter: {fname!r}")
            val = fn(val, *args, **kwargs)
        return val

    def _collect_blocks(self, nodes: tuple[Any, ...], out: dict[str, BlockNode]) -> None:
        for n in nodes:
            if isinstance(n, BlockNode):
                out[n.name] = n
                self._collect_blocks(n.body, out)
            elif isinstance(n, IfNode):
                for _, b in n.branches:
                    self._collect_blocks(b, out)
                self._collect_blocks(n.else_body, out)
            elif isinstance(n, ForNode):
                self._collect_blocks(n.body, out)
                self._collect_blocks(n.else_body, out)

    def _build_inheritance_chain(self, ast_root: TemplateAST, scope: _Scope) -> tuple[TemplateAST, dict[str, list[BlockNode]]]:
        """Resolve `{% extends %}` chain from child -> ... -> root base, building per-block override stacks."""
        chain: list[TemplateAST] = [ast_root]
        seen_names: set[str] = set()
        cur = ast_root
        while True:
            ext = next((n for n in cur.nodes if isinstance(n, ExtendsNode)), None)
            if ext is None:
                break
            parent_name = str(self.eval_expr(ext.parent_expr, scope))
            if parent_name in seen_names:
                raise TemplateError(f"Circular template inheritance involving {parent_name!r}")
            seen_names.add(parent_name)
            cur = parse_template(self.loader.get_source(parent_name))
            chain.append(cur)

        # chain = [child, mid, base] -> block_stacks[name] = [child_block, mid_block, base_block]
        block_stacks: dict[str, list[BlockNode]] = {}
        for tmpl in chain:
            found: dict[str, BlockNode] = {}
            self._collect_blocks(tmpl.nodes, found)
            for bname, bnode in found.items():
                block_stacks.setdefault(bname, []).append(bnode)
        return chain[-1], block_stacks

    def _make_macro(self, mnode: MacroNode, def_scope: _Scope, block_stacks: dict[str, list[BlockNode]]) -> Callable[..., Markup]:
        def _macro_fn(*args: Any, **kwargs: Any) -> Markup:
            local: dict[str, Any] = {}
            for idx, (pname, def_expr) in enumerate(mnode.params):
                if idx < len(args):
                    local[pname] = args[idx]
                elif pname in kwargs:
                    local[pname] = kwargs[pname]
                elif def_expr is not None:
                    local[pname] = self.eval_expr(def_expr, def_scope)
                else:
                    local[pname] = None
            # Macros run in an isolated child scope of their defining scope (NOT caller's local mutations!)
            m_scope = def_scope.push(local)
            rendered = self._render_nodes(mnode.body, m_scope, block_stacks)
            return Markup(rendered)

        return _macro_fn

    def _render_block_level(
        self,
        bname: str,
        level: int,
        scope: _Scope,
        block_stacks: dict[str, list[BlockNode]],
    ) -> str:
        stack = block_stacks[bname]
        node = stack[level]

        def _super() -> Markup:
            if level + 1 >= len(stack):
                raise TemplateError(f"No parent block for super() in block {bname!r}")
            return Markup(self._render_block_level(bname, level + 1, scope, block_stacks))

        b_scope = scope.push({"super": _super})
        return self._render_nodes(node.body, b_scope, block_stacks)

    def _render_nodes(
        self,
        nodes: tuple[Any, ...],
        scope: _Scope,
        block_stacks: dict[str, list[BlockNode]],
    ) -> str:
        out: list[str] = []
        for n in nodes:
            if isinstance(n, TextNode):
                out.append(n.text)
            elif isinstance(n, VarNode):
                val = self.eval_expr(n.expr, scope)
                if self.autoescape:
                    out.append(escape_html(val))
                else:
                    out.append("" if val is None else str(val))
            elif isinstance(n, SetNode):
                scope.set_local(n.name, self.eval_expr(n.expr, scope))
            elif isinstance(n, MacroNode):
                scope.set_local(n.name, self._make_macro(n, scope, block_stacks))
            elif isinstance(n, IfNode):
                matched = False
                for cond, body in n.branches:
                    if self.eval_expr(cond, scope):
                        out.append(self._render_nodes(body, scope.push(), block_stacks))
                        matched = True
                        break
                if not matched and n.else_body:
                    out.append(self._render_nodes(n.else_body, scope.push(), block_stacks))
            elif isinstance(n, ForNode):
                items = list(self.eval_expr(n.iter_expr, scope) or ())
                if not items:
                    if n.else_body:
                        out.append(self._render_nodes(n.else_body, scope.push(), block_stacks))
                else:
                    for idx, item in enumerate(items):
                        l_scope = scope.push({n.target: item, "loop": _LoopContext(idx, len(items))})
                        out.append(self._render_nodes(n.body, l_scope, block_stacks))
            elif isinstance(n, BlockNode):
                if n.name in block_stacks:
                    out.append(self._render_block_level(n.name, 0, scope, block_stacks))
                else:
                    out.append(self._render_nodes(n.body, scope.push(), block_stacks))
            elif isinstance(n, IncludeNode):
                inc_name = str(self.eval_expr(n.template_expr, scope))
                inc_ast = parse_template(self.loader.get_source(inc_name))
                out.append(self._render_nodes(inc_ast.nodes, scope.push(), {}))
            elif isinstance(n, ExtendsNode):
                continue
        return "".join(out)

    def render_string(self, source: str, context: dict[str, Any] | None = None) -> str:
        ast_root = parse_template(source)
        scope = _Scope(context)
        # Pre-register top-level macros/sets in child template before jumping to base template
        has_extends = any(isinstance(n, ExtendsNode) for n in ast_root.nodes)
        if has_extends:
            base_ast, block_stacks = self._build_inheritance_chain(ast_root, scope)
            for n in ast_root.nodes:
                if isinstance(n, SetNode):
                    scope.set_local(n.name, self.eval_expr(n.expr, scope))
                elif isinstance(n, MacroNode):
                    scope.set_local(n.name, self._make_macro(n, scope, block_stacks))
            return self._render_nodes(base_ast.nodes, scope, block_stacks)
        block_stacks: dict[str, list[BlockNode]] = {}
        found: dict[str, BlockNode] = {}
        self._collect_blocks(ast_root.nodes, found)
        for k, v in found.items():
            block_stacks[k] = [v]
        return self._render_nodes(ast_root.nodes, scope, block_stacks)

    def render_template(self, name: str, context: dict[str, Any] | None = None) -> str:
        return self.render_string(self.loader.get_source(name), context)
''',
    "tests/test_smoke.py": r'''from jinjax import Environment


def test_smoke_var_and_if():
    env = Environment()
    out = env.render_string("Hello {{ name }}!{% if ok %} YES{% endif %}", {"name": "World", "ok": True})
    assert out == "Hello World! YES"
''',
}

_HIDDEN_TESTS: dict[str, str] = {
    "tests/test_hidden.py": r'''import pytest
from jinjax import DictLoader, Environment, Markup, TemplateError


def test_autoescape_markup_and_safe_filter():
    env = Environment(autoescape=True)
    out = env.render_string("{{ raw }}|{{ raw | safe }}|{{ m }}", {"raw": "<b>x&y</b>", "m": Markup("<i>ok</i>")})
    assert out == "&lt;b&gt;x&amp;y&lt;/b&gt;|<b>x&y</b>|<i>ok</i>"


def test_multilevel_inheritance_and_super():
    loader = DictLoader({
        "base.html": "HEAD:[{% block title %}Base{% endblock %}] BODY:[{% block body %}B0{% endblock %}]",
        "mid.html": "{% extends 'base.html' %}{% block title %}{{ super() }}-Mid{% endblock %}{% block body %}M1({{ super() }}){% endblock %}",
        "child.html": "{% extends 'mid.html' %}{% block title %}{{ super() }}-Child{% endblock %}",
    })
    env = Environment(loader)
    assert env.render_template("child.html") == "HEAD:[Base-Mid-Child] BODY:[M1(B0)]"


def test_macro_defaults_scoping_and_autoescape():
    env = Environment(autoescape=True)
    src = (
        "{% set x = 'outer' %}"
        "{% macro badge(label, cls='info') %}{% set x = 'inner' %}<span class=\"{{ cls }}\">{{ label }}:{{ x }}</span>{% endmacro %}"
        "{{ badge('<hi>') }}-{{ x }}-{{ badge('ok', 'warn') }}"
    )
    assert env.render_string(src) == '<span class="info">&lt;hi&gt;:inner</span>-outer-<span class="warn">ok:inner</span>'


def test_for_loop_context_else_and_scoping():
    env = Environment()
    src = (
        "{% set x = 1 %}"
        "{% for it in items %}{% set x = 99 %}{{ loop.index }}:{{ it }}({{ loop.cycle('o', 'e') }}){% if not loop.last %},{% endif %}{% else %}EMPTY{% endfor %}"
        "|x={{ x }}"
    )
    assert env.render_string(src, {"items": ["a", "b", "c"]}) == "1:a(o),2:b(e),3:c(o)|x=1"
    assert env.render_string(src, {"items": []}) == "EMPTY|x=1"


def test_whitespace_trimming_comments_and_filters():
    env = Environment()
    src = "A   {%- if true -%}   {{ '  hi  ' | trim | upper | replace('I', 'O') }}   {%- endif -%}   B{# ignore #}"
    assert env.render_string(src, {"true": True}) == "AHOB"
    assert env.render_string("{{ items | join(', ') }}|{{ missing | default('N/A') }}", {"items": [1, 2, 3], "missing": None}) == "1, 2, 3|N/A"
    assert env.render_string("{{ 'a|b' | replace('|', ':') }}") == "a:b"


def test_include_and_circular_inheritance():
    loader = DictLoader({
        "part.html": "[{{ user.name }}]",
        "main.html": "Hi {% include 'part.html' %}!",
        "c1.html": "{% extends 'c2.html' %}",
        "c2.html": "{% extends 'c1.html' %}",
    })
    env = Environment(loader)
    assert env.render_template("main.html", {"user": {"name": "Ada"}}) == "Hi [Ada]!"
    with pytest.raises(TemplateError):
        env.render_template("c1.html")
''',
}

REPO_TEMPLATE_ENGINE = HardRepoBlueprint(
    repo_id="template_engine",
    split="train",
    summary="Jinja-like template engine with lexer/whitespace trimming, multi-level extends/super(), macros, lexical scoping, pipe filters, and HTML autoescaping",
    files=_FILES,
    hidden_tests=_HIDDEN_TESTS,
    tasks=(
        HardTaskSpec(
            task_id="tpl_01_autoescape_and_markup_safe",
            kind="compound_bug",
            category="autoescape",
            title="Autoescape fails to escape quotes/ampersands and double-escapes Markup / | safe values",
            description=(
                "HTML autoescaping across `jinjax/markup.py` and `jinjax/filters.py` has two defects:\n"
                "1. `escape_html` does not preserve `Markup` instances (causing `{{ raw | safe }}` and `Markup(...)` "
                "to be HTML-escaped anyway) and skips escaping `&` before `<`/`>`.\n"
                "2. The `safe` filter returns a plain `str` instead of `Markup`.\n\n"
                "Fix `escape_html` and `_f_safe` across `markup.py` and `filters.py`."
            ),
            mutations=(
                ("jinjax/markup.py", "    if isinstance(value, Markup):\n        return str(value)", "    pass"),
                ("jinjax/filters.py", "def _f_safe(v: Any) -> Markup:\n    return Markup(str(v))", "def _f_safe(v: Any) -> Markup:\n    return str(v)  # type: ignore[return-value]"),
            ),
        ),
        HardTaskSpec(
            task_id="tpl_02_multilevel_inheritance_and_super",
            kind="feature_impl",
            category="inheritance",
            title="Implement multi-level {% extends %} chain resolution and {{ super() }} rendering",
            description=(
                "Implement multi-level template inheritance across `jinjax/runtime.py`:\n"
                "1. Walk `{% extends %}` recursively from child -> parent -> grandparent (detecting circular extends "
                "and raising `TemplateError`), collecting per-block override stacks `[child, mid, base]`.\n"
                "2. Render the root base template while substituting each `{% block name %}` with the most-derived "
                "override, binding `super()` inside each block to render the next level down in the stack as safe `Markup`!"
            ),
            mutations=(
                ("jinjax/runtime.py", "        def _super() -> Markup:\n            if level + 1 >= len(stack):\n                raise TemplateError(f\"No parent block for super() in block {bname!r}\")\n            return Markup(self._render_block_level(bname, level + 1, scope, block_stacks))", "        def _super() -> Markup:\n            return Markup(\"\")"),
                ("jinjax/runtime.py", "            if parent_name in seen_names:\n                raise TemplateError(f\"Circular template inheritance involving {parent_name!r}\")\n            seen_names.add(parent_name)\n            cur = parse_template(self.loader.get_source(parent_name))\n            chain.append(cur)", "            cur = parse_template(self.loader.get_source(parent_name))\n            chain.append(cur)\n            break"),
            ),
        ),
        HardTaskSpec(
            task_id="tpl_03_macro_defaults_and_safe_return",
            kind="compound_bug",
            category="macros",
            title="Macros ignore default arguments, leak local {% set %} to caller, and get HTML-escaped on call",
            description=(
                "Three macro execution bugs in `jinjax/runtime.py`:\n"
                "1. Calling a macro without optional arguments leaves parameters as `None` instead of evaluating their default expressions.\n"
                "2. `{% set %}` inside a macro overwrites variables in the outer caller scope instead of staying isolated.\n"
                "3. Macro return values are returned as plain `str` instead of `Markup`, causing HTML tags rendered inside "
                "the macro to be double-escaped when invoked via `{{ badge(...) }}`.\n\n"
                "Fix `_make_macro` in `jinjax/runtime.py`."
            ),
            mutations=(
                ("jinjax/runtime.py", "                elif def_expr is not None:\n                    local[pname] = self.eval_expr(def_expr, def_scope)", "                elif False:\n                    local[pname] = None"),
                ("jinjax/runtime.py", "            # Macros run in an isolated child scope of their defining scope (NOT caller's local mutations!)\n            m_scope = def_scope.push(local)\n            rendered = self._render_nodes(mnode.body, m_scope, block_stacks)\n            return Markup(rendered)", "            for k, v in local.items():\n                def_scope.set_local(k, v)\n            rendered = self._render_nodes(mnode.body, def_scope, block_stacks)\n            return rendered  # type: ignore[return-value]"),
            ),
        ),
        HardTaskSpec(
            task_id="tpl_04_for_loop_context_else_and_isolation",
            kind="compound_bug",
            category="loops_scoping",
            title="For-loop leaks {% set %} outside loop, skips {% else %} on empty iterable, and breaks loop.last/cycle",
            description=(
                "Loop execution in `jinjax/runtime.py` has three bugs:\n"
                "1. `{% set x = 99 %}` inside a `{% for %}` mutates outer `x` instead of being scoped to the iteration.\n"
                "2. `{% else %}` branch does not render when iterating over an empty list.\n"
                "3. `loop.last` and `loop.cycle(...)` are wrong on multi-item iterations.\n\n"
                "Fix `_LoopContext` and `ForNode` rendering in `jinjax/runtime.py`."
            ),
            mutations=(
                ("jinjax/runtime.py", "        self.last = index0 == length - 1", "        self.last = index0 == length"),
                ("jinjax/runtime.py", "                if not items:\n                    if n.else_body:\n                        out.append(self._render_nodes(n.else_body, scope.push(), block_stacks))\n                else:\n                    for idx, item in enumerate(items):\n                        l_scope = scope.push({n.target: item, \"loop\": _LoopContext(idx, len(items))})\n                        out.append(self._render_nodes(n.body, l_scope, block_stacks))", "                for idx, item in enumerate(items):\n                    scope.set_local(n.target, item)\n                    scope.set_local(\"loop\", _LoopContext(idx, len(items)))\n                    out.append(self._render_nodes(n.body, scope, block_stacks))"),
            ),
        ),
        HardTaskSpec(
            task_id="tpl_05_whitespace_trimming_and_comments",
            kind="feature_impl",
            category="lexer",
            title="Implement {%- / -%} whitespace stripping and {# ... #} comment stripping in lex_template",
            description=(
                "Implement whitespace trim markers and comment stripping in `jinjax/lexer.py`:\n"
                "1. Recognize `{# ... #}` comments and omit them from the emitted token stream.\n"
                "2. Recognize leading `-` (`{%-`, `{{-`, `{#-`) to `rstrip()` the immediately preceding `TEXT` token, "
                "and trailing `-` (`-%}`, `-}}`, `-#}`) to `lstrip()` the immediately following `TEXT` token."
            ),
            mutations=(
                ("jinjax/lexer.py", "        strip_l = inner.startswith(\"-\")\n        if strip_l:\n            inner = inner[1:]\n        strip_r = inner.endswith(\"-\")\n        if strip_r:\n            inner = inner[:-1]", "        strip_l = False\n        strip_r = False"),
                ("jinjax/lexer.py", "    for i, tok in enumerate(tokens):\n        if tok.strip_left and i > 0 and tokens[i - 1].kind == \"TEXT\":\n            tokens[i - 1] = Token(\"TEXT\", tokens[i - 1].value.rstrip())\n        if tok.strip_right and i + 1 < len(tokens) and tokens[i + 1].kind == \"TEXT\":\n            tokens[i + 1] = Token(\"TEXT\", tokens[i + 1].value.lstrip())", "    pass"),
            ),
        ),
        HardTaskSpec(
            task_id="tpl_06_chained_pipe_filters_and_args",
            kind="feature_impl",
            category="filters",
            title="Implement chained pipe filters with positional/keyword arguments in Environment.eval_expr",
            description=(
                "Complete pipe filter evaluation in `jinjax/runtime.py` (`eval_expr`):\n"
                "1. Split expressions by top-level `|` (respecting quotes/parentheses).\n"
                "2. Apply each filter sequentially left-to-right, parsing optional filter arguments such as "
                "`| replace('I', 'O')`, `| join(', ')`, `| default('N/A')` and passing the piped value as the first arg.\n"
                "3. Raise `TemplateError` for unknown filter names."
            ),
            mutations=(
                ("jinjax/runtime.py", "        for flt in stages[1:]:\n            flt_expr = flt.strip()\n            if \"(\" in flt_expr and flt_expr.endswith(\")\"):\n                fname, raw_args = flt_expr.split(\"(\", 1)\n                fname = fname.strip()\n                call_ast = ast.parse(f\"_f({raw_args}\", mode=\"eval\").body\n                assert isinstance(call_ast, ast.Call)\n                args = [_eval_python_ast(a, env_map) for a in call_ast.args]\n                kwargs = {kw.arg: _eval_python_ast(kw.value, env_map) for kw in call_ast.keywords if kw.arg}\n            else:\n                fname, args, kwargs = flt_expr, [], {}\n            fn = self.filters.get(fname)\n            if fn is None:\n                raise TemplateError(f\"Unknown template filter: {fname!r}\")\n            val = fn(val, *args, **kwargs)", "        for flt in stages[1:]:\n            fn = self.filters.get(flt.strip())\n            if fn is not None:\n                val = fn(val)"),
            ),
        ),
        HardTaskSpec(
            task_id="tpl_07_dict_attr_access_and_include",
            kind="compound_bug",
            category="runtime",
            title="Jinja dot-attribute access fails on dicts and {% include %} ignores current scope",
            description=(
                "Two runtime bugs in `jinjax/runtime.py`:\n"
                "1. Accessing dictionary keys via dot syntax (`user.name`) returns `None` because `_eval_python_ast` "
                "only calls `getattr()` and doesn't check dict keys.\n"
                "2. `{% include 'part.html' %}` renders with an empty scope instead of inheriting the current scope.\n\n"
                "Fix dict attribute lookup and `IncludeNode` rendering in `jinjax/runtime.py`."
            ),
            mutations=(
                ("jinjax/runtime.py", "        if isinstance(obj, dict) and node.attr in obj:\n            return obj[node.attr]", "        pass"),
                ("jinjax/runtime.py", "                out.append(self._render_nodes(inc_ast.nodes, scope.push(), {}))", "                out.append(self._render_nodes(inc_ast.nodes, _Scope(), {}))"),
            ),
        ),
        HardTaskSpec(
            task_id="tpl_08_scope_chain_merge_precedence",
            kind="compound_bug",
            category="scoping",
            title="Inner lexical scope shadowed by outer scope variables in expressions",
            description=(
                "`_Scope.to_dict()` merges scope frames in inner-to-outer order, causing outer variables to overwrite "
                "inner variables (e.g. `{% set x = 'inner' %}` or `loop` variables get masked by outer `x`).\n\n"
                "Fix `_Scope.to_dict()` in `jinjax/runtime.py`."
            ),
            mutations=(
                ("jinjax/runtime.py", "        for fr in reversed(chain):\n            merged.update(fr)", "        for fr in chain:\n            merged.update(fr)"),
            ),
        ),
        HardTaskSpec(
            task_id="tpl_09_macro_parser_default_args",
            kind="compound_bug",
            category="parser",
            title="Macro parser splits commas inside quoted default strings and drops default expressions",
            description=(
                "In `jinjax/parser.py`, `_parse_macro` fails to parse default parameter expressions (`cls='info'`) "
                "and splits naively on `,`.\n\n"
                "Fix `_parse_macro` in `jinjax/parser.py`."
            ),
            mutations=(
                ("jinjax/parser.py", "            for item in _split_top_level(raw_params, \",\"):\n                if \"=\" in item:\n                    pn, pd = item.split(\"=\", 1)\n                    params.append((pn.strip(), pd.strip()))\n                else:\n                    params.append((item.strip(), None))", "            for item in raw_params.split(\",\"):\n                params.append((item.split(\"=\", 1)[0].strip(), None))"),
            ),
        ),
        HardTaskSpec(
            task_id="tpl_10_for_else_parser_and_cycle",
            kind="compound_bug",
            category="parser_loops",
            title="For-loop parser rejects {% else %} branch and loop.cycle crashes or shifts index",
            description=(
                "Two loop defects across `jinjax/parser.py` and `jinjax/runtime.py`:\n"
                "1. `_parse_for` does not stop on `else`, raising `Unknown block tag: 'else'` when `{% for ... %}{% else %}{% endfor %}` is parsed.\n"
                "2. `_LoopContext.cycle` uses `index` (1-based) instead of `index0` (0-based), shifting the cycle pattern.\n\n"
                "Fix `_parse_for` and `_LoopContext.cycle`."
            ),
            mutations=(
                ("jinjax/parser.py", "        body, stop = self.parse_body({\"else\", \"endfor\"})", "        body, stop = self.parse_body({\"endfor\"})"),
                ("jinjax/runtime.py", "    def cycle(self, *items: Any) -> Any:\n        return items[self.index0 % len(items)]", "    def cycle(self, *items: Any) -> Any:\n        return items[self.index % len(items)]"),
            ),
        ),
        HardTaskSpec(
            task_id="tpl_11_block_override_stack_order",
            kind="compound_bug",
            category="inheritance",
            title="Template inheritance renders base block instead of child override and breaks child->mid->base super()",
            description=(
                "In `jinjax/runtime.py`, `_build_inheritance_chain` appends blocks in base-first order (so level 0 renders "
                "`base.html` instead of `child.html`) and renders `ast_root` instead of `base_ast`.\n\n"
                "Fix inheritance chain block stacking in `jinjax/runtime.py`."
            ),
            mutations=(
                ("jinjax/runtime.py", "        for tmpl in chain:\n            found: dict[str, BlockNode] = {}\n            self._collect_blocks(tmpl.nodes, found)\n            for bname, bnode in found.items():\n                block_stacks.setdefault(bname, []).append(bnode)", "        for tmpl in reversed(chain):\n            found: dict[str, BlockNode] = {}\n            self._collect_blocks(tmpl.nodes, found)\n            for bname, bnode in found.items():\n                block_stacks.setdefault(bname, []).append(bnode)"),
            ),
        ),
        HardTaskSpec(
            task_id="tpl_12_html_escape_entity_order",
            kind="compound_bug",
            category="autoescape",
            title="escape_html corrupts &amp; into &amp;amp; by escaping & after < and >",
            description=(
                "In `jinjax/markup.py`, `escape_html` replaces `<`/`>` BEFORE `&`, double-escaping `&lt;` into `&amp;lt;` "
                "and forgetting to escape double/single quotes.\n\n"
                "Fix `escape_html` in `jinjax/markup.py`."
            ),
            mutations=(
                ("jinjax/markup.py", "    return (\n        s.replace(\"&\", \"&amp;\")\n        .replace(\"<\", \"&lt;\")\n        .replace(\">\", \"&gt;\")\n        .replace('\"', \"&quot;\")\n        .replace(\"'\", \"&#x27;\")\n    )", "    return s.replace(\"<\", \"&lt;\").replace(\">\", \"&gt;\").replace(\"&\", \"&amp;\")"),
            ),
        ),
        HardTaskSpec(
            task_id="tpl_13_filters_join_default_replace",
            kind="feature_impl",
            category="filters",
            title="Implement join, default, trim, and replace built-in filters in jinjax/filters.py",
            description=(
                "Implement `_f_join(v, sep='')`, `_f_default(v, default_val='', boolean=False)`, `_f_trim(v)`, and "
                "`_f_replace(v, old, new)` in `jinjax/filters.py`:\n"
                "- `join`: join elements coerced to `str` using `sep`.\n"
                "- `default`: return `default_val` when `v is None` (or when `boolean=True` and `not v`).\n"
                "- `trim`: strip leading/trailing whitespace.\n"
                "- `replace`: replace all occurrences of `old` with `new`."
            ),
            mutations=(
                ("jinjax/filters.py", "def _f_default(v: Any, default_val: Any = \"\", boolean: bool = False) -> Any:\n    if boolean:\n        return v if v else default_val\n    return default_val if v is None else v\n\n\ndef _f_join(v: Any, sep: str = \"\") -> str:\n    return str(sep).join(str(x) for x in v)", "def _f_default(v: Any, default_val: Any = \"\", boolean: bool = False) -> Any:\n    return v\n\n\ndef _f_join(v: Any, sep: str = \"\") -> str:\n    return str(v)"),
                ("jinjax/filters.py", "def _f_replace(v: Any, old: str, new: str) -> str:\n    return str(v).replace(str(old), str(new))", "def _f_replace(v: Any, old: str, new: str) -> str:\n    return str(v)"),
            ),
        ),
        HardTaskSpec(
            task_id="tpl_14_nested_block_collection",
            kind="compound_bug",
            category="inheritance",
            title="Blocks defined inside extends templates or nested inside if/block fail to register",
            description=(
                "In `jinjax/runtime.py`, `_collect_blocks` does not recurse into nested blocks or control-flow nodes, "
                "and `render_string` fails to check for `ExtendsNode` before rendering.\n\n"
                "Fix `_collect_blocks` and `ExtendsNode` dispatch in `jinjax/runtime.py`."
            ),
            mutations=(
                ("jinjax/runtime.py", "        has_extends = any(isinstance(n, ExtendsNode) for n in ast_root.nodes)", "        has_extends = False"),
            ),
        ),
        HardTaskSpec(
            task_id="tpl_15_comment_tag_lexing",
            kind="compound_bug",
            category="lexer",
            title="Template {# comments #} leak into rendered HTML and unclosed tags are not detected",
            description=(
                "In `jinjax/lexer.py`, `{# ... #}` comments are emitted literally as text instead of being stripped, "
                "and `strip_left`/`strip_right` on `{%-` / `-%}` is swapped.\n\n"
                "Fix comment handling and strip directions in `jinjax/lexer.py`."
            ),
            mutations=(
                ("jinjax/lexer.py", "        for opener, closer, kind in ((\"{{\", \"}}\", \"VAR\"), (\"{%\", \"%}\", \"BLOCK\"), (\"{#\", \"#}\", \"COMMENT\")):", "        for opener, closer, kind in ((\"{{\", \"}}\", \"VAR\"), (\"{%\", \"%}\", \"BLOCK\")):"),
                ("jinjax/lexer.py", "        if tok.strip_left and i > 0 and tokens[i - 1].kind == \"TEXT\":\n            tokens[i - 1] = Token(\"TEXT\", tokens[i - 1].value.rstrip())\n        if tok.strip_right and i + 1 < len(tokens) and tokens[i + 1].kind == \"TEXT\":\n            tokens[i + 1] = Token(\"TEXT\", tokens[i + 1].value.lstrip())", "        if tok.strip_left and i > 0 and tokens[i - 1].kind == \"TEXT\":\n            tokens[i - 1] = Token(\"TEXT\", tokens[i - 1].value.lstrip())\n        if tok.strip_right and i + 1 < len(tokens) and tokens[i + 1].kind == \"TEXT\":\n            tokens[i + 1] = Token(\"TEXT\", tokens[i + 1].value.rstrip())"),
            ),
        ),
        HardTaskSpec(
            task_id="tpl_16_split_top_level_quotes",
            kind="compound_bug",
            category="parser",
            title="Pipe/comma splitting breaks when filter args contain quoted commas or pipes",
            description=(
                "`_split_top_level` in `jinjax/parser.py` ignores nested parentheses and quotes, breaking expressions "
                "like `{{ '  hi  ' | replace('I', 'O') }}` or `{{ items | join(', ') }}`.\n\n"
                "Fix quote and bracket depth tracking in `_split_top_level`."
            ),
            mutations=(
                ("jinjax/parser.py", "        elif ch == sep and depth == 0:\n            parts.append(\"\".join(buf).strip())\n            buf = []", "        elif ch == sep:\n            parts.append(\"\".join(buf).strip())\n            buf = []"),
                ("jinjax/parser.py", "        if quote:\n            buf.append(ch)\n            if ch == quote:\n                quote = None", "        if False:\n            buf.append(ch)"),
            ),
        ),
        HardTaskSpec(
            task_id="tpl_17_unary_not_and_comparison_eval",
            kind="compound_bug",
            category="expressions",
            title="Unary `not` in {% if not loop.last %} evaluates wrongly and chained comparisons break",
            description=(
                "In `jinjax/runtime.py`, `_eval_python_ast` fails to invert `ast.Not` (returning truthy instead of negated) "
                "and mishandles `ast.Call` keyword arguments.\n\n"
                "Fix `_eval_python_ast` in `jinjax/runtime.py`."
            ),
            mutations=(
                ("jinjax/runtime.py", "        if isinstance(node.op, ast.Not):\n            return not v", "        if isinstance(node.op, ast.Not):\n            return bool(v)"),
                ("jinjax/runtime.py", "        kwargs = {kw.arg: _eval_python_ast(kw.value, env_map) for kw in node.keywords if kw.arg is not None}", "        kwargs = {}"),
            ),
        ),
        HardTaskSpec(
            task_id="tpl_18_include_and_extends_parser_tags",
            kind="feature_impl",
            category="parser_runtime",
            title="Implement {% include %} and {% set %} parsing and scoped execution",
            description=(
                "Wire `{% include expr %}` and `{% set name = expr %}` across `jinjax/parser.py` and `jinjax/runtime.py`:\n"
                "1. Parse `{% include 'part.html' %}` into `IncludeNode` and `{% set x = expr %}` into `SetNode`.\n"
                "2. Evaluate `SetNode` in the current local scope frame ONLY (never mutating parent frames) and evaluate "
                "`IncludeNode` by loading and rendering the referenced template in a pushed child scope."
            ),
            mutations=(
                ("jinjax/parser.py", "            elif head == \"include\":\n                nodes.append(IncludeNode(tag[7:].strip()))\n            elif head == \"set\":\n                m = _SET_RE.match(tag)\n                if not m:\n                    raise TemplateError(f\"Invalid set tag: {tag!r}\")\n                nodes.append(SetNode(m.group(1), m.group(2).strip()))", "            elif head == \"include\":\n                raise TemplateError(\"include not implemented\")"),
                ("jinjax/runtime.py", "            elif isinstance(n, IncludeNode):\n                inc_name = str(self.eval_expr(n.template_expr, scope))\n                inc_ast = parse_template(self.loader.get_source(inc_name))\n                out.append(self._render_nodes(inc_ast.nodes, scope.push(), {}))", "            elif isinstance(n, IncludeNode):\n                pass"),
            ),
        ),
    ),
)
