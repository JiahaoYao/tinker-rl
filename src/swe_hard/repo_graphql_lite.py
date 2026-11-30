"""Held-Out Hard SWE Repo 3: `hard_graphql_lite` — GraphQL Query Parser, Schema, Validator & Executor.

7 interconnected source modules (~750 LOC) + passing `tests/test_smoke.py` + 10 genuinely hard
multi-file tasks (5 compound cross-module bugs + 5 multi-file feature specs).
"""

from __future__ import annotations

from swe_hard.schema import HardRepoBlueprint, HardTaskSpec

_FILES: dict[str, str] = {
    "gqllite/__init__.py": (
        "from .lexer import LexError, Token, tokenize\n"
        "from .ast_nodes import (\n"
        "    Document, OperationDef, VariableDef, SelectionSet, FieldNode,\n"
        "    ArgumentNode, DirectiveNode, FragmentDef, FragmentSpread,\n"
        "    InlineFragment, TypeRef, VariableRef, EnumVal,\n"
        ")\n"
        "from .parser import ParseError, parse_query\n"
        "from .schema import (\n"
        "    GraphQLType, ScalarType, EnumType, InputObjectType, InterfaceType,\n"
        "    ObjectType, ListType, NonNullType, FieldDef, ArgDef, Schema,\n"
        "    STRING, INT, FLOAT, BOOLEAN, ID, coerce_input,\n"
        ")\n"
        "from .validator import ValidationError, validate_query\n"
        "from .executor import ExecutionError, ExecutionResult, execute\n\n"
        "__all__ = [\n"
        "    'LexError', 'Token', 'tokenize', 'Document', 'OperationDef', 'VariableDef',\n"
        "    'SelectionSet', 'FieldNode', 'ArgumentNode', 'DirectiveNode', 'FragmentDef',\n"
        "    'FragmentSpread', 'InlineFragment', 'TypeRef', 'VariableRef', 'EnumVal',\n"
        "    'ParseError', 'parse_query', 'GraphQLType', 'ScalarType', 'EnumType',\n"
        "    'InputObjectType', 'InterfaceType', 'ObjectType', 'ListType', 'NonNullType',\n"
        "    'FieldDef', 'ArgDef', 'Schema', 'STRING', 'INT', 'FLOAT', 'BOOLEAN', 'ID',\n"
        "    'coerce_input', 'ValidationError', 'validate_query',\n"
        "    'ExecutionError', 'ExecutionResult', 'execute',\n"
        "]\n"
    ),
    "gqllite/lexer.py": r'''from __future__ import annotations
from dataclasses import dataclass


class LexError(Exception):
    """Raised on invalid GraphQL lexical syntax."""


@dataclass(frozen=True)
class Token:
    kind: str
    value: str
    pos: int


_PUNCT = {
    "{": "LBRACE",
    "}": "RBRACE",
    "(": "LPAREN",
    ")": "RPAREN",
    "[": "LBRACKET",
    "]": "RBRACKET",
    ":": "COLON",
    "=": "EQUALS",
    "@": "AT",
    "$": "DOLLAR",
    "!": "BANG",
}

_ESCAPES = {'"': '"', "\\": "\\", "/": "/", "n": "\n", "t": "\t", "r": "\r"}


def tokenize(source: str) -> list[Token]:
    tokens: list[Token] = []
    i = 0
    n = len(source)
    while i < n:
        ch = source[i]
        if ch in " \t\r\n,":
            i += 1
            continue
        if ch == "#":
            while i < n and source[i] != "\n":
                i += 1
            continue
        if source.startswith("...", i):
            tokens.append(Token("SPREAD", "...", i))
            i += 3
            continue
        if ch in _PUNCT:
            tokens.append(Token(_PUNCT[ch], ch, i))
            i += 1
            continue
        if ch == '"':
            start = i
            i += 1
            chars: list[str] = []
            while i < n and source[i] != '"':
                if source[i] == "\\":
                    i += 1
                    if i >= n or source[i] not in _ESCAPES:
                        raise LexError(f"Invalid escape sequence at pos {i}")
                    chars.append(_ESCAPES[source[i]])
                elif source[i] in ("\n", "\r"):
                    raise LexError(f"Unterminated string literal at pos {start}")
                else:
                    chars.append(source[i])
                i += 1
            if i >= n:
                raise LexError(f"Unterminated string literal at pos {start}")
            i += 1
            tokens.append(Token("STRING", "".join(chars), start))
            continue
        if ch == "-" or ch.isdigit():
            start = i
            if ch == "-":
                i += 1
                if i >= n or not source[i].isdigit():
                    raise LexError(f"Invalid number at pos {start}")
            while i < n and source[i].isdigit():
                i += 1
            is_float = False
            if i < n and source[i] == ".":
                is_float = True
                i += 1
                if i >= n or not source[i].isdigit():
                    raise LexError(f"Invalid float at pos {start}")
                while i < n and source[i].isdigit():
                    i += 1
            tokens.append(Token("FLOAT" if is_float else "INT", source[start:i], start))
            continue
        if ch.isalpha() or ch == "_":
            start = i
            while i < n and (source[i].isalnum() or source[i] == "_"):
                i += 1
            tokens.append(Token("NAME", source[start:i], start))
            continue
        raise LexError(f"Unexpected character {ch!r} at pos {i}")
    tokens.append(Token("EOF", "", n))
    return tokens
''',
    "gqllite/ast_nodes.py": '''from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class VariableRef:
    name: str


@dataclass(frozen=True)
class EnumVal:
    name: str


@dataclass(frozen=True)
class TypeRef:
    name: str | None = None
    of_type: TypeRef | None = None
    is_list: bool = False
    is_non_null: bool = False


@dataclass(frozen=True)
class ArgumentNode:
    name: str
    value: Any


@dataclass(frozen=True)
class DirectiveNode:
    name: str
    arguments: tuple[ArgumentNode, ...] = ()


@dataclass(frozen=True)
class VariableDef:
    name: str
    type_ref: TypeRef
    has_default: bool = False
    default_value: Any = None


@dataclass(frozen=True)
class FieldNode:
    name: str
    alias: str | None = None
    arguments: tuple[ArgumentNode, ...] = ()
    directives: tuple[DirectiveNode, ...] = ()
    selection_set: SelectionSet | None = None

    @property
    def response_key(self) -> str:
        return self.alias or self.name


@dataclass(frozen=True)
class FragmentSpread:
    name: str
    directives: tuple[DirectiveNode, ...] = ()


@dataclass(frozen=True)
class InlineFragment:
    type_condition: str | None
    selection_set: SelectionSet
    directives: tuple[DirectiveNode, ...] = ()


@dataclass(frozen=True)
class SelectionSet:
    selections: tuple[FieldNode | FragmentSpread | InlineFragment, ...]


@dataclass(frozen=True)
class OperationDef:
    op_type: str  # "query" | "mutation"
    name: str | None
    variable_defs: tuple[VariableDef, ...]
    selection_set: SelectionSet


@dataclass(frozen=True)
class FragmentDef:
    name: str
    type_condition: str
    selection_set: SelectionSet


@dataclass(frozen=True)
class Document:
    operations: tuple[OperationDef, ...] = field(default_factory=tuple)
    fragments: dict[str, FragmentDef] = field(default_factory=dict)
''',
    "gqllite/parser.py": '''from __future__ import annotations
from typing import Any
from .ast_nodes import (
    ArgumentNode,
    DirectiveNode,
    Document,
    EnumVal,
    FieldNode,
    FragmentDef,
    FragmentSpread,
    InlineFragment,
    OperationDef,
    SelectionSet,
    TypeRef,
    VariableDef,
    VariableRef,
)
from .lexer import Token, tokenize


class ParseError(Exception):
    """Raised on GraphQL syntax errors."""


class _Parser:
    def __init__(self, tokens: list[Token]) -> None:
        self.tokens = tokens
        self.pos = 0

    def peek(self, offset: int = 0) -> Token:
        idx = min(self.pos + offset, len(self.tokens) - 1)
        return self.tokens[idx]

    def consume(self, kind: str | None = None, value: str | None = None) -> Token:
        tok = self.peek()
        if kind is not None and tok.kind != kind:
            raise ParseError(f"Expected {kind}, got {tok.kind} ({tok.value!r}) at pos {tok.pos}")
        if value is not None and tok.value != value:
            raise ParseError(f"Expected {value!r}, got {tok.value!r} at pos {tok.pos}")
        self.pos += 1
        return tok

    def parse_document(self) -> Document:
        ops: list[OperationDef] = []
        frags: dict[str, FragmentDef] = {}
        while self.peek().kind != "EOF":
            tok = self.peek()
            if tok.kind == "LBRACE":
                sel = self.parse_selection_set()
                ops.append(OperationDef("query", None, (), sel))
            elif tok.kind == "NAME" and tok.value in ("query", "mutation"):
                ops.append(self.parse_operation())
            elif tok.kind == "NAME" and tok.value == "fragment":
                fd = self.parse_fragment_def()
                if fd.name in frags:
                    raise ParseError(f"Duplicate fragment definition: {fd.name}")
                frags[fd.name] = fd
            else:
                raise ParseError(f"Unexpected token {tok.value!r} at pos {tok.pos}")
        return Document(operations=tuple(ops), fragments=frags)

    def parse_operation(self) -> OperationDef:
        op_type = self.consume("NAME").value
        name: str | None = None
        if self.peek().kind == "NAME":
            name = self.consume("NAME").value
        var_defs: list[VariableDef] = []
        if self.peek().kind == "LPAREN":
            self.consume("LPAREN")
            while self.peek().kind != "RPAREN":
                var_defs.append(self.parse_variable_def())
            self.consume("RPAREN")
        sel = self.parse_selection_set()
        return OperationDef(op_type, name, tuple(var_defs), sel)

    def parse_variable_def(self) -> VariableDef:
        self.consume("DOLLAR")
        vname = self.consume("NAME").value
        self.consume("COLON")
        tref = self.parse_type_ref()
        has_default = False
        default_val: Any = None
        if self.peek().kind == "EQUALS":
            self.consume("EQUALS")
            has_default = True
            default_val = self.parse_value(const=True)
        return VariableDef(vname, tref, has_default=has_default, default_value=default_val)

    def parse_type_ref(self) -> TypeRef:
        if self.peek().kind == "LBRACKET":
            self.consume("LBRACKET")
            inner = self.parse_type_ref()
            self.consume("RBRACKET")
            tref = TypeRef(of_type=inner, is_list=True)
        else:
            name = self.consume("NAME").value
            tref = TypeRef(name=name)
        if self.peek().kind == "BANG":
            self.consume("BANG")
            tref = TypeRef(of_type=tref, is_non_null=True)
        return tref

    def parse_fragment_def(self) -> FragmentDef:
        self.consume("NAME", "fragment")
        fname = self.consume("NAME").value
        if fname == "on":
            raise ParseError("Fragment name cannot be 'on'")
        self.consume("NAME", "on")
        type_cond = self.consume("NAME").value
        sel = self.parse_selection_set()
        return FragmentDef(fname, type_cond, sel)

    def parse_selection_set(self) -> SelectionSet:
        self.consume("LBRACE")
        sels: list[FieldNode | FragmentSpread | InlineFragment] = []
        while self.peek().kind != "RBRACE":
            if self.peek().kind == "SPREAD":
                sels.append(self.parse_fragment_or_inline())
            else:
                sels.append(self.parse_field())
        self.consume("RBRACE")
        if not sels:
            raise ParseError("Empty selection set is not allowed")
        return SelectionSet(tuple(sels))

    def parse_fragment_or_inline(self) -> FragmentSpread | InlineFragment:
        self.consume("SPREAD")
        if self.peek().kind == "NAME" and self.peek().value != "on":
            fname = self.consume("NAME").value
            dirs = self.parse_directives()
            return FragmentSpread(fname, dirs)
        type_cond: str | None = None
        if self.peek().kind == "NAME" and self.peek().value == "on":
            self.consume("NAME", "on")
            type_cond = self.consume("NAME").value
        dirs = self.parse_directives()
        sel = self.parse_selection_set()
        return InlineFragment(type_cond, sel, dirs)

    def parse_field(self) -> FieldNode:
        first = self.consume("NAME").value
        alias: str | None = None
        if self.peek().kind == "COLON":
            self.consume("COLON")
            alias = first
            name = self.consume("NAME").value
        else:
            name = first
        args = self.parse_arguments()
        dirs = self.parse_directives()
        sel = self.parse_selection_set() if self.peek().kind == "LBRACE" else None
        return FieldNode(name=name, alias=alias, arguments=args, directives=dirs, selection_set=sel)

    def parse_arguments(self) -> tuple[ArgumentNode, ...]:
        if self.peek().kind != "LPAREN":
            return ()
        self.consume("LPAREN")
        args: list[ArgumentNode] = []
        while self.peek().kind != "RPAREN":
            aname = self.consume("NAME").value
            self.consume("COLON")
            val = self.parse_value(const=False)
            args.append(ArgumentNode(aname, val))
        self.consume("RPAREN")
        return tuple(args)

    def parse_directives(self) -> tuple[DirectiveNode, ...]:
        dirs: list[DirectiveNode] = []
        while self.peek().kind == "AT":
            self.consume("AT")
            dname = self.consume("NAME").value
            dargs = self.parse_arguments()
            dirs.append(DirectiveNode(dname, dargs))
        return tuple(dirs)

    def parse_value(self, *, const: bool) -> Any:
        tok = self.peek()
        if tok.kind == "DOLLAR":
            if const:
                raise ParseError(f"Variables not allowed in constant value at pos {tok.pos}")
            self.consume("DOLLAR")
            return VariableRef(self.consume("NAME").value)
        if tok.kind == "INT":
            self.consume("INT")
            return int(tok.value)
        if tok.kind == "FLOAT":
            self.consume("FLOAT")
            return float(tok.value)
        if tok.kind == "STRING":
            self.consume("STRING")
            return tok.value
        if tok.kind == "NAME":
            self.consume("NAME")
            if tok.value == "true":
                return True
            if tok.value == "false":
                return False
            if tok.value == "null":
                return None
            return EnumVal(tok.value)
        if tok.kind == "LBRACKET":
            self.consume("LBRACKET")
            items = []
            while self.peek().kind != "RBRACKET":
                items.append(self.parse_value(const=const))
            self.consume("RBRACKET")
            return items
        if tok.kind == "LBRACE":
            self.consume("LBRACE")
            obj: dict[str, Any] = {}
            while self.peek().kind != "RBRACE":
                k = self.consume("NAME").value
                self.consume("COLON")
                obj[k] = self.parse_value(const=const)
            self.consume("RBRACE")
            return obj
        raise ParseError(f"Unexpected value token {tok.kind} ({tok.value!r}) at pos {tok.pos}")


def parse_query(source: str) -> Document:
    return _Parser(tokenize(source)).parse_document()
''',
    "gqllite/schema.py": '''from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Callable
from .ast_nodes import EnumVal, TypeRef


class GraphQLType:
    name: str


@dataclass(frozen=True)
class ScalarType(GraphQLType):
    name: str
    coerce_fn: Callable[[Any], Any]


@dataclass(frozen=True)
class EnumType(GraphQLType):
    name: str
    values: tuple[str, ...]


@dataclass(frozen=True)
class ArgDef:
    type: GraphQLType
    has_default: bool = False
    default_value: Any = None


@dataclass(frozen=True)
class InputObjectType(GraphQLType):
    name: str
    fields: dict[str, ArgDef]


@dataclass(frozen=True)
class FieldDef:
    type: GraphQLType
    args: dict[str, ArgDef] = field(default_factory=dict)
    resolver: Callable[..., Any] | None = None


@dataclass(frozen=True)
class InterfaceType(GraphQLType):
    name: str
    fields: dict[str, FieldDef]
    resolve_type: Callable[[Any, Any], str] | None = None


@dataclass(frozen=True)
class ObjectType(GraphQLType):
    name: str
    fields: dict[str, FieldDef]
    interfaces: tuple[InterfaceType, ...] = ()
    is_type_of: Callable[[Any], bool] | None = None


@dataclass(frozen=True)
class ListType(GraphQLType):
    of_type: GraphQLType

    @property
    def name(self) -> str:
        return f"[{self.of_type.name}]"


@dataclass(frozen=True)
class NonNullType(GraphQLType):
    of_type: GraphQLType

    @property
    def name(self) -> str:
        return f"{self.of_type.name}!"


def _coerce_int(v: Any) -> int:
    if isinstance(v, bool) or not isinstance(v, int):
        raise TypeError(f"Expected Int, got {v!r}")
    return v


def _coerce_float(v: Any) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise TypeError(f"Expected Float, got {v!r}")
    return float(v)


def _coerce_str(v: Any) -> str:
    if not isinstance(v, str):
        raise TypeError(f"Expected String, got {v!r}")
    return v


def _coerce_bool(v: Any) -> bool:
    if not isinstance(v, bool):
        raise TypeError(f"Expected Boolean, got {v!r}")
    return v


def _coerce_id(v: Any) -> str:
    if isinstance(v, bool) or not isinstance(v, (str, int)):
        raise TypeError(f"Expected ID, got {v!r}")
    return str(v)


STRING = ScalarType("String", _coerce_str)
INT = ScalarType("Int", _coerce_int)
FLOAT = ScalarType("Float", _coerce_float)
BOOLEAN = ScalarType("Boolean", _coerce_bool)
ID = ScalarType("ID", _coerce_id)


def unwrap_type(t: GraphQLType) -> GraphQLType:
    while isinstance(t, (NonNullType, ListType)):
        t = t.of_type
    return t


def is_input_type_compatible(var_type: GraphQLType, loc_type: GraphQLType, *, has_default: bool = False) -> bool:
    """GraphQL spec check: can a variable of `var_type` be passed into a location expecting `loc_type`?"""
    if isinstance(loc_type, NonNullType):
        if isinstance(var_type, NonNullType):
            return is_input_type_compatible(var_type.of_type, loc_type.of_type)
        if has_default:
            return is_input_type_compatible(var_type, loc_type.of_type)
        return False
    if isinstance(var_type, NonNullType):
        return is_input_type_compatible(var_type.of_type, loc_type)
    if isinstance(loc_type, ListType) and isinstance(var_type, ListType):
        return is_input_type_compatible(var_type.of_type, loc_type.of_type)
    return var_type == loc_type


def coerce_input(value: Any, gql_type: GraphQLType) -> Any:
    """Coerce and validate an input literal or variable value against `gql_type`."""
    if isinstance(gql_type, NonNullType):
        if value is None:
            raise TypeError(f"Non-null type {gql_type.name} cannot be null")
        return coerce_input(value, gql_type.of_type)

    if value is None:
        return None

    if isinstance(gql_type, ListType):
        # GraphQL spec: a single non-list value coerces to a 1-element list!
        items = value if isinstance(value, list) else [value]
        return [coerce_input(item, gql_type.of_type) for item in items]

    if isinstance(gql_type, ScalarType):
        return gql_type.coerce_fn(value)

    if isinstance(gql_type, EnumType):
        raw = value.name if isinstance(value, EnumVal) else value
        if not isinstance(raw, str) or raw not in gql_type.values:
            raise TypeError(f"Invalid enum value {raw!r} for {gql_type.name}")
        return raw

    if isinstance(gql_type, InputObjectType):
        if not isinstance(value, dict):
            raise TypeError(f"Expected input object for {gql_type.name}, got {type(value).__name__}")
        out: dict[str, Any] = {}
        for k in value:
            if k not in gql_type.fields:
                raise TypeError(f"Unknown input field {k!r} on {gql_type.name}")
        for fname, fdef in gql_type.fields.items():
            if fname in value:
                out[fname] = coerce_input(value[fname], fdef.type)
            elif fdef.has_default:
                out[fname] = fdef.default_value
            elif isinstance(fdef.type, NonNullType):
                raise TypeError(f"Missing required input field {fname!r} on {gql_type.name}")
        return out

    raise TypeError(f"Type {gql_type.name} is not a valid input type")


class Schema:
    """GraphQL schema registry with interface-to-implementor indexing and TypeRef resolution."""

    def __init__(
        self,
        query: ObjectType,
        *,
        mutation: ObjectType | None = None,
        types: list[GraphQLType] | None = None,
    ) -> None:
        self.query = query
        self.mutation = mutation
        self.types: dict[str, GraphQLType] = {
            "String": STRING,
            "Int": INT,
            "Float": FLOAT,
            "Boolean": BOOLEAN,
            "ID": ID,
        }
        self._implementors: dict[str, list[ObjectType]] = {}
        seeds: list[GraphQLType] = [query] + ([mutation] if mutation else []) + list(types or [])
        for t in seeds:
            self._register(t)

    def _register(self, t: GraphQLType) -> None:
        base = unwrap_type(t)
        if base.name in self.types:
            return
        self.types[base.name] = base
        if isinstance(base, ObjectType):
            for iface in base.interfaces:
                self._register(iface)
                self._implementors.setdefault(iface.name, []).append(base)
            for fdef in base.fields.values():
                self._register(fdef.type)
                for adef in fdef.args.values():
                    self._register(adef.type)
        elif isinstance(base, InterfaceType):
            for fdef in base.fields.values():
                self._register(fdef.type)
                for adef in fdef.args.values():
                    self._register(adef.type)
        elif isinstance(base, InputObjectType):
            for adef in base.fields.values():
                self._register(adef.type)

    def get_type(self, name: str) -> GraphQLType | None:
        return self.types.get(name)

    def possible_types(self, abstract_or_obj: GraphQLType) -> set[str]:
        if isinstance(abstract_or_obj, ObjectType):
            return {abstract_or_obj.name}
        if isinstance(abstract_or_obj, InterfaceType):
            return {o.name for o in self._implementors.get(abstract_or_obj.name, ())}
        return set()

    def resolve_type_ref(self, ref: TypeRef) -> GraphQLType:
        if ref.is_non_null:
            assert ref.of_type is not None
            return NonNullType(self.resolve_type_ref(ref.of_type))
        if ref.is_list:
            assert ref.of_type is not None
            return ListType(self.resolve_type_ref(ref.of_type))
        assert ref.name is not None
        t = self.get_type(ref.name)
        if t is None:
            raise KeyError(f"Unknown type in schema: {ref.name}")
        return t
''',
    "gqllite/validator.py": '''from __future__ import annotations
from dataclasses import dataclass
from typing import Any
from .ast_nodes import (
    DirectiveNode,
    Document,
    FieldNode,
    FragmentDef,
    FragmentSpread,
    InlineFragment,
    OperationDef,
    SelectionSet,
    VariableRef,
)
from .schema import (
    BOOLEAN,
    GraphQLType,
    InterfaceType,
    NonNullType,
    ObjectType,
    Schema,
    coerce_input,
    is_input_type_compatible,
    unwrap_type,
)


@dataclass(frozen=True)
class ValidationError:
    message: str


def _detect_fragment_cycles(doc: Document, errors: list[ValidationError]) -> None:
    def walk_spreads(ss: SelectionSet) -> list[str]:
        out: list[str] = []
        for s in ss.selections:
            if isinstance(s, FragmentSpread):
                out.append(s.name)
            elif isinstance(s, InlineFragment):
                out.extend(walk_spreads(s.selection_set))
            elif isinstance(s, FieldNode) and s.selection_set is not None:
                out.extend(walk_spreads(s.selection_set))
        return out

    adj = {fname: walk_spreads(fdef.selection_set) for fname, fdef in doc.fragments.items()}
    reported: set[str] = set()

    def dfs(node: str, stack: list[str]) -> None:
        for nxt in adj.get(node, ()):
            if nxt in stack:
                cycle = " -> ".join(stack[stack.index(nxt) :] + [nxt])
                if cycle not in reported:
                    reported.add(cycle)
                    errors.append(ValidationError(f"Fragment cycle detected: {cycle}"))
            elif nxt in adj:
                dfs(nxt, stack + [nxt])

    for fname in doc.fragments:
        dfs(fname, [fname])


def validate_query(schema: Schema, doc: Document) -> list[ValidationError]:
    """Statically validate a parsed GraphQL Document against `schema`."""
    errors: list[ValidationError] = []
    _detect_fragment_cycles(doc, errors)

    # Validate fragment type conditions exist
    for fname, fdef in doc.fragments.items():
        ft = schema.get_type(fdef.type_condition)
        if not isinstance(ft, (ObjectType, InterfaceType)):
            errors.append(ValidationError(f"Fragment {fname!r} targets unknown/non-composite type {fdef.type_condition!r}"))

    for op in doc.operations:
        root_type = schema.query if op.op_type == "query" else schema.mutation
        if root_type is None:
            errors.append(ValidationError(f"Schema does not support {op.op_type}"))
            continue
        var_types: dict[str, tuple[GraphQLType, bool]] = {}
        for vd in op.variable_defs:
            try:
                vt = schema.resolve_type_ref(vd.type_ref)
                var_types[vd.name] = (vt, vd.has_default)
                if vd.has_default and vd.default_value is not None:
                    coerce_input(vd.default_value, vt)
            except Exception as exc:
                errors.append(ValidationError(f"Invalid variable ${vd.name}: {exc}"))
        _validate_selection_set(
            schema,
            doc,
            op.selection_set,
            root_type,
            var_types,
            errors,
            visited_frags=set(),
        )
    return errors


def _validate_directives(
    directives: tuple[DirectiveNode, ...],
    var_types: dict[str, tuple[GraphQLType, bool]],
    errors: list[ValidationError],
) -> None:
    for d in directives:
        if d.name not in ("skip", "include"):
            errors.append(ValidationError(f"Unknown directive @{d.name}"))
            continue
        arg_map = {a.name: a.value for a in d.arguments}
        if "if" not in arg_map:
            errors.append(ValidationError(f"Directive @{d.name} missing required 'if' argument"))
            continue
        val = arg_map["if"]
        if isinstance(val, VariableRef):
            if val.name not in var_types:
                errors.append(ValidationError(f"Undefined variable ${val.name} in @{d.name}"))
            else:
                vt, has_def = var_types[val.name]
                if not is_input_type_compatible(vt, NonNullType(BOOLEAN), has_default=has_def):
                    errors.append(ValidationError(f"Variable ${val.name} in @{d.name} must be Boolean!"))
        elif not isinstance(val, bool):
            errors.append(ValidationError(f"Directive @{d.name} 'if' argument must be Boolean"))


def _validate_value(
    val: Any,
    expected_type: GraphQLType,
    var_types: dict[str, tuple[GraphQLType, bool]],
    errors: list[ValidationError],
    *,
    arg_has_default: bool = False,
) -> None:
    if isinstance(val, VariableRef):
        if val.name not in var_types:
            errors.append(ValidationError(f"Undefined variable ${val.name}"))
            return
        vt, var_has_def = var_types[val.name]
        if not is_input_type_compatible(vt, expected_type, has_default=(var_has_def or arg_has_default)):
            errors.append(
                ValidationError(f"Variable ${val.name} of type {vt.name} is incompatible with {expected_type.name}")
            )
        return
    try:
        coerce_input(val, expected_type)
    except Exception as exc:
        errors.append(ValidationError(str(exc)))


def _validate_selection_set(
    schema: Schema,
    doc: Document,
    sel_set: SelectionSet,
    parent_type: ObjectType | InterfaceType,
    var_types: dict[str, tuple[GraphQLType, bool]],
    errors: list[ValidationError],
    *,
    visited_frags: set[str],
) -> None:
    seen_response_keys: dict[str, tuple[str, tuple[tuple[str, Any], ...]]] = {}
    parent_possible = schema.possible_types(parent_type)

    for sel in sel_set.selections:
        if isinstance(sel, FragmentSpread):
            _validate_directives(sel.directives, var_types, errors)
            fdef = doc.fragments.get(sel.name)
            if fdef is None:
                errors.append(ValidationError(f"Unknown fragment spread: ...{sel.name}"))
                continue
            ft = schema.get_type(fdef.type_condition)
            if isinstance(ft, (ObjectType, InterfaceType)):
                if not (parent_possible & schema.possible_types(ft)):
                    errors.append(
                        ValidationError(
                            f"Fragment {sel.name!r} on {ft.name} cannot be spread on {parent_type.name}"
                        )
                    )
                if sel.name not in visited_frags:
                    _validate_selection_set(
                        schema,
                        doc,
                        fdef.selection_set,
                        ft,
                        var_types,
                        errors,
                        visited_frags=visited_frags | {sel.name},
                    )
        elif isinstance(sel, InlineFragment):
            _validate_directives(sel.directives, var_types, errors)
            target: ObjectType | InterfaceType = parent_type
            if sel.type_condition is not None:
                ft = schema.get_type(sel.type_condition)
                if not isinstance(ft, (ObjectType, InterfaceType)):
                    errors.append(ValidationError(f"Unknown inline fragment type {sel.type_condition!r}"))
                    continue
                if not (parent_possible & schema.possible_types(ft)):
                    errors.append(
                        ValidationError(
                            f"Inline fragment on {ft.name} cannot match {parent_type.name}"
                        )
                    )
                target = ft
            _validate_selection_set(
                schema, doc, sel.selection_set, target, var_types, errors, visited_frags=visited_frags
            )
        elif isinstance(sel, FieldNode):
            _validate_directives(sel.directives, var_types, errors)
            # Check conflicting aliases / same response key with different field name or args
            sig = (sel.name, tuple(sorted((a.name, repr(a.value)) for a in sel.arguments)))
            rk = sel.response_key
            if rk in seen_response_keys and seen_response_keys[rk] != sig:
                errors.append(
                    ValidationError(f"Conflicting field selections for response key {rk!r}")
                )
            else:
                seen_response_keys[rk] = sig

            if sel.name == "__typename":
                if sel.selection_set is not None:
                    errors.append(ValidationError("__typename must not have a selection set"))
                continue
            fdef = parent_type.fields.get(sel.name)
            if fdef is None:
                errors.append(ValidationError(f"Cannot query field {sel.name!r} on type {parent_type.name}"))
                continue

            # Validate arguments
            provided = {a.name: a.value for a in sel.arguments}
            for aname in provided:
                if aname not in fdef.args:
                    errors.append(ValidationError(f"Unknown argument {aname!r} on field {parent_type.name}.{sel.name}"))
            for aname, adef in fdef.args.items():
                if aname in provided:
                    _validate_value(
                        provided[aname], adef.type, var_types, errors, arg_has_default=adef.has_default
                    )
                elif isinstance(adef.type, NonNullType) and not adef.has_default:
                    errors.append(
                        ValidationError(f"Missing required argument {aname!r} on {parent_type.name}.{sel.name}")
                    )

            # Validate composite vs leaf selection set
            named_ret = unwrap_type(fdef.type)
            is_composite = isinstance(named_ret, (ObjectType, InterfaceType))
            if is_composite and sel.selection_set is None:
                errors.append(ValidationError(f"Field {sel.name!r} of type {named_ret.name} must have a selection set"))
            elif not is_composite and sel.selection_set is not None:
                errors.append(ValidationError(f"Leaf field {sel.name!r} of type {named_ret.name} must not have a selection set"))
            elif is_composite and sel.selection_set is not None:
                _validate_selection_set(
                    schema, doc, sel.selection_set, named_ret, var_types, errors, visited_frags=visited_frags
                )
''',
    "gqllite/executor.py": '''from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any
from .ast_nodes import (
    DirectiveNode,
    Document,
    FieldNode,
    FragmentSpread,
    InlineFragment,
    OperationDef,
    SelectionSet,
    VariableRef,
)
from .parser import parse_query
from .schema import (
    EnumType,
    GraphQLType,
    InterfaceType,
    ListType,
    NonNullType,
    ObjectType,
    ScalarType,
    Schema,
    coerce_input,
)
from .validator import validate_query


@dataclass(frozen=True)
class ExecutionError:
    message: str
    path: list[str | int] = field(default_factory=list)


@dataclass
class ExecutionResult:
    data: dict[str, Any] | None
    errors: list[ExecutionError] = field(default_factory=list)


class _NonNullBubble(Exception):
    """Internal control-flow signal to bubble null up to the nearest nullable ancestor."""


def _select_operation(doc: Document, operation_name: str | None) -> OperationDef:
    if not doc.operations:
        raise ValueError("Document contains no operations")
    if operation_name is None:
        if len(doc.operations) > 1:
            raise ValueError("Must provide operation_name when document contains multiple operations")
        return doc.operations[0]
    for op in doc.operations:
        if op.name == operation_name:
            return op
    raise ValueError(f"Unknown operation: {operation_name!r}")


def _coerce_variables(
    schema: Schema,
    op: OperationDef,
    raw_vars: dict[str, Any],
) -> dict[str, Any]:
    coerced: dict[str, Any] = {}
    for vd in op.variable_defs:
        gql_type = schema.resolve_type_ref(vd.type_ref)
        if vd.name not in raw_vars:
            if vd.has_default:
                coerced[vd.name] = coerce_input(vd.default_value, gql_type)
            elif isinstance(gql_type, NonNullType):
                raise TypeError(f"Missing required variable ${vd.name} of type {gql_type.name}")
        else:
            # Explicit value (even if None!) overrides default per GraphQL spec!
            coerced[vd.name] = coerce_input(raw_vars[vd.name], gql_type)
    return coerced


def _eval_value(val: Any, variables: dict[str, Any]) -> Any:
    if isinstance(val, VariableRef):
        return variables.get(val.name)
    if isinstance(val, list):
        return [_eval_value(v, variables) for v in val]
    if isinstance(val, dict):
        return {k: _eval_value(v, variables) for k, v in val.items()}
    return val


def _should_include(directives: tuple[DirectiveNode, ...], variables: dict[str, Any]) -> bool:
    for d in directives:
        arg_map = {a.name: _eval_value(a.value, variables) for a in d.arguments}
        if d.name == "skip" and bool(arg_map.get("if", False)):
            return False
        if d.name == "include" and not bool(arg_map.get("if", True)):
            return False
    return True


def _does_type_match(schema: Schema, runtime_obj_type: ObjectType, type_cond: str | None) -> bool:
    if type_cond is None:
        return True
    cond_type = schema.get_type(type_cond)
    if cond_type is None:
        return False
    return runtime_obj_type.name in schema.possible_types(cond_type)


def _collect_fields(
    schema: Schema,
    doc: Document,
    runtime_type: ObjectType,
    sel_set: SelectionSet,
    variables: dict[str, Any],
    visited_frags: set[str] | None = None,
) -> dict[str, list[FieldNode]]:
    visited = visited_frags if visited_frags is not None else set()
    grouped: dict[str, list[FieldNode]] = {}
    for sel in sel_set.selections:
        if not _should_include(sel.directives, variables):
            continue
        if isinstance(sel, FieldNode):
            grouped.setdefault(sel.response_key, []).append(sel)
        elif isinstance(sel, InlineFragment):
            if _does_type_match(schema, runtime_type, sel.type_condition):
                sub = _collect_fields(schema, doc, runtime_type, sel.selection_set, variables, visited)
                for rk, nodes in sub.items():
                    grouped.setdefault(rk, []).extend(nodes)
        elif isinstance(sel, FragmentSpread):
            if sel.name in visited:
                continue
            fdef = doc.fragments.get(sel.name)
            if fdef is None:
                continue
            if _does_type_match(schema, runtime_type, fdef.type_condition):
                sub = _collect_fields(
                    schema, doc, runtime_type, fdef.selection_set, variables, visited | {sel.name}
                )
                for rk, nodes in sub.items():
                    grouped.setdefault(rk, []).extend(nodes)
    return grouped


def _merge_selection_sets(nodes: list[FieldNode]) -> SelectionSet:
    sels: list[Any] = []
    for n in nodes:
        if n.selection_set is not None:
            sels.extend(n.selection_set.selections)
    return SelectionSet(tuple(sels))


def _resolve_concrete_type(schema: Schema, iface: InterfaceType, value: Any, context: Any) -> ObjectType:
    if iface.resolve_type is not None:
        tname = iface.resolve_type(value, context)
        obj_t = schema.get_type(tname)
        if isinstance(obj_t, ObjectType):
            return obj_t
        raise TypeError(f"Interface {iface.name}.resolve_type returned unknown object type {tname!r}")
    if isinstance(value, dict) and "__typename" in value:
        obj_t = schema.get_type(str(value["__typename"]))
        if isinstance(obj_t, ObjectType):
            return obj_t
    for cand_name in sorted(schema.possible_types(iface)):
        cand = schema.get_type(cand_name)
        if isinstance(cand, ObjectType) and cand.is_type_of is not None and cand.is_type_of(value):
            return cand
    raise TypeError(f"Could not resolve concrete type for interface {iface.name}")


def _complete_value(
    schema: Schema,
    doc: Document,
    return_type: GraphQLType,
    field_nodes: list[FieldNode],
    result: Any,
    variables: dict[str, Any],
    context: Any,
    path: list[str | int],
    errors: list[ExecutionError],
) -> Any:
    if isinstance(return_type, NonNullType):
        if result is None:
            errors.append(
                ExecutionError(f"Cannot return null for non-nullable field at path {path}", path=list(path))
            )
            raise _NonNullBubble()
        completed = _complete_value(
            schema, doc, return_type.of_type, field_nodes, result, variables, context, path, errors
        )
        if completed is None:
            raise _NonNullBubble()
        return completed

    if result is None:
        return None

    if isinstance(return_type, ListType):
        if not isinstance(result, (list, tuple)):
            errors.append(ExecutionError(f"Expected iterable for list type {return_type.name}", path=list(path)))
            return None
        out_list: list[Any] = []
        for idx, item in enumerate(result):
            item_path = path + [idx]
            try:
                out_list.append(
                    _complete_value(
                        schema, doc, return_type.of_type, field_nodes, item, variables, context, item_path, errors
                    )
                )
            except _NonNullBubble:
                # Non-null list element failed -> bubble None as the entire list result!
                return None
        return out_list

    if isinstance(return_type, ScalarType):
        return return_type.coerce_fn(result)

    if isinstance(return_type, EnumType):
        if result not in return_type.values:
            raise TypeError(f"Invalid enum output {result!r} for {return_type.name}")
        return result

    if isinstance(return_type, InterfaceType):
        concrete = _resolve_concrete_type(schema, return_type, result, context)
    elif isinstance(return_type, ObjectType):
        concrete = return_type
    else:
        raise TypeError(f"Unsupported output type: {return_type}")

    merged_ss = _merge_selection_sets(field_nodes)
    return _execute_selection_set(schema, doc, concrete, merged_ss, result, variables, context, path, errors)


def _execute_selection_set(
    schema: Schema,
    doc: Document,
    obj_type: ObjectType,
    sel_set: SelectionSet,
    source: Any,
    variables: dict[str, Any],
    context: Any,
    path: list[str | int],
    errors: list[ExecutionError],
) -> dict[str, Any] | None:
    grouped = _collect_fields(schema, doc, obj_type, sel_set, variables)
    result_map: dict[str, Any] = {}
    for response_key, nodes in grouped.items():
        first = nodes[0]
        field_path = path + [response_key]
        if first.name == "__typename":
            result_map[response_key] = obj_type.name
            continue
        fdef = obj_type.fields.get(first.name)
        if fdef is None:
            continue

        # Coerce field arguments
        raw_args = {a.name: _eval_value(a.value, variables) for a in first.arguments}
        coerced_args: dict[str, Any] = {}
        for aname, adef in fdef.args.items():
            if aname in raw_args:
                coerced_args[aname] = coerce_input(raw_args[aname], adef.type)
            elif adef.has_default:
                coerced_args[aname] = adef.default_value

        try:
            if fdef.resolver is not None:
                raw_val = fdef.resolver(source, coerced_args, context)
            elif isinstance(source, dict):
                raw_val = source.get(first.name)
            else:
                raw_val = getattr(source, first.name, None)
            completed = _complete_value(
                schema, doc, fdef.type, nodes, raw_val, variables, context, field_path, errors
            )
            result_map[response_key] = completed
        except _NonNullBubble:
            # Nearest nullable ancestor catches this! If our parent expects NonNull, _complete_value bubbles again.
            return None
        except Exception as exc:
            errors.append(ExecutionError(str(exc), path=list(field_path)))
            if isinstance(fdef.type, NonNullType):
                return None
            result_map[response_key] = None
    return result_map


def execute(
    schema: Schema,
    query: str,
    *,
    root_value: Any = None,
    variable_values: dict[str, Any] | None = None,
    operation_name: str | None = None,
    context: Any = None,
) -> ExecutionResult:
    try:
        doc = parse_query(query)
    except Exception as exc:
        return ExecutionResult(data=None, errors=[ExecutionError(str(exc))])

    val_errors = validate_query(schema, doc)
    if val_errors:
        return ExecutionResult(data=None, errors=[ExecutionError(e.message) for e in val_errors])

    try:
        op = _select_operation(doc, operation_name)
        variables = _coerce_variables(schema, op, variable_values or {})
    except Exception as exc:
        return ExecutionResult(data=None, errors=[ExecutionError(str(exc))])

    root_type = schema.query if op.op_type == "query" else schema.mutation
    assert root_type is not None
    errors: list[ExecutionError] = []
    data = _execute_selection_set(schema, doc, root_type, op.selection_set, root_value, variables, context, [], errors)
    return ExecutionResult(data=data, errors=errors)
''',
    "tests/test_smoke.py": '''from gqllite import INT, STRING, ArgDef, FieldDef, ObjectType, Schema, execute


def test_smoke_simple_query():
    user_t = ObjectType("User", {"id": FieldDef(INT), "name": FieldDef(STRING)})
    query_t = ObjectType(
        "Query",
        {
            "hello": FieldDef(STRING, resolver=lambda _s, _a, _c: "world"),
            "user": FieldDef(
                user_t,
                args={"id": ArgDef(INT)},
                resolver=lambda _s, a, _c: {"id": a["id"], "name": "Alice"},
            ),
        },
    )
    schema = Schema(query_t)
    res = execute(schema, "{ hello user(id: 1) { id name } }")
    assert res.errors == []
    assert res.data == {"hello": "world", "user": {"id": 1, "name": "Alice"}}
''',
}

_HIDDEN_TESTS: dict[str, str] = {
    "tests/test_hidden.py": r'''import pytest
from gqllite import (
    BOOLEAN,
    FLOAT,
    INT,
    STRING,
    ArgDef,
    EnumType,
    FieldDef,
    InputObjectType,
    InterfaceType,
    ListType,
    NonNullType,
    ObjectType,
    Schema,
    execute,
    parse_query,
    validate_query,
)


def _build_rich_schema():
    role_enum = EnumType("Role", ("ADMIN", "USER", "GUEST"))
    filter_input = InputObjectType(
        "UserFilter",
        {
            "role": ArgDef(role_enum),
            "minAge": ArgDef(NonNullType(INT), has_default=True, default_value=0),
            "tags": ArgDef(ListType(NonNullType(STRING))),
        },
    )
    node_iface = InterfaceType(
        "Node",
        {"id": FieldDef(NonNullType(INT)), "label": FieldDef(NonNullType(STRING))},
        resolve_type=lambda v, _c: v["__typename"],
    )
    dog_t = ObjectType(
        "Dog",
        {
            "id": FieldDef(NonNullType(INT)),
            "label": FieldDef(NonNullType(STRING)),
            "bark": FieldDef(STRING),
        },
        interfaces=(node_iface,),
    )
    cat_t = ObjectType(
        "Cat",
        {
            "id": FieldDef(NonNullType(INT)),
            "label": FieldDef(NonNullType(STRING)),
            "lives": FieldDef(INT),
        },
        interfaces=(node_iface,),
    )
    profile_t = ObjectType(
        "Profile",
        {
            "email": FieldDef(NonNullType(STRING)),
            "bio": FieldDef(STRING),
        },
    )
    user_t = ObjectType(
        "User",
        {
            "id": FieldDef(NonNullType(INT)),
            "name": FieldDef(NonNullType(STRING)),
            "role": FieldDef(role_enum),
            "profile": FieldDef(profile_t),  # nullable parent
            "requiredProfile": FieldDef(NonNullType(profile_t)),  # non-null parent
            "scores": FieldDef(ListType(NonNullType(INT))),
        },
    )
    users_db = {
        1: {"id": 1, "name": "Alice", "role": "ADMIN", "profile": {"email": "a@x.com", "bio": "hi"}, "requiredProfile": {"email": "a@x.com", "bio": "hi"}, "scores": [10, 20]},
        2: {"id": 2, "name": "Bob", "role": "USER", "profile": {"email": None, "bio": "broken"}, "requiredProfile": {"email": None, "bio": "broken"}, "scores": [10, None]},
    }
    query_t = ObjectType(
        "Query",
        {
            "user": FieldDef(user_t, args={"id": ArgDef(NonNullType(INT))}, resolver=lambda _s, a, _c: users_db.get(a["id"])),
            "users": FieldDef(ListType(NonNullType(user_t)), resolver=lambda _s, _a, _c: [users_db[1], users_db[2]]),
            "search": FieldDef(
                ListType(STRING),
                args={"filter": ArgDef(NonNullType(filter_input))},
                resolver=lambda _s, a, _c: [f"{a['filter'].get('role')}:{a['filter']['minAge']}:{a['filter'].get('tags')}"],
            ),
            "nodes": FieldDef(
                ListType(node_iface),
                resolver=lambda _s, _a, _c: [
                    {"__typename": "Dog", "id": 1, "label": "Rex", "bark": "woof"},
                    {"__typename": "Cat", "id": 2, "label": "Milo", "lives": 9},
                ],
            ),
            "math": FieldDef(
                FLOAT,
                args={"x": ArgDef(FLOAT), "msg": ArgDef(STRING)},
                resolver=lambda _s, a, _c: (a.get("x") or 0.0) + len(a.get("msg") or ""),
            ),
            "matrix": FieldDef(
                ListType(ListType(NonNullType(INT))),
                args={"vals": ArgDef(ListType(INT))},
                resolver=lambda _s, a, _c: [a["vals"], [1, None]] if a.get("vals") is not None else [[1, 2]],
            ),
        },
    )
    return Schema(query_t, types=[dog_t, cat_t, role_enum, filter_input])


def test_nonnull_error_bubbling_and_exact_paths():
    schema = _build_rich_schema()
    # Nullable parent `profile` catches null bubbling from non-null `email` -> user stays intact, profile=None!
    res1 = execute(schema, "{ user(id: 2) { name profile { email bio } } }")
    assert len(res1.errors) == 1
    assert res1.errors[0].path == ["user", "profile", "email"]
    assert res1.data == {"user": {"name": "Bob", "profile": None}}

    # Non-null parent `requiredProfile` inside non-null list element `users: [User!]!` bubbles up to `users: None`!
    res2 = execute(schema, "{ users { name requiredProfile { email } } }")
    assert len(res2.errors) == 1
    assert res2.errors[0].path == ["users", 1, "requiredProfile", "email"]
    assert res2.data == {"users": None}


def test_fragments_typename_and_recursive_field_merging():
    schema = _build_rich_schema()
    q = """
    query {
      user(id: 1) {
        profile { email }
        ...UserExtra
      }
    }
    fragment UserExtra on User {
      name
      profile { bio }
    }
    """
    res = execute(schema, q)
    assert res.errors == []
    # Both `email` (from direct selection) and `bio` (from fragment) MUST be merged under `profile`!
    assert res.data == {"user": {"name": "Alice", "profile": {"email": "a@x.com", "bio": "hi"}}}


def test_directives_skip_and_include_precedence():
    schema = _build_rich_schema()
    q = """
    query($showBio: Boolean!, $skipName: Boolean!) {
      user(id: 1) {
        id
        name @skip(if: $skipName) @include(if: true)
        ... @include(if: $showBio) {
          profile { bio }
        }
        ...FragA @skip(if: true)
      }
    }
    fragment FragA on User { role }
    """
    r1 = execute(schema, q, variable_values={"showBio": True, "skipName": True})
    assert r1.errors == []
    assert r1.data == {"user": {"id": 1, "profile": {"bio": "hi"}}}
    r2 = execute(schema, q, variable_values={"showBio": False, "skipName": False})
    assert r2.errors == []
    assert r2.data == {"user": {"id": 1, "name": "Alice"}}


def test_variables_defaults_explicit_null_and_type_compat():
    schema = _build_rich_schema()
    # Default value used when omitted
    q = "query($uid: Int! = 1) { user(id: $uid) { name } }"
    r1 = execute(schema, q)
    assert r1.errors == [] and r1.data == {"user": {"name": "Alice"}}
    # Explicit null overrides default -> fails NonNull Int! coercion!
    r2 = execute(schema, q, variable_values={"uid": None})
    assert r2.data is None and len(r2.errors) >= 1
    # Nullable var $uid: Int passed to non-null arg id: Int! MUST fail validation
    r3 = execute(schema, "query($uid: Int) { user(id: $uid) { name } }", variable_values={"uid": 1})
    assert r3.data is None and len(r3.errors) >= 1


def test_static_validation_fragment_cycles_and_selection_rules():
    schema = _build_rich_schema()
    # Transitive cycle F1 -> F2 -> F1
    errs = validate_query(
        schema,
        parse_query("""
        query { user(id: 1) { ...F1 } }
        fragment F1 on User { name ...F2 }
        fragment F2 on User { id ...F1 }
        """),
    )
    assert any("cycle" in e.message.lower() for e in errs)

    # Incompatible fragment type condition (Dog on User)
    errs2 = validate_query(schema, parse_query("{ user(id: 1) { ... on Dog { bark } } }"))
    assert len(errs2) >= 1

    # Leaf with selection set & composite without selection set
    errs3 = validate_query(schema, parse_query("{ user(id: 1) { name { sub } profile } }"))
    assert len(errs3) >= 2


def test_aliases_and_conflicting_response_keys():
    schema = _build_rich_schema()
    res = execute(schema, "{ first: user(id: 1) { n: name } second: user(id: 2) { n: name } }")
    assert res.errors == []
    assert res.data == {"first": {"n": "Alice"}, "second": {"n": "Bob"}}

    # Same alias pointing to two different fields or args must fail validation!
    bad = execute(schema, "{ x: user(id: 1) { name } x: user(id: 2) { name } }")
    assert bad.data is None and len(bad.errors) >= 1


def test_input_objects_enums_and_coercion():
    schema = _build_rich_schema()
    res = execute(schema, '{ search(filter: { role: ADMIN, tags: "vip" }) }')
    assert res.errors == []
    # Single string "vip" coerces to ["vip"], default minAge=0 applied!
    assert res.data == {"search": ["ADMIN:0:['vip']"]}

    # Invalid enum & unknown input field rejected
    bad1 = execute(schema, '{ search(filter: { role: SUPERHERO }) }')
    assert bad1.data is None and len(bad1.errors) >= 1
    bad2 = execute(schema, '{ search(filter: { role: USER, bogus: 1 }) }')
    assert bad2.data is None and len(bad2.errors) >= 1


def test_nested_list_coercion_and_error_paths():
    schema = _build_rich_schema()
    # Single int input coerces to [7]; second inner list [1, None] fails NonNull INT -> inner list becomes None!
    res = execute(schema, "{ matrix(vals: 7) }")
    assert len(res.errors) == 1
    assert res.errors[0].path == ["matrix", 1, 1]
    assert res.data == {"matrix": [[7], None]}


def test_interface_inline_fragments_and_typename():
    schema = _build_rich_schema()
    q = """
    {
      nodes {
        __typename
        id
        label
        ... on Dog { bark }
        ... on Cat { lives }
      }
    }
    """
    res = execute(schema, q)
    assert res.errors == []
    assert res.data == {
        "nodes": [
            {"__typename": "Dog", "id": 1, "label": "Rex", "bark": "woof"},
            {"__typename": "Cat", "id": 2, "label": "Milo", "lives": 9},
        ]
    }


def test_multi_operation_negative_floats_and_escaped_strings():
    schema = _build_rich_schema()
    doc_q = r"""
    query OpA { math(x: -3.5, msg: "hi\"there\n") }
    query OpB { user(id: 1) { name } }
    """
    # Ambiguous without operation_name
    r_amb = execute(schema, doc_q)
    assert r_amb.data is None and len(r_amb.errors) == 1
    # Selecting OpA parses negative float and escaped quotes/newline accurately!
    r_a = execute(schema, doc_q, operation_name="OpA")
    assert r_a.errors == []
    assert r_a.data == {"math": -3.5 + len('hi"there\n')}
    r_b = execute(schema, doc_q, operation_name="OpB")
    assert r_b.errors == [] and r_b.data == {"user": {"name": "Alice"}}
''',
}

REPO_GRAPHQL_LITE = HardRepoBlueprint(
    repo_id="graphql_lite",
    split="test",
    summary="GraphQL query language lexer/parser, schema type system, static validator, and execution engine with fragments, directives, and non-null error bubbling",
    files=_FILES,
    hidden_tests=_HIDDEN_TESTS,
    tasks=(
        HardTaskSpec(
            task_id="gql_01_nonnull_error_bubbling_and_path",
            kind="compound_bug",
            category="error_bubbling",
            title="Non-null field errors fail to bubble to nearest nullable ancestor and drop list indices from error paths",
            description=(
                "Execution error handling violates GraphQL Spec Section 6.4.4 (Handling Field Errors):\n"
                "1. When a `NonNull` field resolves to `None` (or raises an exception), the executor simply stores `None` "
                "at that field instead of bubbling `None` upward to the nearest nullable ancestor (including collapsing "
                "a `[T!]` list to `None` if an element is null, or collapsing an object field if a non-null child is null).\n"
                "2. Error paths (`ExecutionError.path`) omit integer indices for list elements (e.g. `['users', 1, 'email']`).\n\n"
                "Fix non-null error propagation and path tracking in `gqllite/executor.py`."
            ),
            mutations=(
                (
                    "gqllite/executor.py",
                    "    if isinstance(return_type, NonNullType):\n"
                    "        if result is None:\n"
                    "            errors.append(\n"
                    "                ExecutionError(f\"Cannot return null for non-nullable field at path {path}\", path=list(path))\n"
                    "            )\n"
                    "            raise _NonNullBubble()\n"
                    "        completed = _complete_value(\n"
                    "            schema, doc, return_type.of_type, field_nodes, result, variables, context, path, errors\n"
                    "        )\n"
                    "        if completed is None:\n"
                    "            raise _NonNullBubble()\n"
                    "        return completed",
                    "    if isinstance(return_type, NonNullType):\n"
                    "        if result is None:\n"
                    "            errors.append(\n"
                    "                ExecutionError(f\"Cannot return null for non-nullable field at path {path}\", path=list(path))\n"
                    "            )\n"
                    "            return None\n"
                    "        return _complete_value(\n"
                    "            schema, doc, return_type.of_type, field_nodes, result, variables, context, path, errors\n"
                    "        )",
                ),
                (
                    "gqllite/executor.py",
                    "        for idx, item in enumerate(result):\n"
                    "            item_path = path + [idx]\n"
                    "            try:\n"
                    "                out_list.append(\n"
                    "                    _complete_value(\n"
                    "                        schema, doc, return_type.of_type, field_nodes, item, variables, context, item_path, errors\n"
                    "                    )\n"
                    "                )\n"
                    "            except _NonNullBubble:\n"
                    "                # Non-null list element failed -> bubble None as the entire list result!\n"
                    "                return None",
                    "        for idx, item in enumerate(result):\n"
                    "            out_list.append(\n"
                    "                _complete_value(\n"
                    "                    schema, doc, return_type.of_type, field_nodes, item, variables, context, path, errors\n"
                    "                )\n"
                    "            )",
                ),
            ),
        ),
        HardTaskSpec(
            task_id="gql_02_fragments_and_typename_merging",
            kind="compound_bug",
            category="fragments_merging",
            title="Duplicate composite fields across fragments overwrite sub-selections instead of recursively merging",
            description=(
                "When a query selects a composite field directly (e.g. `profile { email }`) AND spreads a fragment "
                "selecting additional sub-fields of the same field (`...UserExtra` with `profile { bio }`):\n"
                "1. Only the first or last selection set's sub-fields are executed instead of merging all sub-selections.\n"
                "2. Named fragment spreads inside nested selection sets fail to match runtime concrete types when the "
                "fragment's type condition is an interface or object type.\n\n"
                "Fix fragment collection and recursive selection-set merging across `gqllite/executor.py` and `gqllite/schema.py`."
            ),
            mutations=(
                (
                    "gqllite/executor.py",
                    "def _merge_selection_sets(nodes: list[FieldNode]) -> SelectionSet:\n"
                    "    sels: list[Any] = []\n"
                    "    for n in nodes:\n"
                    "        if n.selection_set is not None:\n"
                    "            sels.extend(n.selection_set.selections)\n"
                    "    return SelectionSet(tuple(sels))",
                    "def _merge_selection_sets(nodes: list[FieldNode]) -> SelectionSet:\n"
                    "    assert nodes[0].selection_set is not None\n"
                    "    return nodes[0].selection_set",
                ),
                (
                    "gqllite/executor.py",
                    "        elif isinstance(sel, FragmentSpread):\n"
                    "            if sel.name in visited:\n"
                    "                continue\n"
                    "            fdef = doc.fragments.get(sel.name)\n"
                    "            if fdef is None:\n"
                    "                continue\n"
                    "            if _does_type_match(schema, runtime_type, fdef.type_condition):\n"
                    "                sub = _collect_fields(\n"
                    "                    schema, doc, runtime_type, fdef.selection_set, variables, visited | {sel.name}\n"
                    "                )\n"
                    "                for rk, nodes in sub.items():\n"
                    "                    grouped.setdefault(rk, []).extend(nodes)",
                    "        elif isinstance(sel, FragmentSpread):\n"
                    "            if sel.name in visited:\n"
                    "                continue\n"
                    "            fdef = doc.fragments.get(sel.name)\n"
                    "            if fdef is not None and fdef.type_condition == runtime_type.name:\n"
                    "                sub = _collect_fields(\n"
                    "                    schema, doc, runtime_type, fdef.selection_set, variables, visited | {sel.name}\n"
                    "                )\n"
                    "                for rk, nodes in sub.items():\n"
                    "                    grouped[rk] = nodes",
                ),
            ),
        ),
        HardTaskSpec(
            task_id="gql_03_directives_skip_and_include",
            kind="feature_impl",
            category="directives",
            title="Implement @skip(if:) and @include(if:) directives across parser, validator, and executor",
            description=(
                "Add full support for `@skip(if: Boolean!)` and `@include(if: Boolean!)` directives:\n"
                "1. Parse `@name(arg: val)` directives on fields, fragment spreads (`...Frag @skip(if: ...)`), and "
                "inline fragments (`... @include(if: $flag) { ... }` or `... on Type @include(...) { ... }`).\n"
                "2. Validate directives in `validator.py`: reject unknown directive names, missing `if` argument, "
                "undefined variables, or non-Boolean `if` values/variables.\n"
                "3. Evaluate directives during field collection in `executor.py` (resolving variables): exclude any "
                "selection where `@skip(if: true)` OR `@include(if: false)`. If both `@skip(if: true)` and "
                "`@include(if: true)` appear on the same selection, the selection MUST be excluded."
            ),
            mutations=(
                (
                    "gqllite/parser.py",
                    "    def parse_directives(self) -> tuple[DirectiveNode, ...]:\n"
                    "        dirs: list[DirectiveNode] = []\n"
                    "        while self.peek().kind == \"AT\":\n"
                    "            self.consume(\"AT\")\n"
                    "            dname = self.consume(\"NAME\").value\n"
                    "            dargs = self.parse_arguments()\n"
                    "            dirs.append(DirectiveNode(dname, dargs))\n"
                    "        return tuple(dirs)",
                    "    def parse_directives(self) -> tuple[DirectiveNode, ...]:\n"
                    "        return ()",
                ),
                (
                    "gqllite/executor.py",
                    "def _should_include(directives: tuple[DirectiveNode, ...], variables: dict[str, Any]) -> bool:\n"
                    "    for d in directives:\n"
                    "        arg_map = {a.name: _eval_value(a.value, variables) for a in d.arguments}\n"
                    "        if d.name == \"skip\" and bool(arg_map.get(\"if\", False)):\n"
                    "            return False\n"
                    "        if d.name == \"include\" and not bool(arg_map.get(\"if\", True)):\n"
                    "            return False\n"
                    "    return True",
                    "def _should_include(directives: tuple[DirectiveNode, ...], variables: dict[str, Any]) -> bool:\n"
                    "    return True",
                ),
                (
                    "gqllite/validator.py",
                    "def _validate_directives(\n"
                    "    directives: tuple[DirectiveNode, ...],\n"
                    "    var_types: dict[str, tuple[GraphQLType, bool]],\n"
                    "    errors: list[ValidationError],\n"
                    ") -> None:\n"
                    "    for d in directives:\n"
                    "        if d.name not in (\"skip\", \"include\"):\n"
                    "            errors.append(ValidationError(f\"Unknown directive @{d.name}\"))\n"
                    "            continue\n"
                    "        arg_map = {a.name: a.value for a in d.arguments}\n"
                    "        if \"if\" not in arg_map:\n"
                    "            errors.append(ValidationError(f\"Directive @{d.name} missing required 'if' argument\"))\n"
                    "            continue\n"
                    "        val = arg_map[\"if\"]\n"
                    "        if isinstance(val, VariableRef):\n"
                    "            if val.name not in var_types:\n"
                    "                errors.append(ValidationError(f\"Undefined variable ${val.name} in @{d.name}\"))\n"
                    "            else:\n"
                    "                vt, has_def = var_types[val.name]\n"
                    "                if not is_input_type_compatible(vt, NonNullType(BOOLEAN), has_default=has_def):\n"
                    "                    errors.append(ValidationError(f\"Variable ${val.name} in @{d.name} must be Boolean!\"))\n"
                    "        elif not isinstance(val, bool):\n"
                    "            errors.append(ValidationError(f\"Directive @{d.name} 'if' argument must be Boolean\"))",
                    "def _validate_directives(\n"
                    "    directives: tuple[DirectiveNode, ...],\n"
                    "    var_types: dict[str, tuple[GraphQLType, bool]],\n"
                    "    errors: list[ValidationError],\n"
                    ") -> None:\n"
                    "    return",
                ),
            ),
        ),
        HardTaskSpec(
            task_id="gql_04_variables_defaults_and_coercion",
            kind="compound_bug",
            category="variables_typecheck",
            title="Variable defaults mishandle explicit null and validator accepts nullable variables for non-null args",
            description=(
                "Variable handling has three bugs spanning `schema.py`, `validator.py`, and `executor.py`:\n"
                "1. Passing an explicit `None` (`null`) for a variable that has a default value (e.g. `$uid: Int! = 1` "
                "with `variable_values={'uid': None}`) silently falls back to the default instead of respecting the "
                "explicit `null` (which must fail `NonNull` coercion per GraphQL spec!).\n"
                "2. Static validation permits passing a nullable variable (e.g. `$uid: Int` with no default) into a "
                "non-null argument (`id: Int!`).\n"
                "3. Omitting a required non-null variable without a default is not rejected during coercion.\n\n"
                "Fix variable type-compatibility checks and runtime coercion."
            ),
            mutations=(
                (
                    "gqllite/schema.py",
                    "    if isinstance(loc_type, NonNullType):\n"
                    "        if isinstance(var_type, NonNullType):\n"
                    "            return is_input_type_compatible(var_type.of_type, loc_type.of_type)\n"
                    "        if has_default:\n"
                    "            return is_input_type_compatible(var_type, loc_type.of_type)\n"
                    "        return False",
                    "    if isinstance(loc_type, NonNullType):\n"
                    "        return is_input_type_compatible(var_type, loc_type.of_type)",
                ),
                (
                    "gqllite/executor.py",
                    "        if vd.name not in raw_vars:\n"
                    "            if vd.has_default:\n"
                    "                coerced[vd.name] = coerce_input(vd.default_value, gql_type)\n"
                    "            elif isinstance(gql_type, NonNullType):\n"
                    "                raise TypeError(f\"Missing required variable ${vd.name} of type {gql_type.name}\")\n"
                    "        else:\n"
                    "            # Explicit value (even if None!) overrides default per GraphQL spec!\n"
                    "            coerced[vd.name] = coerce_input(raw_vars[vd.name], gql_type)",
                    "        val = raw_vars.get(vd.name)\n"
                    "        if val is None and vd.has_default:\n"
                    "            coerced[vd.name] = coerce_input(vd.default_value, gql_type)\n"
                    "        elif val is not None:\n"
                    "            coerced[vd.name] = coerce_input(val, gql_type)",
                ),
            ),
        ),
        HardTaskSpec(
            task_id="gql_05_fragment_cycle_and_unused_validation",
            kind="feature_impl",
            category="static_validation",
            title="Implement static query validation for fragment cycles, incompatible type spreads, and leaf/composite selections",
            description=(
                "Strengthen `gqllite/validator.py` with full GraphQL static validation rules:\n"
                "1. **Fragment cycles**: Detect direct (`F1 -> F1`) and transitive (`F1 -> F2 -> F1`) fragment spread "
                "cycles (including spreads nested inside fields or inline fragments), emitting a `ValidationError` whose "
                "message mentions `'cycle'`.\n"
                "2. **Fragment type applicability**: For both named `...Frag` and inline `... on Type` fragments, check "
                "that the fragment type's `possible_types` overlaps the parent selection type's `possible_types` "
                "(e.g. spreading `... on Dog` on `User` must produce a `ValidationError`).\n"
                "3. **Leaf vs composite selection sets**: Emit a `ValidationError` if a composite field (`ObjectType` or "
                "`InterfaceType`) has no selection set, OR if a leaf field (`ScalarType`, `EnumType`, or `__typename`) "
                "has a selection set."
            ),
            mutations=(
                (
                    "gqllite/validator.py",
                    "def _detect_fragment_cycles(doc: Document, errors: list[ValidationError]) -> None:\n"
                    "    def walk_spreads(ss: SelectionSet) -> list[str]:\n"
                    "        out: list[str] = []\n"
                    "        for s in ss.selections:\n"
                    "            if isinstance(s, FragmentSpread):\n"
                    "                out.append(s.name)\n"
                    "            elif isinstance(s, InlineFragment):\n"
                    "                out.extend(walk_spreads(s.selection_set))\n"
                    "            elif isinstance(s, FieldNode) and s.selection_set is not None:\n"
                    "                out.extend(walk_spreads(s.selection_set))\n"
                    "        return out\n\n"
                    "    adj = {fname: walk_spreads(fdef.selection_set) for fname, fdef in doc.fragments.items()}\n"
                    "    reported: set[str] = set()\n\n"
                    "    def dfs(node: str, stack: list[str]) -> None:\n"
                    "        for nxt in adj.get(node, ()):\n"
                    "            if nxt in stack:\n"
                    "                cycle = \" -> \".join(stack[stack.index(nxt) :] + [nxt])\n"
                    "                if cycle not in reported:\n"
                    "                    reported.add(cycle)\n"
                    "                    errors.append(ValidationError(f\"Fragment cycle detected: {cycle}\"))\n"
                    "            elif nxt in adj:\n"
                    "                dfs(nxt, stack + [nxt])\n\n"
                    "    for fname in doc.fragments:\n"
                    "        dfs(fname, [fname])",
                    "def _detect_fragment_cycles(doc: Document, errors: list[ValidationError]) -> None:\n"
                    "    return",
                ),
                (
                    "gqllite/validator.py",
                    "                if not (parent_possible & schema.possible_types(ft)):\n"
                    "                    errors.append(\n"
                    "                        ValidationError(\n"
                    "                            f\"Inline fragment on {ft.name} cannot match {parent_type.name}\"\n"
                    "                        )\n"
                    "                    )",
                    "                pass",
                ),
                (
                    "gqllite/validator.py",
                    "            if is_composite and sel.selection_set is None:\n"
                    "                errors.append(ValidationError(f\"Field {sel.name!r} of type {named_ret.name} must have a selection set\"))\n"
                    "            elif not is_composite and sel.selection_set is not None:\n"
                    "                errors.append(ValidationError(f\"Leaf field {sel.name!r} of type {named_ret.name} must not have a selection set\"))\n"
                    "            elif is_composite and sel.selection_set is not None:",
                    "            if is_composite and sel.selection_set is not None:",
                ),
            ),
        ),
        HardTaskSpec(
            task_id="gql_06_aliases_and_conflicting_fields",
            kind="compound_bug",
            category="aliases_validation",
            title="Field aliases collide in execution results and validator misses conflicting same-alias fields",
            description=(
                "Aliased fields (`first: user(id: 1) { n: name }`) exhibit two bugs across `ast_nodes.py`, `validator.py`, and `executor.py`:\n"
                "1. Execution keys the response dictionary by `field.name` instead of `field.response_key` (alias if "
                "present, else name), causing multiple aliased calls to the same field to overwrite each other.\n"
                "2. Static validation does not detect conflicting selections that share the same `response_key` but "
                "query different underlying field names or different arguments (e.g. `x: user(id: 1)` and `x: user(id: 2)`).\n\n"
                "Fix alias response-key handling and conflicting-field validation."
            ),
            mutations=(
                (
                    "gqllite/ast_nodes.py",
                    "    @property\n    def response_key(self) -> str:\n        return self.alias or self.name",
                    "    @property\n    def response_key(self) -> str:\n        return self.name",
                ),
                (
                    "gqllite/validator.py",
                    "            # Check conflicting aliases / same response key with different field name or args\n"
                    "            sig = (sel.name, tuple(sorted((a.name, repr(a.value)) for a in sel.arguments)))\n"
                    "            rk = sel.response_key\n"
                    "            if rk in seen_response_keys and seen_response_keys[rk] != sig:\n"
                    "                errors.append(\n"
                    "                    ValidationError(f\"Conflicting field selections for response key {rk!r}\")\n"
                    "                )\n"
                    "            else:\n"
                    "                seen_response_keys[rk] = sig",
                    "            pass",
                ),
            ),
        ),
        HardTaskSpec(
            task_id="gql_07_input_objects_and_enum_coercion",
            kind="feature_impl",
            category="input_coercion",
            title="Implement InputObjectType and EnumType coercion & validation across parser and schema",
            description=(
                "Complete support for GraphQL `InputObjectType` and `EnumType` inputs across `parser.py` and `schema.py`:\n"
                "1. In `parser.py`: parse `{ field: value, ... }` input object literals and bare identifier `EnumVal(name)` "
                "values inside arguments and default values.\n"
                "2. In `schema.py` (`coerce_input`):\n"
                "   - For `EnumType`: accept either `EnumVal` or `str`, verify membership in `gql_type.values`, raising "
                "`TypeError` otherwise, and return the string value.\n"
                "   - For `InputObjectType`: verify `value` is a `dict`, reject any unknown input field names with "
                "`TypeError`, coerce provided fields recursively, fill defaults for omitted fields with `has_default=True`, "
                "and raise `TypeError` for missing required (`NonNullType` without default) fields."
            ),
            mutations=(
                (
                    "gqllite/parser.py",
                    "        if tok.kind == \"LBRACE\":\n"
                    "            self.consume(\"LBRACE\")\n"
                    "            obj: dict[str, Any] = {}\n"
                    "            while self.peek().kind != \"RBRACE\":\n"
                    "                k = self.consume(\"NAME\").value\n"
                    "                self.consume(\"COLON\")\n"
                    "                obj[k] = self.parse_value(const=const)\n"
                    "            self.consume(\"RBRACE\")\n"
                    "            return obj",
                    "        if tok.kind == \"LBRACE\":\n"
                    "            raise ParseError(\"Input object literals not implemented\")",
                ),
                (
                    "gqllite/schema.py",
                    "    if isinstance(gql_type, EnumType):\n"
                    "        raw = value.name if isinstance(value, EnumVal) else value\n"
                    "        if not isinstance(raw, str) or raw not in gql_type.values:\n"
                    "            raise TypeError(f\"Invalid enum value {raw!r} for {gql_type.name}\")\n"
                    "        return raw\n\n"
                    "    if isinstance(gql_type, InputObjectType):\n"
                    "        if not isinstance(value, dict):\n"
                    "            raise TypeError(f\"Expected input object for {gql_type.name}, got {type(value).__name__}\")\n"
                    "        out: dict[str, Any] = {}\n"
                    "        for k in value:\n"
                    "            if k not in gql_type.fields:\n"
                    "                raise TypeError(f\"Unknown input field {k!r} on {gql_type.name}\")\n"
                    "        for fname, fdef in gql_type.fields.items():\n"
                    "            if fname in value:\n"
                    "                out[fname] = coerce_input(value[fname], fdef.type)\n"
                    "            elif fdef.has_default:\n"
                    "                out[fname] = fdef.default_value\n"
                    "            elif isinstance(fdef.type, NonNullType):\n"
                    "                raise TypeError(f\"Missing required input field {fname!r} on {gql_type.name}\")\n"
                    "        return out",
                    "    if isinstance(gql_type, EnumType):\n"
                    "        return value.name if isinstance(value, EnumVal) else value\n\n"
                    "    if isinstance(gql_type, InputObjectType):\n"
                    "        return value",
                ),
            ),
        ),
        HardTaskSpec(
            task_id="gql_08_nested_list_coercion_and_nulls",
            kind="compound_bug",
            category="list_coercion",
            title="Single-value-to-list input coercion fails and nested non-null list elements break error bubbling",
            description=(
                "List input/output handling has two subtle spec bugs across `schema.py` and `executor.py`:\n"
                "1. Per the GraphQL specification, passing a single non-list value (e.g. `tags: \"vip\"` or `vals: 7`) "
                "to a `ListType` input must coerce it into a 1-element list (`[\"vip\"]`, `[7]`) and recursively coerce "
                "the element. Currently `coerce_input` rejects non-list inputs.\n"
                "2. In nested lists like `[[Int!]]`, when an inner list contains `None` at index `[1, 1]`, the error "
                "bubbles all the way out or corrupts the outer list instead of nulling only the offending inner list "
                "(`[[7], None]`) with exact error path `['matrix', 1, 1]`.\n\n"
                "Fix list input coercion and nested list output error bubbling."
            ),
            mutations=(
                (
                    "gqllite/schema.py",
                    "    if isinstance(gql_type, ListType):\n"
                    "        # GraphQL spec: a single non-list value coerces to a 1-element list!\n"
                    "        items = value if isinstance(value, list) else [value]\n"
                    "        return [coerce_input(item, gql_type.of_type) for item in items]",
                    "    if isinstance(gql_type, ListType):\n"
                    "        if not isinstance(value, list):\n"
                    "            raise TypeError(f\"Expected list for {gql_type.name}\")\n"
                    "        return [coerce_input(item, gql_type.of_type) for item in value]",
                ),
                (
                    "gqllite/executor.py",
                    "            except _NonNullBubble:\n"
                    "                # Non-null list element failed -> bubble None as the entire list result!\n"
                    "                return None",
                    "            except _NonNullBubble:\n"
                    "                raise",
                ),
            ),
        ),
        HardTaskSpec(
            task_id="gql_09_interface_inline_fragments_and_resolvers",
            kind="feature_impl",
            category="interfaces_polymorphism",
            title="Implement InterfaceType concrete type resolution, __typename, and polymorphic inline fragments",
            description=(
                "Complete polymorphic `InterfaceType` execution across `schema.py` and `executor.py`:\n"
                "1. `Schema.possible_types(t)` must return the concrete implementing `ObjectType` names for an "
                "`InterfaceType` (registered via `ObjectType(..., interfaces=(iface,))`) and `{t.name}` for an `ObjectType`.\n"
                "2. `_resolve_concrete_type(schema, iface, value, context)` must resolve the runtime `ObjectType` by "
                "checking `iface.resolve_type(value, context)` first, then `value['__typename']` if dict, then matching "
                "`cand.is_type_of(value)` across implementors.\n"
                "3. Inline fragments (`... on Dog { bark }`) must execute ONLY when the resolved runtime concrete type "
                "matches the fragment's type condition, and `__typename` must return `obj_type.name`."
            ),
            mutations=(
                (
                    "gqllite/schema.py",
                    "    def possible_types(self, abstract_or_obj: GraphQLType) -> set[str]:\n"
                    "        if isinstance(abstract_or_obj, ObjectType):\n"
                    "            return {abstract_or_obj.name}\n"
                    "        if isinstance(abstract_or_obj, InterfaceType):\n"
                    "            return {o.name for o in self._implementors.get(abstract_or_obj.name, ())}\n"
                    "        return set()",
                    "    def possible_types(self, abstract_or_obj: GraphQLType) -> set[str]:\n"
                    "        if isinstance(abstract_or_obj, ObjectType):\n"
                    "            return {abstract_or_obj.name}\n"
                    "        return set()",
                ),
                (
                    "gqllite/executor.py",
                    "    if isinstance(return_type, InterfaceType):\n"
                    "        concrete = _resolve_concrete_type(schema, return_type, result, context)\n"
                    "    elif isinstance(return_type, ObjectType):\n"
                    "        concrete = return_type",
                    "    if isinstance(return_type, ObjectType):\n"
                    "        concrete = return_type",
                ),
                (
                    "gqllite/executor.py",
                    "        if first.name == \"__typename\":\n"
                    "            result_map[response_key] = obj_type.name\n"
                    "            continue",
                    "        if first.name == \"__typename\":\n"
                    "            result_map[response_key] = None\n"
                    "            continue",
                ),
            ),
        ),
        HardTaskSpec(
            task_id="gql_10_multi_operation_and_ast_errors",
            kind="compound_bug",
            category="lexer_operations",
            title="Multi-operation selection ignores operation_name and lexer breaks on negative floats and string escapes",
            description=(
                "Three parsing and execution issues were reported on multi-operation documents:\n"
                "1. Executing a document containing multiple named operations (`query OpA ... query OpB ...`) without "
                "`operation_name` silently runs the first operation instead of returning an error, and passing "
                "`operation_name='OpB'` fails to select `OpB`.\n"
                "2. The lexer rejects negative float/int literals (e.g. `-3.5`) in arguments.\n"
                "3. Escaped characters inside string literals (`\\\"`, `\\n`, `\\\\`) are not unescaped properly.\n\n"
                "Fix string escaping, negative number lexing, and operation selection across `lexer.py` and `executor.py`."
            ),
            mutations=(
                (
                    "gqllite/lexer.py",
                    '                if source[i] == "\\\\":\n'
                    "                    i += 1\n"
                    "                    if i >= n or source[i] not in _ESCAPES:\n"
                    '                        raise LexError(f"Invalid escape sequence at pos {i}")\n'
                    "                    chars.append(_ESCAPES[source[i]])",
                    "                if False:\n"
                    "                    pass",
                ),
                (
                    "gqllite/lexer.py",
                    "        if ch == \"-\" or ch.isdigit():",
                    "        if ch.isdigit():",
                ),
                (
                    "gqllite/executor.py",
                    "def _select_operation(doc: Document, operation_name: str | None) -> OperationDef:\n"
                    "    if not doc.operations:\n"
                    "        raise ValueError(\"Document contains no operations\")\n"
                    "    if operation_name is None:\n"
                    "        if len(doc.operations) > 1:\n"
                    "            raise ValueError(\"Must provide operation_name when document contains multiple operations\")\n"
                    "        return doc.operations[0]\n"
                    "    for op in doc.operations:\n"
                    "        if op.name == operation_name:\n"
                    "            return op\n"
                    "    raise ValueError(f\"Unknown operation: {operation_name!r}\")",
                    "def _select_operation(doc: Document, operation_name: str | None) -> OperationDef:\n"
                    "    if not doc.operations:\n"
                    "        raise ValueError(\"Document contains no operations\")\n"
                    "    return doc.operations[0]",
                ),
            ),
        ),
    ),
)
