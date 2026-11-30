"""Train Hard SWE Repo 2: `http_server` — HTTP/1.1 Parser, Chunked Codec, Radix Router, Middleware & Cookies.

7 interconnected source files (~680 LOC) + passing `tests/test_smoke.py` + 18 hard multi-file tasks.
"""

from __future__ import annotations

from swe_hard.schema import HardRepoBlueprint, HardTaskSpec

_FILES: dict[str, str] = {
    "httpx_mini/__init__.py": (
        "from .models import HTTPParseError, Request, Response\n"
        "from .chunked import encode_chunked, decode_chunked\n"
        "from .parser import parse_request, serialize_response, parse_query_string\n"
        "from .router import RouteMatch, Router\n"
        "from .cookies import Cookie, parse_cookies, format_set_cookie\n"
        "from .app import HTTPApp\n\n"
        "__all__ = [\n"
        "    'HTTPParseError', 'Request', 'Response', 'encode_chunked', 'decode_chunked',\n"
        "    'parse_request', 'serialize_response', 'parse_query_string',\n"
        "    'RouteMatch', 'Router', 'Cookie', 'parse_cookies', 'format_set_cookie', 'HTTPApp',\n"
        "]\n"
    ),
    "httpx_mini/models.py": r'''from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any


class HTTPParseError(Exception):
    """Raised on malformed HTTP/1.1 wire messages or chunked frames."""


class CaseInsensitiveHeaders:
    """Case-insensitive HTTP header container preserving multi-value headers."""

    def __init__(self, initial: dict[str, str] | list[tuple[str, str]] | None = None) -> None:
        self._store: dict[str, tuple[str, list[str]]] = {}
        if isinstance(initial, dict):
            for k, v in initial.items():
                self.set(k, v)
        elif initial:
            for k, v in initial:
                self.add(k, v)

    def set(self, name: str, value: str) -> None:
        self._store[name.lower()] = (name, [str(value)])

    def add(self, name: str, value: str) -> None:
        lk = name.lower()
        if lk in self._store:
            self._store[lk][1].append(str(value))
        else:
            self._store[lk] = (name, [str(value)])

    def get(self, name: str, default: str | None = None) -> str | None:
        entry = self._store.get(name.lower())
        if not entry:
            return default
        return ", ".join(entry[1])

    def get_all(self, name: str) -> list[str]:
        entry = self._store.get(name.lower())
        return list(entry[1]) if entry else []

    def has(self, name: str) -> bool:
        return name.lower() in self._store

    def items_multi(self) -> list[tuple[str, str]]:
        out: list[tuple[str, str]] = []
        for orig_name, vals in self._store.values():
            for v in vals:
                out.append((orig_name, v))
        return out


@dataclass
class Request:
    method: str
    raw_target: str
    path: str
    query: dict[str, list[str]]
    version: str = "HTTP/1.1"
    headers: CaseInsensitiveHeaders = field(default_factory=CaseInsensitiveHeaders)
    body: bytes = b""
    trailers: CaseInsensitiveHeaders = field(default_factory=CaseInsensitiveHeaders)
    params: dict[str, str] = field(default_factory=dict)
    cookies: dict[str, str] = field(default_factory=dict)
    state: dict[str, Any] = field(default_factory=dict)


@dataclass
class Response:
    status: int = 200
    body: bytes = b""
    headers: CaseInsensitiveHeaders = field(default_factory=CaseInsensitiveHeaders)
    reason: str = ""

    def __post_init__(self) -> None:
        if isinstance(self.body, str):
            self.body = self.body.encode("utf-8")
        if isinstance(self.headers, dict):
            self.headers = CaseInsensitiveHeaders(self.headers)
        if not self.reason:
            self.reason = _REASONS.get(self.status, "OK")


_REASONS = {
    200: "OK",
    201: "Created",
    204: "No Content",
    301: "Moved Permanently",
    304: "Not Modified",
    400: "Bad Request",
    403: "Forbidden",
    404: "Not Found",
    405: "Method Not Allowed",
    500: "Internal Server Error",
}
''',
    "httpx_mini/chunked.py": r'''from __future__ import annotations
from .models import HTTPParseError


def encode_chunked(data: bytes, *, chunk_size: int = 16, trailers: dict[str, str] | None = None) -> bytes:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    parts: list[bytes] = []
    for i in range(0, len(data), chunk_size):
        chunk = data[i : i + chunk_size]
        parts.append(f"{len(chunk):x}\r\n".encode("ascii") + chunk + b"\r\n")
    parts.append(b"0\r\n")
    if trailers:
        for k, v in trailers.items():
            parts.append(f"{k}: {v}\r\n".encode("latin-1"))
    parts.append(b"\r\n")
    return b"".join(parts)


def decode_chunked(raw: bytes) -> tuple[bytes, list[tuple[str, str]]]:
    """Decode HTTP/1.1 chunked transfer-encoding body with chunk extensions and trailers.

    Returns `(decoded_body, trailer_headers)`.
    """
    pos = 0
    n = len(raw)
    out = bytearray()
    trailers: list[tuple[str, str]] = []

    while True:
        crlf = raw.find(b"\r\n", pos)
        if crlf < 0:
            raise HTTPParseError("Truncated chunk size line")
        size_line = raw[pos:crlf].decode("latin-1")
        # Strip optional chunk extension (`;ext=val`)
        size_str = size_line.split(";", 1)[0].strip()
        if not size_str:
            raise HTTPParseError("Empty chunk size")
        try:
            size = int(size_str, 16)
        except ValueError as exc:
            raise HTTPParseError(f"Invalid hex chunk size: {size_str!r}") from exc
        if size < 0:
            raise HTTPParseError("Negative chunk size")
        pos = crlf + 2

        if size == 0:
            # Parse optional trailer headers terminated by empty line `\r\n`
            while True:
                t_end = raw.find(b"\r\n", pos)
                if t_end < 0:
                    raise HTTPParseError("Unterminated chunked trailer section")
                line = raw[pos:t_end]
                pos = t_end + 2
                if not line:
                    break
                decoded = line.decode("latin-1")
                if ":" not in decoded:
                    raise HTTPParseError(f"Malformed trailer header: {decoded!r}")
                k, v = decoded.split(":", 1)
                trailers.append((k.strip(), v.strip()))
            return bytes(out), trailers

        if pos + size + 2 > n:
            raise HTTPParseError("Truncated chunk data")
        out.extend(raw[pos : pos + size])
        pos += size
        if raw[pos : pos + 2] != b"\r\n":
            raise HTTPParseError("Missing CRLF after chunk payload")
        pos += 2
''',
    "httpx_mini/cookies.py": r'''from __future__ import annotations
from dataclasses import dataclass


@dataclass(frozen=True)
class Cookie:
    name: str
    value: str
    path: str | None = None
    max_age: int | None = None
    http_only: bool = False
    secure: bool = False
    same_site: str | None = None


def parse_cookies(header_values: list[str]) -> dict[str, str]:
    """Parse one or more Cookie request header values into a key-value dict."""
    out: dict[str, str] = {}
    for hdr in header_values:
        for part in hdr.split(";"):
            item = part.strip()
            if not item or "=" not in item:
                continue
            k, v = item.split("=", 1)
            k = k.strip()
            v = v.strip()
            if len(v) >= 2 and v[0] == '"' and v[-1] == '"':
                v = v[1:-1]
            if k:
                out[k] = v
    return out


def format_set_cookie(cookie: Cookie) -> str:
    if not cookie.name or any(c in cookie.name for c in " ;="):
        raise ValueError(f"Invalid cookie name: {cookie.name!r}")
    parts = [f"{cookie.name}={cookie.value}"]
    if cookie.path is not None:
        parts.append(f"Path={cookie.path}")
    if cookie.max_age is not None:
        parts.append(f"Max-Age={cookie.max_age}")
    if cookie.secure:
        parts.append("Secure")
    if cookie.http_only:
        parts.append("HttpOnly")
    if cookie.same_site is not None:
        if cookie.same_site not in ("Strict", "Lax", "None"):
            raise ValueError(f"Invalid SameSite value: {cookie.same_site!r}")
        parts.append(f"SameSite={cookie.same_site}")
    return "; ".join(parts)
''',
    "httpx_mini/parser.py": r'''from __future__ import annotations
from urllib.parse import unquote, unquote_plus
from .chunked import decode_chunked
from .cookies import parse_cookies
from .models import CaseInsensitiveHeaders, HTTPParseError, Request, Response


def parse_query_string(qs: str) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    if not qs:
        return out
    for part in qs.split("&"):
        if not part:
            continue
        if "=" in part:
            k, v = part.split("=", 1)
            out.setdefault(unquote_plus(k), []).append(unquote_plus(v))
        else:
            out.setdefault(unquote_plus(part), []).append("")
    return out


def parse_request(raw: bytes) -> Request:
    sep = raw.find(b"\r\n\r\n")
    if sep < 0:
        raise HTTPParseError("Incomplete HTTP request headers (missing CRLFCRLF)")
    head_bytes = raw[:sep]
    body_raw = raw[sep + 4 :]

    lines = head_bytes.decode("latin-1").split("\r\n")
    if not lines or not lines[0].strip():
        raise HTTPParseError("Empty HTTP request line")
    req_parts = lines[0].split(" ")
    if len(req_parts) != 3:
        raise HTTPParseError(f"Malformed request line: {lines[0]!r}")
    method, target, version = req_parts
    method = method.upper()
    if version not in ("HTTP/1.0", "HTTP/1.1"):
        raise HTTPParseError(f"Unsupported HTTP version: {version!r}")

    headers = CaseInsensitiveHeaders()
    for line in lines[1:]:
        if ":" not in line:
            raise HTTPParseError(f"Malformed header line: {line!r}")
        k, v = line.split(":", 1)
        if not k or any(ch.isspace() for ch in k):
            raise HTTPParseError(f"Invalid header name: {k!r}")
        headers.add(k, v.strip())

    if version == "HTTP/1.1" and not headers.has("Host"):
        raise HTTPParseError("HTTP/1.1 request missing required Host header")

    if "?" in target:
        raw_path, raw_qs = target.split("?", 1)
    else:
        raw_path, raw_qs = target, ""
    path = unquote(raw_path)
    query = parse_query_string(raw_qs)

    te_vals = [v.strip().lower() for v in headers.get_all("Transfer-Encoding")]
    is_chunked = any("chunked" in v for v in te_vals)
    trailers = CaseInsensitiveHeaders()

    if is_chunked:
        # RFC 9112: Transfer-Encoding overrides Content-Length when both are present
        body, tr_list = decode_chunked(body_raw)
        for tk, tv in tr_list:
            trailers.add(tk, tv)
    elif headers.has("Content-Length"):
        cl_vals = headers.get_all("Content-Length")
        if len(set(cl_vals)) > 1:
            raise HTTPParseError("Conflicting duplicate Content-Length headers")
        try:
            cl = int(cl_vals[0])
        except ValueError as exc:
            raise HTTPParseError(f"Invalid Content-Length: {cl_vals[0]!r}") from exc
        if cl < 0:
            raise HTTPParseError("Negative Content-Length")
        if len(body_raw) < cl:
            raise HTTPParseError(f"Truncated body: expected {cl} bytes, got {len(body_raw)}")
        body = body_raw[:cl]
    else:
        body = body_raw

    cookies = parse_cookies(headers.get_all("Cookie"))
    return Request(
        method=method,
        raw_target=target,
        path=path,
        query=query,
        version=version,
        headers=headers,
        body=body,
        trailers=trailers,
        cookies=cookies,
    )


def serialize_response(resp: Response, *, head_only: bool = False) -> bytes:
    hdrs = CaseInsensitiveHeaders(resp.headers.items_multi())
    if not hdrs.has("Content-Length") and resp.status not in (204, 304):
        hdrs.set("Content-Length", str(len(resp.body)))
    lines = [f"HTTP/1.1 {resp.status} {resp.reason}"]
    for k, v in hdrs.items_multi():
        lines.append(f"{k}: {v}")
    head = ("\r\n".join(lines) + "\r\n\r\n").encode("latin-1")
    if head_only or resp.status in (204, 304):
        return head
    return head + resp.body
''',
    "httpx_mini/router.py": r'''from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class RouteMatch:
    handler: Callable[..., Any]
    params: dict[str, str]
    pattern: str


def _normalize_path(path: str) -> str:
    if not path or not path.startswith("/"):
        path = "/" + path
    if len(path) > 1 and path.endswith("/"):
        path = path.rstrip("/")
    return path


def _split_segments(path: str) -> list[str]:
    norm = _normalize_path(path)
    if norm == "/":
        return []
    return norm[1:].split("/")


class Router:
    """Priority HTTP router: static segments > param (:name) > wildcard (*rest), with 405 Allow & HEAD fallback."""

    def __init__(self) -> None:
        # list of (method, pattern, segments, handler)
        self._routes: list[tuple[str, str, list[str], Callable[..., Any]]] = []

    def add_route(self, method: str, pattern: str, handler: Callable[..., Any]) -> None:
        segs = _split_segments(pattern)
        for i, s in enumerate(segs):
            if s.startswith("*") and i != len(segs) - 1:
                raise ValueError(f"Wildcard segment {s!r} must be the final segment in {pattern!r}")
        self._routes.append((method.upper(), _normalize_path(pattern), segs, handler))

    def _match_pattern(self, pattern_segs: list[str], req_segs: list[str]) -> tuple[tuple[int, ...], dict[str, str]] | None:
        params: dict[str, str] = {}
        scores: list[int] = []
        pi = 0
        ri = 0
        while pi < len(pattern_segs):
            pseg = pattern_segs[pi]
            if pseg.startswith("*"):
                name = pseg[1:] or "rest"
                params[name] = "/".join(req_segs[ri:])
                scores.append(1)  # lowest priority
                return tuple(scores), params
            if ri >= len(req_segs):
                return None
            if pseg.startswith(":"):
                params[pseg[1:]] = req_segs[ri]
                scores.append(2)  # medium priority
            elif pseg == req_segs[ri]:
                scores.append(3)  # highest priority (static)
            else:
                return None
            pi += 1
            ri += 1
        if ri != len(req_segs):
            return None
        return tuple(scores), params

    def resolve(self, method: str, path: str) -> tuple[RouteMatch | None, list[str]]:
        """Resolve `(method, path)` returning `(best_match, allowed_methods)`.

        Priority rule: static (3) > param (2) > wildcard (1) lexicographically per segment.
        Automatically falls back from HEAD to GET if no explicit HEAD route exists.
        """
        m = method.upper()
        req_segs = _split_segments(path)

        matched_for_method: list[tuple[tuple[int, ...], int, RouteMatch]] = []
        matched_for_get: list[tuple[tuple[int, ...], int, RouteMatch]] = []
        allowed: set[str] = set()

        for idx, (rmethod, pat, psegs, handler) in enumerate(self._routes):
            res = self._match_pattern(psegs, req_segs)
            if res is None:
                continue
            score, params = res
            allowed.add(rmethod)
            if rmethod == "GET":
                allowed.add("HEAD")
            if rmethod == m:
                matched_for_method.append((score, -idx, RouteMatch(handler=handler, params=params, pattern=pat)))
            elif m == "HEAD" and rmethod == "GET":
                matched_for_get.append((score, -idx, RouteMatch(handler=handler, params=params, pattern=pat)))

        candidates = matched_for_method if matched_for_method else matched_for_get
        if not candidates:
            return None, sorted(allowed)
        candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return candidates[0][2], sorted(allowed)
''',
    "httpx_mini/app.py": r'''from __future__ import annotations
import hashlib
from typing import Any, Callable
from .models import CaseInsensitiveHeaders, HTTPParseError, Request, Response
from .parser import parse_request, serialize_response
from .router import Router


class HTTPApp:
    """Mini web framework with onion middleware, error handlers, ETag conditional GET, and HEAD stripping."""

    def __init__(self) -> None:
        self.router = Router()
        self._middlewares: list[Callable[[Request, Callable[[Request], Response]], Response]] = []
        self._error_handlers: dict[type[Exception], Callable[[Request, Exception], Response]] = {}

    def route(self, method: str, pattern: str):
        def deco(fn: Callable[[Request], Response]):
            self.router.add_route(method, pattern, fn)
            return fn
        return deco

    def use(self, mw: Callable[[Request, Callable[[Request], Response]], Response]) -> None:
        self._middlewares.append(mw)

    def on_error(self, exc_type: type[Exception], handler: Callable[[Request, Exception], Response]) -> None:
        self._error_handlers[exc_type] = handler

    def _find_error_handler(self, exc: Exception) -> Callable[[Request, Exception], Response] | None:
        for cls in type(exc).__mro__:
            if cls in self._error_handlers:
                return self._error_handlers[cls]
        return None

    def _dispatch_core(self, req: Request) -> Response:
        match, allowed = self.router.resolve(req.method, req.path)
        if match is None:
            if allowed:
                return Response(status=405, body=b"Method Not Allowed", headers={"Allow": ", ".join(allowed)})
            return Response(status=404, body=b"Not Found")
        req.params = dict(match.params)
        return match.handler(req)

    def handle_request(self, req: Request) -> Response:
        # Build onion chain: mw[0] wraps mw[1] wraps ... wraps core dispatch
        def call_next(idx: int) -> Callable[[Request], Response]:
            def _inner(r: Request) -> Response:
                if idx < len(self._middlewares):
                    return self._middlewares[idx](r, call_next(idx + 1))
                return self._dispatch_core(r)
            return _inner

        try:
            resp = call_next(0)(req)
        except Exception as exc:
            eh = self._find_error_handler(exc)
            if eh is not None:
                resp = eh(req, exc)
            else:
                resp = Response(status=500, body=f"Internal Error: {exc}".encode("utf-8"))

        # Conditional GET / HEAD ETag support (304 Not Modified)
        if req.method in ("GET", "HEAD") and resp.status == 200:
            if not resp.headers.has("ETag"):
                etag = f'"{hashlib.sha256(resp.body).hexdigest()[:16]}"'
                resp.headers.set("ETag", etag)
            inm = req.headers.get("If-None-Match")
            cur_etag = resp.headers.get("ETag")
            if inm is not None and cur_etag is not None:
                tags = [t.strip() for t in inm.split(",")]
                if "*" in tags or cur_etag in tags or f"W/{cur_etag}" in tags:
                    new_hdrs = CaseInsensitiveHeaders(resp.headers.items_multi())
                    return Response(status=304, body=b"", headers=new_hdrs)
        return resp

    def handle_raw(self, raw: bytes) -> bytes:
        try:
            req = parse_request(raw)
        except HTTPParseError as exc:
            return serialize_response(Response(status=400, body=str(exc).encode("utf-8")))
        resp = self.handle_request(req)
        return serialize_response(resp, head_only=(req.method == "HEAD"))
''',
    "tests/test_smoke.py": r'''from httpx_mini import HTTPApp, Response


def test_smoke_basic_get():
    app = HTTPApp()

    @app.route("GET", "/ping")
    def ping(req):
        return Response(200, b"pong")

    raw_resp = app.handle_raw(b"GET /ping HTTP/1.1\r\nHost: example.com\r\n\r\n")
    assert raw_resp.startswith(b"HTTP/1.1 200 OK\r\n")
    assert raw_resp.endswith(b"\r\n\r\npong")
''',
}

_HIDDEN_TESTS: dict[str, str] = {
    "tests/test_hidden.py": r'''import pytest
from httpx_mini import (
    Cookie,
    HTTPApp,
    HTTPParseError,
    Response,
    decode_chunked,
    encode_chunked,
    format_set_cookie,
    parse_cookies,
    parse_request,
    serialize_response,
)


def test_chunked_extensions_trailers_and_te_override():
    chunked = encode_chunked(b"hello chunked world!", chunk_size=12, trailers={"X-Checksum": "abc123"})
    # Insert a chunk extension on the first chunk
    chunked = chunked.replace(b"c\r\n", b"c;ext=1;foo=bar\r\n", 1)
    raw = (
        b"POST /upload HTTP/1.1\r\n"
        b"Host: api.test\r\n"
        b"Content-Length: 999\r\n"
        b"Transfer-Encoding: chunked\r\n\r\n"
        + chunked
    )
    req = parse_request(raw)
    assert req.body == b"hello chunked world!"
    assert req.trailers.get("x-checksum") == "abc123"
    with pytest.raises(HTTPParseError):
        decode_chunked(b"5\r\nabc")


def test_router_priority_static_param_wildcard_and_405_head():
    app = HTTPApp()
    app.route("GET", "/files/*path")(lambda r: Response(200, f"wild:{r.params['path']}".encode()))
    app.route("GET", "/files/:id")(lambda r: Response(200, f"param:{r.params['id']}".encode()))
    app.route("GET", "/files/latest")(lambda r: Response(200, b"static:latest"))
    app.route("POST", "/files/latest")(lambda r: Response(201, b"created"))

    assert app.handle_request(parse_request(b"GET /files/latest/ HTTP/1.1\r\nHost: x\r\n\r\n")).body == b"static:latest"
    assert app.handle_request(parse_request(b"GET /files/42 HTTP/1.1\r\nHost: x\r\n\r\n")).body == b"param:42"
    assert app.handle_request(parse_request(b"GET /files/a/b/c HTTP/1.1\r\nHost: x\r\n\r\n")).body == b"wild:a/b/c"

    # 405 Method Not Allowed with Allow header (includes HEAD because GET exists!)
    r405 = app.handle_request(parse_request(b"DELETE /files/latest HTTP/1.1\r\nHost: x\r\n\r\n"))
    assert r405.status == 405
    allow = {x.strip() for x in r405.headers.get("Allow").split(",")}
    assert allow == {"GET", "HEAD", "POST"}

    # HEAD auto-fallback returns Content-Length of GET body with EMPTY wire body!
    raw_head = app.handle_raw(b"HEAD /files/latest HTTP/1.1\r\nHost: x\r\n\r\n")
    head_part, body_part = raw_head.split(b"\r\n\r\n", 1)
    assert b"Content-Length: 13" in head_part and body_part == b""


def test_onion_middleware_order_and_error_recovery():
    app = HTTPApp()
    trace = []

    def mw1(req, nxt):
        trace.append("mw1_before")
        resp = nxt(req)
        trace.append("mw1_after")
        resp.headers.set("X-MW1", "1")
        return resp

    def mw2(req, nxt):
        trace.append("mw2_before")
        try:
            resp = nxt(req)
        finally:
            trace.append("mw2_finally")
        return resp

    app.use(mw1)
    app.use(mw2)

    class CustomAuthErr(PermissionError):
        pass

    app.on_error(PermissionError, lambda req, exc: Response(403, f"denied:{exc}".encode()))
    app.route("GET", "/ok")(lambda r: (trace.append("handler"), Response(200, b"ok"))[1])
    app.route("GET", "/secret")(lambda r: (_ for _ in ()).throw(CustomAuthErr("no_token")))

    resp1 = app.handle_request(parse_request(b"GET /ok HTTP/1.1\r\nHost: x\r\n\r\n"))
    assert resp1.status == 200 and resp1.headers.get("x-mw1") == "1"
    assert trace == ["mw1_before", "mw2_before", "handler", "mw2_finally", "mw1_after"]

    trace.clear()
    resp2 = app.handle_request(parse_request(b"GET /secret HTTP/1.1\r\nHost: x\r\n\r\n"))
    assert resp2.status == 403 and resp2.body == b"denied:no_token"
    assert trace == ["mw1_before", "mw2_before", "mw2_finally"]


def test_etag_conditional_get_and_304():
    app = HTTPApp()
    app.route("GET", "/doc")(lambda r: Response(200, b"document-v1"))
    r1 = app.handle_request(parse_request(b"GET /doc HTTP/1.1\r\nHost: x\r\n\r\n"))
    etag = r1.headers.get("ETag")
    assert etag and etag.startswith('"')
    raw_304 = app.handle_raw(f"GET /doc HTTP/1.1\r\nHost: x\r\nIf-None-Match: \"other\", {etag}\r\n\r\n".encode())
    assert raw_304.startswith(b"HTTP/1.1 304 Not Modified\r\n")
    assert raw_304.endswith(b"\r\n\r\n")


def test_query_percent_decoding_headers_and_cookies():
    raw = (
        b"GET /users/John%20Doe?tag=a%2Bb&tag=c+d&flag HTTP/1.1\r\n"
        b"Host: x\r\n"
        b"Cookie: sid=\"abc123\"; theme=dark\r\n"
        b"Cookie: lang=en\r\n"
        b"X-Dup: one\r\n"
        b"x-dup: two\r\n\r\n"
    )
    req = parse_request(raw)
    assert req.path == "/users/John Doe"
    assert req.query == {"tag": ["a+b", "c d"], "flag": [""]}
    assert req.cookies == {"sid": "abc123", "theme": "dark", "lang": "en"}
    assert req.headers.get("X-DUP") == "one, two"
    assert req.headers.get_all("X-Dup") == ["one", "two"]

    sc = format_set_cookie(Cookie("sid", "xyz", path="/", max_age=3600, secure=True, http_only=True, same_site="Strict"))
    assert sc == "sid=xyz; Path=/; Max-Age=3600; Secure; HttpOnly; SameSite=Strict"


def test_http_validation_host_and_conflicting_cl():
    with pytest.raises(HTTPParseError):
        parse_request(b"GET / HTTP/1.1\r\n\r\n")  # Missing Host
    with pytest.raises(HTTPParseError):
        parse_request(b"POST / HTTP/1.1\r\nHost: x\r\nContent-Length: 5\r\nContent-Length: 10\r\n\r\nhello")
    with pytest.raises(HTTPParseError):
        parse_request(b"POST / HTTP/1.1\r\nHost: x\r\nContent-Length: 10\r\n\r\nshort")
''',
}

REPO_HTTP_SERVER = HardRepoBlueprint(
    repo_id="http_server",
    split="train",
    summary="HTTP/1.1 parser, chunked transfer-encoding codec, priority router, onion middleware, ETag 304, and cookie manager",
    files=_FILES,
    hidden_tests=_HIDDEN_TESTS,
    tasks=(
        HardTaskSpec(
            task_id="http_01_chunked_ext_trailers_and_te",
            kind="compound_bug",
            category="http_chunked",
            title="Chunked decoder crashes on chunk extensions, drops trailers, and lets Content-Length override Transfer-Encoding",
            description=(
                "Three RFC 9112 chunked transfer-encoding issues were reported:\n"
                "1. Chunk size lines containing optional chunk extensions (e.g. `5;ext=1`) fail hex parsing.\n"
                "2. Trailer headers after the `0\\r\\n` terminator are ignored instead of being populated on `Request.trailers`.\n"
                "3. When both `Content-Length` and `Transfer-Encoding: chunked` headers appear on a request, "
                "`Content-Length` takes precedence instead of `Transfer-Encoding`.\n\n"
                "Fix chunked decoding and parser precedence across `chunked.py` and `parser.py`."
            ),
            mutations=(
                ("httpx_mini/chunked.py", "        # Strip optional chunk extension (`;ext=val`)\n        size_str = size_line.split(\";\", 1)[0].strip()", "        size_str = size_line.strip()"),
                ("httpx_mini/chunked.py", "                k, v = decoded.split(\":\", 1)\n                trailers.append((k.strip(), v.strip()))", "                pass"),
                ("httpx_mini/parser.py", "    if is_chunked:\n        # RFC 9112: Transfer-Encoding overrides Content-Length when both are present\n        body, tr_list = decode_chunked(body_raw)\n        for tk, tv in tr_list:\n            trailers.add(tk, tv)\n    elif headers.has(\"Content-Length\"):", "    if headers.has(\"Content-Length\") and not is_chunked:\n        pass\n    if headers.has(\"Content-Length\"):\n        cl = int(headers.get_all(\"Content-Length\")[0])\n        body = body_raw[:cl]\n    elif is_chunked:\n        body, tr_list = decode_chunked(body_raw)\n        for tk, tv in tr_list:\n            trailers.add(tk, tv)\n    elif False:"),
            ),
        ),
        HardTaskSpec(
            task_id="http_02_router_priority_and_trailing_slash",
            kind="compound_bug",
            category="routing",
            title="Wildcard route shadows static/param routes registered later and trailing slashes 404",
            description=(
                "URL routing ignores specificity priority and trailing slash normalization:\n"
                "1. When `/files/*path` is registered before `/files/:id` and `/files/latest`, `/files/latest` matches "
                "the wildcard instead of respecting `static > :param > *wildcard` priority.\n"
                "2. Requests with a trailing slash like `/files/latest/` fail to match `/files/latest`.\n\n"
                "Fix path normalization and priority tie-breaking in `httpx_mini/router.py`."
            ),
            mutations=(
                ("httpx_mini/router.py", "    if len(path) > 1 and path.endswith(\"/\"):\n        path = path.rstrip(\"/\")", "    pass"),
                ("httpx_mini/router.py", "        candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)\n        return candidates[0][2], sorted(allowed)", "        return candidates[0][2], sorted(allowed)"),
            ),
        ),
        HardTaskSpec(
            task_id="http_03_head_fallback_and_405_allow",
            kind="feature_impl",
            category="http_methods",
            title="Implement 405 Method Not Allowed with Allow header and automatic HEAD-to-GET fallback",
            description=(
                "Implement RFC 9110 method handling across `router.py`, `parser.py`, and `app.py`:\n"
                "1. When a path matches registered routes for other methods, return `405 Method Not Allowed` with an "
                "`Allow` header listing all allowed methods (including `HEAD` whenever `GET` is registered!).\n"
                "2. When a `HEAD` request arrives for a path with a `GET` route (and no explicit `HEAD` route), run the "
                "`GET` handler, compute `Content-Length` from the full response body, and strip the body bytes on the wire."
            ),
            mutations=(
                ("httpx_mini/router.py", "            if rmethod == \"GET\":\n                allowed.add(\"HEAD\")\n            if rmethod == m:\n                matched_for_method.append((score, -idx, RouteMatch(handler=handler, params=params, pattern=pat)))\n            elif m == \"HEAD\" and rmethod == \"GET\":\n                matched_for_get.append((score, -idx, RouteMatch(handler=handler, params=params, pattern=pat)))", "            if rmethod == m:\n                matched_for_method.append((score, -idx, RouteMatch(handler=handler, params=params, pattern=pat)))"),
                ("httpx_mini/parser.py", "    if head_only or resp.status in (204, 304):\n        return head", "    if resp.status == 204:\n        return head"),
            ),
        ),
        HardTaskSpec(
            task_id="http_04_middleware_onion_order_and_mro_errors",
            kind="compound_bug",
            category="middleware",
            title="Middleware executes in reverse order and error handlers miss exception subclasses",
            description=(
                "Two framework dispatch bugs in `httpx_mini/app.py`:\n"
                "1. Middlewares registered via `app.use(mw1); app.use(mw2)` run inside-out (`mw2` before `mw1`) instead of "
                "outer-to-inner onion order (`mw1_before -> mw2_before -> handler -> mw2_after -> mw1_after`).\n"
                "2. Error handlers registered via `app.on_error(PermissionError, fn)` do not catch subclasses (e.g. "
                "`CustomAuthErr(PermissionError)`), returning 500 instead.\n\n"
                "Fix middleware composition and MRO-based exception lookup in `httpx_mini/app.py`."
            ),
            mutations=(
                ("httpx_mini/app.py", "    def _find_error_handler(self, exc: Exception) -> Callable[[Request, Exception], Response] | None:\n        for cls in type(exc).__mro__:\n            if cls in self._error_handlers:\n                return self._error_handlers[cls]\n        return None", "    def _find_error_handler(self, exc: Exception) -> Callable[[Request, Exception], Response] | None:\n        return self._error_handlers.get(type(exc))"),
                ("httpx_mini/app.py", "        def call_next(idx: int) -> Callable[[Request], Response]:\n            def _inner(r: Request) -> Response:\n                if idx < len(self._middlewares):\n                    return self._middlewares[idx](r, call_next(idx + 1))\n                return self._dispatch_core(r)\n            return _inner", "        def call_next(idx: int) -> Callable[[Request], Response]:\n            rev = list(reversed(self._middlewares))\n            def _inner(r: Request) -> Response:\n                if idx < len(rev):\n                    return rev[idx](r, call_next(idx + 1))\n                return self._dispatch_core(r)\n            return _inner"),
            ),
        ),
        HardTaskSpec(
            task_id="http_05_etag_conditional_304",
            kind="feature_impl",
            category="caching_etag",
            title="Implement automatic ETag generation and If-None-Match 304 Not Modified responses",
            description=(
                "Implement HTTP conditional GET/HEAD caching in `httpx_mini/app.py` and `httpx_mini/parser.py`:\n"
                "1. For `GET`/`HEAD` responses with status 200, if no `ETag` header is set, generate a quoted strong ETag "
                "(e.g. `\"<sha256_prefix>\"`) and attach it.\n"
                "2. If the request carries `If-None-Match` (supporting comma-separated entity-tags, weak `W/...` match, "
                "or `*`) matching the response `ETag`, return `304 Not Modified` with empty body and preserved headers.\n"
                "3. `serialize_response` must NOT emit a body or `Content-Length` for `304` responses."
            ),
            mutations=(
                ("httpx_mini/app.py", "        # Conditional GET / HEAD ETag support (304 Not Modified)\n"
                "        if req.method in (\"GET\", \"HEAD\") and resp.status == 200:\n"
                "            if not resp.headers.has(\"ETag\"):\n"
                "                etag = f'\"{hashlib.sha256(resp.body).hexdigest()[:16]}\"'\n"
                "                resp.headers.set(\"ETag\", etag)\n"
                "            inm = req.headers.get(\"If-None-Match\")\n"
                "            cur_etag = resp.headers.get(\"ETag\")\n"
                "            if inm is not None and cur_etag is not None:\n"
                "                tags = [t.strip() for t in inm.split(\",\")]\n"
                "                if \"*\" in tags or cur_etag in tags or f\"W/{cur_etag}\" in tags:\n"
                "                    new_hdrs = CaseInsensitiveHeaders(resp.headers.items_multi())\n"
                "                    return Response(status=304, body=b\"\", headers=new_hdrs)", "        pass"),
            ),
        ),
        HardTaskSpec(
            task_id="http_06_query_percent_and_multivalue",
            kind="compound_bug",
            category="url_parsing",
            title="Percent-encoded paths, plus signs in query params, and duplicate query keys fail parsing",
            description=(
                "URL parsing in `httpx_mini/parser.py` has three defects:\n"
                "1. Percent-encoded characters in paths (e.g. `/users/John%20Doe`) remain un-decoded.\n"
                "2. Repeated query parameters (`?tag=a&tag=b`) overwrite earlier values instead of accumulating a list.\n"
                "3. Query values containing `+` (space) vs `%2B` (literal `+`) and valueless flags (`&flag`) are parsed incorrectly.\n\n"
                "Fix path percent-decoding and `parse_query_string` in `httpx_mini/parser.py`."
            ),
            mutations=(
                ("httpx_mini/parser.py", "        if \"=\" in part:\n            k, v = part.split(\"=\", 1)\n            out.setdefault(unquote_plus(k), []).append(unquote_plus(v))\n        else:\n            out.setdefault(unquote_plus(part), []).append(\"\")", "        if \"=\" in part:\n            k, v = part.split(\"=\", 1)\n            out[k] = [v]"),
                ("httpx_mini/parser.py", "    path = unquote(raw_path)", "    path = raw_path"),
            ),
        ),
        HardTaskSpec(
            task_id="http_07_cookies_multi_header_and_quotes",
            kind="compound_bug",
            category="cookies",
            title="Cookie parser drops quoted values and multiple Cookie headers; Set-Cookie omits attributes",
            description=(
                "Cookie handling across `httpx_mini/cookies.py` and `httpx_mini/parser.py` has three bugs:\n"
                "1. Multiple `Cookie` request headers only parse the first header instead of merging all of them.\n"
                "2. Quoted cookie values like `sid=\"abc123\"` keep surrounding double quotes.\n"
                "3. `format_set_cookie` omits `Secure`, `HttpOnly`, and `SameSite` validation/formatting.\n\n"
                "Fix cookie parsing and `Set-Cookie` serialization."
            ),
            mutations=(
                ("httpx_mini/cookies.py", "            if len(v) >= 2 and v[0] == '\"' and v[-1] == '\"':\n                v = v[1:-1]", "            pass"),
                ("httpx_mini/cookies.py", "    if cookie.secure:\n        parts.append(\"Secure\")\n    if cookie.http_only:\n        parts.append(\"HttpOnly\")\n    if cookie.same_site is not None:\n        if cookie.same_site not in (\"Strict\", \"Lax\", \"None\"):\n            raise ValueError(f\"Invalid SameSite value: {cookie.same_site!r}\")\n        parts.append(f\"SameSite={cookie.same_site}\")", "    pass"),
                ("httpx_mini/parser.py", "    cookies = parse_cookies(headers.get_all(\"Cookie\"))", "    cookies = parse_cookies(headers.get_all(\"Cookie\")[:1])"),
            ),
        ),
        HardTaskSpec(
            task_id="http_08_case_insensitive_multi_headers",
            kind="compound_bug",
            category="headers",
            title="Duplicate HTTP headers overwrite instead of combining and lookup is case-sensitive",
            description=(
                "HTTP header handling in `httpx_mini/models.py` violates RFC 9110:\n"
                "1. Repeated headers with different casing (`X-Dup: one` and `x-dup: two`) overwrite each other instead "
                "of preserving all values (`get_all` returning `['one', 'two']` and `get` returning `'one, two'`).\n"
                "2. `headers.get('X-DUP')` fails when casing differs from insertion.\n\n"
                "Fix `CaseInsensitiveHeaders` in `httpx_mini/models.py`."
            ),
            mutations=(
                ("httpx_mini/models.py", "    def add(self, name: str, value: str) -> None:\n        lk = name.lower()\n        if lk in self._store:\n            self._store[lk][1].append(str(value))\n        else:\n            self._store[lk] = (name, [str(value)])", "    def add(self, name: str, value: str) -> None:\n        lk = name.lower()\n        self._store[lk] = (name, [str(value)])"),
                ("httpx_mini/models.py", "    def get(self, name: str, default: str | None = None) -> str | None:\n        entry = self._store.get(name.lower())\n        if not entry:\n            return default\n        return \", \".join(entry[1])", "    def get(self, name: str, default: str | None = None) -> str | None:\n        entry = self._store.get(name.lower())\n        if not entry:\n            return default\n        return entry[1][0]"),
            ),
        ),
        HardTaskSpec(
            task_id="http_09_request_smuggling_and_host_validation",
            kind="compound_bug",
            category="security_validation",
            title="Parser accepts HTTP/1.1 without Host, conflicting Content-Length headers, and truncated bodies",
            description=(
                "Security hardening tests flagged three HTTP/1.1 request parsing vulnerabilities in `httpx_mini/parser.py`:\n"
                "1. HTTP/1.1 requests lacking a `Host` header are accepted instead of raising `HTTPParseError`.\n"
                "2. Requests with conflicting duplicate `Content-Length` headers (smuggling vector!) are accepted instead "
                "of raising `HTTPParseError`.\n"
                "3. Requests whose body is shorter than `Content-Length` silently return truncated bytes instead of "
                "raising `HTTPParseError`.\n\n"
                "Fix all three validations in `httpx_mini/parser.py`."
            ),
            mutations=(
                ("httpx_mini/parser.py", "    if version == \"HTTP/1.1\" and not headers.has(\"Host\"):\n        raise HTTPParseError(\"HTTP/1.1 request missing required Host header\")", "    pass"),
                ("httpx_mini/parser.py", "        if len(set(cl_vals)) > 1:\n            raise HTTPParseError(\"Conflicting duplicate Content-Length headers\")", "        pass"),
                ("httpx_mini/parser.py", "        if len(body_raw) < cl:\n            raise HTTPParseError(f\"Truncated body: expected {cl} bytes, got {len(body_raw)}\")", "        pass"),
            ),
        ),
        HardTaskSpec(
            task_id="http_10_chunked_encoder_and_decoder_impl",
            kind="feature_impl",
            category="http_chunked",
            title="Implement RFC 9112 encode_chunked and decode_chunked with extensions and trailers",
            description=(
                "Implement `encode_chunked(data, *, chunk_size=16, trailers=None)` and `decode_chunked(raw)` in `httpx_mini/chunked.py`:\n"
                "1. `encode_chunked`: split `data` into chunks of at most `chunk_size` bytes formatted as `<hex_len>\\r\\n<bytes>\\r\\n`, "
                "terminated by `0\\r\\n`, optional `<key>: <val>\\r\\n` trailers, and final `\\r\\n`.\n"
                "2. `decode_chunked`: parse hex sizes stripping `;ext=...` chunk extensions, validate CRLF terminators and "
                "full chunk lengths (raising `HTTPParseError` on truncation/bad hex/missing CRLF), parse trailing headers "
                "until empty `\\r\\n`, and return `(decoded_bytes, [(k, v), ...])`."
            ),
            mutations=(
                ("httpx_mini/chunked.py", "def decode_chunked(raw: bytes) -> tuple[bytes, list[tuple[str, str]]]:\n"
                "    \"\"\"Decode HTTP/1.1 chunked transfer-encoding body with chunk extensions and trailers.\n\n"
                "    Returns `(decoded_body, trailer_headers)`.\n"
                "    \"\"\"\n"
                "    pos = 0\n"
                "    n = len(raw)\n"
                "    out = bytearray()\n"
                "    trailers: list[tuple[str, str]] = []\n\n"
                "    while True:\n"
                "        crlf = raw.find(b\"\\r\\n\", pos)\n"
                "        if crlf < 0:\n"
                "            raise HTTPParseError(\"Truncated chunk size line\")\n"
                "        size_line = raw[pos:crlf].decode(\"latin-1\")\n"
                "        # Strip optional chunk extension (`;ext=val`)\n"
                "        size_str = size_line.split(\";\", 1)[0].strip()\n"
                "        if not size_str:\n"
                "            raise HTTPParseError(\"Empty chunk size\")\n"
                "        try:\n"
                "            size = int(size_str, 16)\n"
                "        except ValueError as exc:\n"
                "            raise HTTPParseError(f\"Invalid hex chunk size: {size_str!r}\") from exc\n"
                "        if size < 0:\n"
                "            raise HTTPParseError(\"Negative chunk size\")\n"
                "        pos = crlf + 2\n\n"
                "        if size == 0:\n"
                "            # Parse optional trailer headers terminated by empty line `\\r\\n`\n"
                "            while True:\n"
                "                t_end = raw.find(b\"\\r\\n\", pos)\n"
                "                if t_end < 0:\n"
                "                    raise HTTPParseError(\"Unterminated chunked trailer section\")\n"
                "                line = raw[pos:t_end]\n"
                "                pos = t_end + 2\n"
                "                if not line:\n"
                "                    break\n"
                "                decoded = line.decode(\"latin-1\")\n"
                "                if \":\" not in decoded:\n"
                "                    raise HTTPParseError(f\"Malformed trailer header: {decoded!r}\")\n"
                "                k, v = decoded.split(\":\", 1)\n"
                "                trailers.append((k.strip(), v.strip()))\n"
                "            return bytes(out), trailers\n\n"
                "        if pos + size + 2 > n:\n"
                "            raise HTTPParseError(\"Truncated chunk data\")\n"
                "        out.extend(raw[pos : pos + size])\n"
                "        pos += size\n"
                "        if raw[pos : pos + 2] != b\"\\r\\n\":\n"
                "            raise HTTPParseError(\"Missing CRLF after chunk payload\")\n"
                "        pos += 2", "def decode_chunked(raw: bytes) -> tuple[bytes, list[tuple[str, str]]]:\n    raise HTTPParseError(\"decode_chunked not implemented\")"),
            ),
        ),
        HardTaskSpec(
            task_id="http_11_wildcard_param_extraction",
            kind="feature_impl",
            category="routing",
            title="Implement wildcard (*rest) and named parameter (:id) route matching with specificity ranking",
            description=(
                "Complete `Router._match_pattern` and `Router.resolve` in `httpx_mini/router.py`:\n"
                "1. Static segments match literally (priority 3), `:name` matches one segment into `params[name]` (priority 2), "
                "and trailing `*name` matches zero or more remaining segments joined by `'/'` into `params[name]` (priority 1).\n"
                "2. Select the highest-priority matching route (lexicographic segment score, breaking ties by registration order)."
            ),
            mutations=(
                ("httpx_mini/router.py", "            if pseg.startswith(\"*\"):\n                name = pseg[1:] or \"rest\"\n                params[name] = \"/\".join(req_segs[ri:])\n                scores.append(1)  # lowest priority\n                return tuple(scores), params\n            if ri >= len(req_segs):\n                return None\n            if pseg.startswith(\":\"):\n                params[pseg[1:]] = req_segs[ri]\n                scores.append(2)  # medium priority\n            elif pseg == req_segs[ri]:\n                scores.append(3)  # highest priority (static)", "            if ri >= len(req_segs):\n                return None\n            if pseg == req_segs[ri]:\n                scores.append(3)"),
            ),
        ),
        HardTaskSpec(
            task_id="http_12_app_405_and_params_binding",
            kind="compound_bug",
            category="dispatch",
            title="App returns 404 instead of 405 on wrong method and does not bind route params to Request",
            description=(
                "In `httpx_mini/app.py`:\n"
                "1. When a path exists for `GET`/`POST` but receives `DELETE`, `_dispatch_core` returns 404 instead of "
                "`405 Method Not Allowed` with the `Allow` header.\n"
                "2. Matched route parameters (`match.params`) are never attached to `req.params` before calling the handler.\n\n"
                "Fix `_dispatch_core` in `httpx_mini/app.py`."
            ),
            mutations=(
                ("httpx_mini/app.py", "        if match is None:\n            if allowed:\n                return Response(status=405, body=b\"Method Not Allowed\", headers={\"Allow\": \", \".join(allowed)})\n            return Response(status=404, body=b\"Not Found\")\n        req.params = dict(match.params)", "        if match is None:\n            return Response(status=404, body=b\"Not Found\")"),
            ),
        ),
        HardTaskSpec(
            task_id="http_13_serialize_response_cl_and_head",
            kind="compound_bug",
            category="serialization",
            title="Response serializer omits Content-Length and leaks response body on HEAD and 304",
            description=(
                "Response serialization in `httpx_mini/parser.py` has two bugs:\n"
                "1. Responses without an explicit `Content-Length` do not get an automatic `Content-Length: <len(body)>` header.\n"
                "2. `HEAD` and `304 Not Modified` responses still append `resp.body` after the headers.\n\n"
                "Fix `serialize_response` in `httpx_mini/parser.py`."
            ),
            mutations=(
                ("httpx_mini/parser.py", "    if not hdrs.has(\"Content-Length\") and resp.status not in (204, 304):\n        hdrs.set(\"Content-Length\", str(len(resp.body)))", "    pass"),
                ("httpx_mini/parser.py", "    if head_only or resp.status in (204, 304):\n        return head", "    if False:\n        return head"),
            ),
        ),
        HardTaskSpec(
            task_id="http_14_middleware_exception_propagation",
            kind="compound_bug",
            category="middleware",
            title="Middleware finally blocks skipped and unhandled exceptions crash handle_request instead of 500/handler",
            description=(
                "Error propagation through middleware in `httpx_mini/app.py` is broken:\n"
                "1. Exceptions raised inside route handlers bypass error handlers registered with `app.on_error(...)`.\n"
                "2. Middleware wrappers are never invoked around `_dispatch_core` when middlewares are registered.\n\n"
                "Fix the onion middleware pipeline and exception dispatch in `httpx_mini/app.py`."
            ),
            mutations=(
                ("httpx_mini/app.py", "        try:\n            resp = call_next(0)(req)\n        except Exception as exc:\n            eh = self._find_error_handler(exc)\n            if eh is not None:\n                resp = eh(req, exc)\n            else:\n                resp = Response(status=500, body=f\"Internal Error: {exc}\".encode(\"utf-8\"))", "        resp = self._dispatch_core(req)"),
            ),
        ),
        HardTaskSpec(
            task_id="http_15_cookie_formatting_and_validation",
            kind="feature_impl",
            category="cookies",
            title="Implement parse_cookies and format_set_cookie with full attribute validation",
            description=(
                "Implement `parse_cookies(header_values)` and `format_set_cookie(cookie)` in `httpx_mini/cookies.py`:\n"
                "1. `parse_cookies` merges all `Cookie` headers, splits `;`, trims whitespace, strips matching double quotes "
                "around values, and ignores malformed segments without `=`.\n"
                "2. `format_set_cookie` validates cookie name (non-empty, no spaces/`;`/`=`) and `SameSite` (`Strict`, `Lax`, "
                "`None`), raising `ValueError` if invalid, and formats `name=value; Path=...; Max-Age=...; Secure; HttpOnly; SameSite=...`."
            ),
            mutations=(
                ("httpx_mini/cookies.py", "def format_set_cookie(cookie: Cookie) -> str:\n    if not cookie.name or any(c in cookie.name for c in \" ;=\"):\n        raise ValueError(f\"Invalid cookie name: {cookie.name!r}\")\n    parts = [f\"{cookie.name}={cookie.value}\"]\n    if cookie.path is not None:\n        parts.append(f\"Path={cookie.path}\")\n    if cookie.max_age is not None:\n        parts.append(f\"Max-Age={cookie.max_age}\")\n    if cookie.secure:\n        parts.append(\"Secure\")\n    if cookie.http_only:\n        parts.append(\"HttpOnly\")\n    if cookie.same_site is not None:\n        if cookie.same_site not in (\"Strict\", \"Lax\", \"None\"):\n            raise ValueError(f\"Invalid SameSite value: {cookie.same_site!r}\")\n        parts.append(f\"SameSite={cookie.same_site}\")\n    return \"; \".join(parts)", "def format_set_cookie(cookie: Cookie) -> str:\n    return f\"{cookie.name}={cookie.value}\""),
                ("httpx_mini/cookies.py", "            if len(v) >= 2 and v[0] == '\"' and v[-1] == '\"':\n                v = v[1:-1]\n            if k:\n                out[k] = v", "            if k:\n                out[k] = v"),
            ),
        ),
        HardTaskSpec(
            task_id="http_16_etag_multi_tag_and_weak_match",
            kind="compound_bug",
            category="caching_etag",
            title="If-None-Match fails when client sends comma-separated ETag list or wildcard *",
            description=(
                "Conditional GET requests carrying multiple entity-tags in `If-None-Match` (e.g. "
                "`If-None-Match: \"old\", \"current\"`) or `*` always return `200 OK` instead of `304 Not Modified`, "
                "because the app compares the raw header string directly against the ETag.\n\n"
                "Fix `If-None-Match` parsing and comparison in `httpx_mini/app.py`."
            ),
            mutations=(
                ("httpx_mini/app.py", "                tags = [t.strip() for t in inm.split(\",\")]\n                if \"*\" in tags or cur_etag in tags or f\"W/{cur_etag}\" in tags:\n                    new_hdrs = CaseInsensitiveHeaders(resp.headers.items_multi())\n                    return Response(status=304, body=b\"\", headers=new_hdrs)", "                if inm == cur_etag:\n                    return Response(status=304, body=b\"\")"),
            ),
        ),
        HardTaskSpec(
            task_id="http_17_chunked_crlf_and_hex_errors",
            kind="compound_bug",
            category="http_chunked",
            title="Chunked decoder ignores missing chunk CRLF and fails on uppercase/lowercase hex sizes",
            description=(
                "Two chunked-framing bugs in `httpx_mini/chunked.py`:\n"
                "1. `decode_chunked` parses chunk sizes in base-10 instead of base-16 (hex), breaking chunks >= 10 bytes.\n"
                "2. Truncated chunks or missing trailing `\\r\\n` after chunk payloads are not rejected with `HTTPParseError`.\n\n"
                "Fix hex parsing and chunk framing validation in `httpx_mini/chunked.py`."
            ),
            mutations=(
                ("httpx_mini/chunked.py", "            size = int(size_str, 16)", "            size = int(size_str, 10)"),
                ("httpx_mini/chunked.py", "        if pos + size + 2 > n:\n            raise HTTPParseError(\"Truncated chunk data\")", "        if False:\n            raise HTTPParseError(\"Truncated\")"),
            ),
        ),
        HardTaskSpec(
            task_id="http_18_headers_get_all_and_preserve_multi",
            kind="compound_bug",
            category="headers",
            title="CaseInsensitiveHeaders.get_all fails case-insensitively and Set-Cookie/multi headers collapse",
            description=(
                "Header container defects in `httpx_mini/models.py` and `httpx_mini/parser.py`:\n"
                "1. `get_all` performs case-sensitive lookup, returning `[]` for `headers.get_all('X-Dup')` when stored as `x-dup`.\n"
                "2. `parse_request` uses `headers.set` instead of `headers.add`, losing duplicate headers like multiple `Cookie` or `X-Dup` headers.\n\n"
                "Fix header lookup and accumulation across `models.py` and `parser.py`."
            ),
            mutations=(
                ("httpx_mini/models.py", "    def get_all(self, name: str) -> list[str]:\n        entry = self._store.get(name.lower())", "    def get_all(self, name: str) -> list[str]:\n        entry = self._store.get(name)"),
                ("httpx_mini/parser.py", "        headers.add(k, v.strip())", "        headers.set(k, v.strip())"),
            ),
        ),
    ),
)
