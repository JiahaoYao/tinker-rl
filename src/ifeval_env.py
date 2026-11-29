"""Programmatic Verifiable Instruction-Following Environment (`IFEvalEnv`) & Dataset Builder.

Provides 100% deterministic, zero-LLM-judge constraint verifiers covering:
  - `word_count`: exact / min / max / range word limits
  - `bullet_count`: exact count of markdown bullet items (`- ` / `* `)
  - `numbered_list`: exact count of numbered items (`1. ... N.`)
  - `json_schema`: valid JSON object (raw or fenced), required keys, exact keys, value types, no extra prose
  - `required_keywords`: required words/phrases present (with optional min counts)
  - `forbidden_keywords`: forbidden words/phrases strictly absent
  - `casing`: `all_uppercase` or `all_lowercase`
  - `paragraph_count`: exact number of non-empty paragraphs separated by blank lines
  - `markdown_table`: valid GFM markdown table with required columns and exact data row count
  - `code_block`: required fenced code block language (+ AST/JSON syntax validation & optional no-prose rule)
  - `start_end`: exact prefix / suffix / wrapper delimiters
  - `concise_qa`: exact short factual/logic/arithmetic answer within strict word limit (ideal for `effort=0.0`)

Also builds `data/ifeval/train_ifeval.jsonl` (~400 tasks) and `data/ifeval/test_ifeval.jsonl`
(60 completely held-out tasks with 0% overlap in topics/prompts/QA items).
"""

from __future__ import annotations

import ast
import json
import random
import re
from pathlib import Path
from typing import Any

from math_grader import strip_thinking


# ---------------------------------------------------------------------------
# Programmatic Verifiers
# ---------------------------------------------------------------------------
_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:[''-][A-Za-z0-9]+)*")
_CODE_FENCE_RE = re.compile(r"```([A-Za-z0-9_+-]*)[ \t]*\r?\n(.*?)```", re.DOTALL)


def _count_words(text: str) -> int:
    return len(_WORD_RE.findall(text))


def _check_word_count(text: str, spec: dict[str, Any]) -> tuple[bool, str]:
    n = _count_words(text)
    if "exact" in spec and n != int(spec["exact"]):
        return False, f"word_count={n}, expected exact {spec['exact']}"
    if "min" in spec and n < int(spec["min"]):
        return False, f"word_count={n}, expected >= {spec['min']}"
    if "max" in spec and n > int(spec["max"]):
        return False, f"word_count={n}, expected <= {spec['max']}"
    return True, f"word_count={n}"


def _check_bullet_count(text: str, spec: dict[str, Any]) -> tuple[bool, str]:
    bullets = [ln for ln in text.splitlines() if re.match(r"^\s*[-*•]\s+\S", ln)]
    n = len(bullets)
    expected = int(spec["count"])
    if spec.get("only_bullets"):
        non_empty = [ln for ln in text.splitlines() if ln.strip()]
        if len(non_empty) != n:
            return False, f"found {len(non_empty) - n} non-bullet lines"
    if n != expected:
        return False, f"bullet_count={n}, expected {expected}"
    return True, f"bullet_count={n}"


def _check_numbered_list(text: str, spec: dict[str, Any]) -> tuple[bool, str]:
    items = [ln for ln in text.splitlines() if re.match(r"^\s*\d+[.)]\s+\S", ln)]
    n = len(items)
    expected = int(spec["count"])
    if n != expected:
        return False, f"numbered_items={n}, expected {expected}"
    # Verify sequential numbering 1..expected
    nums = [int(re.match(r"^\s*(\d+)[.)]", ln).group(1)) for ln in items]  # type: ignore[union-attr]
    if nums != list(range(1, expected + 1)):
        return False, f"numbering={nums}, expected 1..{expected}"
    return True, f"numbered_items={n}"


def _extract_json_candidate(text: str, *, allow_fence: bool = True, no_prose: bool = False) -> tuple[str | None, str]:
    stripped = text.strip()
    if no_prose:
        if stripped.startswith("```"):
            m = re.fullmatch(r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n?```", stripped, flags=re.DOTALL | re.IGNORECASE)
            if not m:
                return None, "extra prose or malformed JSON fence"
            return m.group(1).strip(), ""
        if stripped.startswith(("{", "[")):
            return stripped, ""
        return None, "expected JSON only without extra prose"

    if stripped.startswith(("{", "[")):
        try:
            json.loads(stripped)
            return stripped, ""
        except ValueError:
            pass
    if allow_fence:
        for lang, body in _CODE_FENCE_RE.findall(stripped):
            if lang.strip().lower() in ("", "json"):
                return body.strip(), ""
    m = re.search(r"(\{.*\}|\[.*\])", stripped, flags=re.DOTALL)
    if m:
        return m.group(1).strip(), ""
    return None, "no JSON payload found"


def _check_json_schema(text: str, spec: dict[str, Any]) -> tuple[bool, str]:
    raw_only = bool(spec.get("raw_only", False))
    no_prose = bool(spec.get("no_prose", False))
    if raw_only:
        stripped = text.strip()
        if "```" in stripped:
            return False, "raw JSON requested without markdown fences"
        cand = stripped
    else:
        cand, err = _extract_json_candidate(text, allow_fence=True, no_prose=no_prose)
        if cand is None:
            return False, err

    try:
        obj = json.loads(cand)
    except ValueError as exc:
        return False, f"invalid JSON: {exc}"

    expected_root = spec.get("root_type", "object")
    if expected_root == "object" and not isinstance(obj, dict):
        return False, f"expected JSON object, got {type(obj).__name__}"
    if expected_root == "array" and not isinstance(obj, list):
        return False, f"expected JSON array, got {type(obj).__name__}"

    if isinstance(obj, dict):
        req_keys = list(spec.get("required_keys", []))
        for k in req_keys:
            if k not in obj:
                return False, f"missing required key {k!r}"
        if spec.get("exact_keys"):
            if set(obj.keys()) != set(req_keys):
                return False, f"keys={sorted(obj.keys())}, expected exact {sorted(req_keys)}"
        type_map = {
            "string": str,
            "integer": int,
            "number": (int, float),
            "boolean": bool,
            "array": list,
            "object": dict,
        }
        for k, tname in (spec.get("key_types") or {}).items():
            if k not in obj:
                return False, f"missing key {k!r} for type check"
            val = obj[k]
            if tname == "integer":
                if isinstance(val, bool) or not isinstance(val, int):
                    return False, f"key {k!r} expected integer, got {type(val).__name__}"
            elif tname == "number":
                if isinstance(val, bool) or not isinstance(val, (int, float)):
                    return False, f"key {k!r} expected number, got {type(val).__name__}"
            elif tname in type_map:
                if not isinstance(val, type_map[tname]):
                    return False, f"key {k!r} expected {tname}, got {type(val).__name__}"
    elif isinstance(obj, list):
        if "min_items" in spec and len(obj) < int(spec["min_items"]):
            return False, f"array len={len(obj)} < {spec['min_items']}"
        if "exact_items" in spec and len(obj) != int(spec["exact_items"]):
            return False, f"array len={len(obj)} != {spec['exact_items']}"

    return True, "valid json_schema"


def _check_required_keywords(text: str, spec: dict[str, Any]) -> tuple[bool, str]:
    case_sensitive = bool(spec.get("case_sensitive", False))
    hay = text if case_sensitive else text.lower()
    min_each = int(spec.get("min_count", 1))
    missing: list[str] = []
    for kw in spec.get("keywords", []):
        needle = kw if case_sensitive else kw.lower()
        # Use word-boundary match for single alphanumeric words, substring for phrases
        if re.fullmatch(r"[A-Za-z0-9_-]+", needle):
            cnt = len(re.findall(rf"\b{re.escape(needle)}\b", hay))
        else:
            cnt = hay.count(needle)
        if cnt < min_each:
            missing.append(kw)
    if missing:
        return False, f"missing required keywords: {missing}"
    return True, "all required keywords present"


def _check_forbidden_keywords(text: str, spec: dict[str, Any]) -> tuple[bool, str]:
    hay = text.lower()
    found: list[str] = []
    for kw in spec.get("keywords", []):
        needle = kw.lower()
        if re.fullmatch(r"[A-Za-z0-9_-]+", needle):
            if re.search(rf"\b{re.escape(needle)}\b", hay):
                found.append(kw)
        elif needle in hay:
            found.append(kw)
    if found:
        return False, f"contains forbidden keywords: {found}"
    return True, "no forbidden keywords"


def _check_casing(text: str, spec: dict[str, Any]) -> tuple[bool, str]:
    mode = str(spec["mode"])
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return False, "no alphabetic characters found"
    if mode == "all_uppercase":
        ok = all(ch.isupper() for ch in letters)
        return ok, "all_uppercase" if ok else "contains lowercase letters"
    if mode == "all_lowercase":
        ok = all(ch.islower() for ch in letters)
        return ok, "all_lowercase" if ok else "contains uppercase letters"
    return False, f"unknown casing mode: {mode}"


def _check_paragraph_count(text: str, spec: dict[str, Any]) -> tuple[bool, str]:
    sep = spec.get("separator")
    if sep:
        parts = [p.strip() for p in text.split(sep) if p.strip()]
    else:
        parts = [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
    expected = int(spec["count"])
    if len(parts) != expected:
        return False, f"paragraph_count={len(parts)}, expected {expected}"
    return True, f"paragraph_count={len(parts)}"


def _check_markdown_table(text: str, spec: dict[str, Any]) -> tuple[bool, str]:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip().startswith("|") and ln.strip().endswith("|")]
    if len(lines) < 3:
        return False, f"found {len(lines)} table lines, expected header + separator + data rows"
    header_cells = [c.strip() for c in lines[0].strip("|").split("|")]
    sep_cells = [c.strip() for c in lines[1].strip("|").split("|")]
    if not all(re.fullmatch(r":?-{3,}:?", c) for c in sep_cells):
        return False, "missing valid markdown table separator row (|---|---|)"
    if len(header_cells) != len(sep_cells):
        return False, "header column count does not match separator row"

    req_cols = spec.get("columns")
    if req_cols:
        norm_hdr = [h.lower() for h in header_cells]
        norm_req = [c.lower() for c in req_cols]
        if norm_hdr != norm_req:
            return False, f"table columns={header_cells}, expected {req_cols}"

    data_rows = lines[2:]
    for idx, row in enumerate(data_rows, start=1):
        cells = [c.strip() for c in row.strip("|").split("|")]
        if len(cells) != len(header_cells):
            return False, f"row {idx} has {len(cells)} cells, expected {len(header_cells)}"

    if "rows" in spec and len(data_rows) != int(spec["rows"]):
        return False, f"table data rows={len(data_rows)}, expected {spec['rows']}"
    return True, f"valid markdown_table ({len(header_cells)} cols x {len(data_rows)} rows)"


def _check_code_block(text: str, spec: dict[str, Any]) -> tuple[bool, str]:
    matches = _CODE_FENCE_RE.findall(text)
    if not matches:
        return False, "no fenced code block found"
    req_count = spec.get("count")
    if req_count is not None and len(matches) != int(req_count):
        return False, f"code_block count={len(matches)}, expected {req_count}"

    req_lang = str(spec.get("language", "")).strip().lower()
    if req_lang:
        matching = [body for lang, body in matches if lang.strip().lower() == req_lang]
        if not matching:
            return False, f"no ```{req_lang} code block found"
        body = matching[-1]
    else:
        body = matches[-1][1]

    if spec.get("no_prose"):
        stripped = _CODE_FENCE_RE.sub("", text).strip()
        if stripped:
            return False, "unexpected prose outside code block"

    if spec.get("validate_syntax"):
        if req_lang in ("python", "py"):
            try:
                ast.parse(body)
            except SyntaxError as exc:
                return False, f"invalid Python syntax in code block: {exc}"
        elif req_lang == "json":
            try:
                json.loads(body)
            except ValueError as exc:
                return False, f"invalid JSON in code block: {exc}"
    return True, "valid code_block"


def _check_start_end(text: str, spec: dict[str, Any]) -> tuple[bool, str]:
    stripped = text.strip()
    if "starts_with" in spec:
        pref = str(spec["starts_with"])
        if not stripped.startswith(pref):
            return False, f"does not start with {pref!r}"
    if "ends_with" in spec:
        suff = str(spec["ends_with"])
        if not stripped.endswith(suff):
            return False, f"does not end with {suff!r}"
    return True, "start_end ok"


def _check_concise_qa(text: str, spec: dict[str, Any]) -> tuple[bool, str]:
    stripped = text.strip()
    max_words = int(spec.get("max_words", 12))
    wc = _count_words(stripped)
    if wc > max_words:
        return False, f"too verbose: {wc} words > {max_words}"
    accepted = [str(a).strip().lower() for a in spec.get("accepted_answers", [])]
    norm = re.sub(r"[\s.,!?;:\"'`()]+", " ", stripped.lower()).strip()
    for ans in accepted:
        ans_norm = re.sub(r"[\s.,!?;:\"'`()]+", " ", ans).strip()
        if norm == ans_norm or re.search(rf"\b{re.escape(ans_norm)}\b", norm):
            return True, f"matched concise answer {ans!r} in {wc} words"
    return False, f"answer {stripped!r} did not match accepted={accepted}"


_VERIFIERS = {
    "word_count": _check_word_count,
    "bullet_count": _check_bullet_count,
    "numbered_list": _check_numbered_list,
    "json_schema": _check_json_schema,
    "required_keywords": _check_required_keywords,
    "forbidden_keywords": _check_forbidden_keywords,
    "casing": _check_casing,
    "paragraph_count": _check_paragraph_count,
    "markdown_table": _check_markdown_table,
    "code_block": _check_code_block,
    "start_end": _check_start_end,
    "concise_qa": _check_concise_qa,
}


def verify_constraints(
    response_text: str,
    constraints: list[dict[str, Any]],
) -> tuple[bool, float, list[dict[str, Any]]]:
    """Verify all programmatic constraints against a response (after stripping thinking tokens)."""
    visible = strip_thinking(response_text).strip()
    if not visible:
        return False, 0.0, [{"type": c.get("type"), "passed": False, "detail": "empty visible response"} for c in constraints]

    details: list[dict[str, Any]] = []
    passed_cnt = 0
    for c in constraints:
        ctype = str(c["type"])
        fn = _VERIFIERS.get(ctype)
        if fn is None:
            details.append({"type": ctype, "passed": False, "detail": f"unknown constraint {ctype!r}"})
            continue
        ok, msg = fn(visible, c)
        if ok:
            passed_cnt += 1
        details.append({"type": ctype, "passed": ok, "detail": msg})

    total = max(1, len(constraints))
    all_ok = passed_cnt == len(constraints) and len(constraints) > 0
    return all_ok, passed_cnt / total, details


class IFEvalEnv:
    """Single-turn programmatic verifiable instruction-following environment."""

    def __init__(self, *, partial_credit: bool = False) -> None:
        self.partial_credit = partial_credit

    def tool_schemas(self, task: dict[str, Any]) -> list[dict[str, Any]] | None:
        return None

    def cleanup(self, task_id: str) -> None:
        return None

    def max_turns_for(self, task: dict[str, Any]) -> int:
        return 1

    def initial_messages(self, task: dict[str, Any]) -> list[dict[str, str]]:
        return [{"role": "user", "content": str(task["prompt"])}]

    def step(
        self, task: dict[str, Any], decoded_turn: str, turn_idx: int
    ) -> tuple[list[dict[str, str]] | None, float, bool, dict[str, Any]]:
        constraints = task.get("constraints", [])
        all_ok, frac, details = verify_constraints(decoded_turn, constraints)
        reward = 1.0 if all_ok else (frac if self.partial_credit else 0.0)
        return (
            None,
            float(reward),
            True,
            {
                "is_correct": all_ok,
                "reward": float(reward),
                "constraints_passed": sum(1 for d in details if d["passed"]),
                "constraints_total": len(details),
                "details": details,
                "pred": strip_thinking(decoded_turn)[:400],
            },
        )


# ---------------------------------------------------------------------------
# Programmatic IFEval Dataset Builder (Train ~400, Held-Out Test 60, 0% overlap)
# ---------------------------------------------------------------------------
_TRAIN_TOPICS = [
    ("distributed consensus", ["quorum", "leader"], ["blockchain", "crypto"]),
    ("database indexing", ["b-tree", "latency"], ["nosql", "hadoop"]),
    ("garbage collection", ["heap", "pause"], ["rust", "assembly"]),
    ("container networking", ["bridge", "namespace"], ["windows", "bluetooth"]),
    ("compiler optimization", ["inlining", "register"], ["interpreter", "html"]),
    ("TLS handshakes", ["certificate", "cipher"], ["ftp", "telnet"]),
    ("consistent hashing", ["ring", "shard"], ["broadcast", "flooding"]),
    ("event-driven architecture", ["broker", "consumer"], ["polling", "batch"]),
    ("GPU memory hierarchy", ["shared", "coalesced"], ["floppy", "tape"]),
    ("rate limiting", ["bucket", "burst"], ["unlimited", "infinite"]),
    ("backpressure in streams", ["buffer", "throttle"], ["drop", "ignore"]),
    ("zero-copy networking", ["kernel", "socket"], ["clipboard", "screenshot"]),
    ("write-ahead logging", ["durability", "checkpoint"], ["volatile", "ephemeral"]),
    ("service discovery", ["registry", "heartbeat"], ["hardcoded", "manual"]),
    ("canary deployments", ["rollback", "traffic"], ["downtime", "reboot"]),
    ("vector quantization", ["centroid", "codebook"], ["lossless", "zip"]),
    ("attention mechanisms", ["query", "softmax"], ["convolution", "recurrent"]),
    ("gradient checkpointing", ["activation", "recompute"], ["pruning", "distillation"]),
    ("Bloom filters", ["hash", "false"], ["exact", "delete"]),
    ("skip lists", ["level", "pointer"], ["matrix", "tensor"]),
    ("CPU branch prediction", ["pipeline", "flush"], ["disk", "modem"]),
    ("HTTP/2 multiplexing", ["stream", "frame"], ["udp", "icmp"]),
    ("Kubernetes scheduling", ["affinity", "taint"], ["baremetal", "bios"]),
    ("observability tracing", ["span", "context"], ["guesswork", "blind"]),
    ("SQL query planning", ["cardinality", "join"], ["spreadsheet", "macro"]),
    ("memory-mapped files", ["page", "fault"], ["serial", "parallel"]),
    ("optimistic concurrency", ["version", "conflict"], ["mutex", "deadlock"]),
    ("circuit breakers", ["fallback", "threshold"], ["retry", "forever"]),
    ("immutable infrastructure", ["artifact", "reproducible"], ["patch", "snowflake"]),
    ("feature flags", ["rollout", "toggle"], ["redeploy", "compile"]),
    ("log-structured merge trees", ["compaction", "memtable"], ["linked", "bubble"]),
    ("content delivery networks", ["edge", "origin"], ["dialup", "fax"]),
    ("property-based testing", ["shrinking", "invariant"], ["manual", "mock"]),
    ("static type checking", ["inference", "soundness"], ["runtime", "eval"]),
    ("green threads", ["scheduler", "yield"], ["kernel", "interrupt"]),
    ("differential privacy", ["noise", "budget"], ["plaintext", "public"]),
    ("Merkle trees", ["digest", "proof"], ["array", "stack"]),
    ("sliding window algorithms", ["pointer", "linear"], ["quadratic", "exponential"]),
    ("dependency injection", ["interface", "decoupled"], ["global", "singleton"]),
    ("WebAssembly sandboxing", ["linear", "module"], ["activex", "flash"]),
]

_TEST_TOPICS = [
    ("raft log replication", ["term", "commit"], ["proof-of-work", "mining"]),
    ("copy-on-write filesystems", ["snapshot", "extent"], ["defrag", "fat32"]),
    ("SIMD vectorization", ["lane", "alignment"], ["scalar", "serial"]),
    ("gRPC flow control", ["window", "protobuf"], ["soap", "xml"]),
    ("CRDT eventual consistency", ["merge", "commutative"], ["lock", "coordinator"]),
    ("eBPF packet filtering", ["verifier", "hook"], ["iptables", "proxy"]),
    ("speculative decoding", ["draft", "verify"], ["beam", "greedy"]),
    ("quantization-aware training", ["scale", "rounding"], ["fp64", "symbolic"]),
    ("arena memory allocators", ["bump", "lifetime"], ["malloc", "fragment"]),
    ("actor model concurrency", ["mailbox", "isolation"], ["shared", "semaphore"]),
    ("columnar storage formats", ["encoding", "parquet"], ["row-wise", "csv"]),
    ("chaos engineering", ["fault", "resilience"], ["hopeful", "fragile"]),
]

_TRAIN_CONCISE_QA: list[tuple[str, list[str]]] = [
    ("What is the time complexity of binary search on a sorted array of size n?", ["O(log n)", "log n"]),
    ("What HTTP status code means 'Not Found'?", ["404"]),
    ("What HTTP status code means 'Unauthorized'?", ["401"]),
    ("What HTTP status code means 'Too Many Requests'?", ["429"]),
    ("What HTTP status code means 'Internal Server Error'?", ["500"]),
    ("What is 17 * 23?", ["391"]),
    ("What is 2^10?", ["1024"]),
    ("What is the square root of 144?", ["12"]),
    ("What data structure uses LIFO (Last-In, First-Out) ordering?", ["stack"]),
    ("What data structure uses FIFO (First-In, First-Out) ordering?", ["queue"]),
    ("What is the default TCP port for HTTPS?", ["443"]),
    ("What is the default TCP port for SSH?", ["22"]),
    ("What is the default TCP port for PostgreSQL?", ["5432"]),
    ("What is the default TCP port for Redis?", ["6379"]),
    ("In Python, which keyword defines a generator function?", ["yield"]),
    ("In Python, which built-in function returns the number of items in a container?", ["len", "len()"]),
    ("In Git, which command creates a new local copy of a remote repository?", ["git clone", "clone"]),
    ("What does ACID stand for in databases? Give just the four words.", ["Atomicity, Consistency, Isolation, Durability", "atomicity consistency isolation durability"]),
    ("What is the worst-case time complexity of quicksort?", ["O(n^2)", "n^2"]),
    ("What is the average time complexity of hash table lookup?", ["O(1)"]),
    ("How many bits are in one IPv4 address?", ["32"]),
    ("How many bits are in one IPv6 address?", ["128"]),
    ("What is the chemical symbol for gold?", ["Au"]),
    ("What is the chemical symbol for sodium?", ["Na"]),
    ("What is the capital of Japan?", ["Tokyo"]),
    ("What is the capital of France?", ["Paris"]),
    ("What is the capital of Canada?", ["Ottawa"]),
    ("What is the capital of Australia?", ["Canberra"]),
    ("Which planet is closest to the Sun?", ["Mercury"]),
    ("What is 15% of 200?", ["30"]),
    ("What is 12 factorial divided by 11 factorial?", ["12"]),
    ("In binary, what is decimal 13?", ["1101", "0b1101"]),
    ("In hexadecimal, what is decimal 255?", ["FF", "0xFF"]),
    ("What Unix permission octal number means rwxr-xr-x?", ["755", "0755"]),
    ("What Unix command displays disk usage of directories?", ["du"]),
    ("What SQL clause filters grouped rows after GROUP BY?", ["HAVING"]),
    ("What SQL keyword removes duplicate rows from SELECT results?", ["DISTINCT"]),
    ("What is the derivative of x^3 with respect to x?", ["3x^2", "3*x^2"]),
    ("What is the sum of interior angles of a triangle in degrees?", ["180"]),
    ("How many prime numbers are strictly less than 10?", ["4"]),
    ("What is the GCD of 48 and 18?", ["6"]),
    ("What is the LCM of 12 and 18?", ["36"]),
    ("In Python, what is the type of `{}`?", ["dict"]),
    ("What protocol translates domain names to IP addresses?", ["DNS"]),
    ("What is the worst-case time complexity of merge sort?", ["O(n log n)", "n log n"]),
    ("What is the base of the natural logarithm rounded to 2 decimal places?", ["2.72"]),
    ("What is 999 + 1001?", ["2000"]),
    ("What is 7^3?", ["343"]),
    ("In Linux, what signal number is SIGKILL?", ["9"]),
    ("What is the standard MIME type for JSON?", ["application/json"]),
]

_TEST_CONCISE_QA: list[tuple[str, list[str]]] = [
    ("What HTTP status code means 'Service Unavailable'?", ["503"]),
    ("What is the default TCP port for DNS?", ["53"]),
    ("What is 19 * 21?", ["399"]),
    ("What is 2^12?", ["4096"]),
    ("What is the GCD of 84 and 30?", ["6"]),
    ("In binary, what is decimal 21?", ["10101", "0b10101"]),
    ("What Unix permission octal number means rw-r--r--?", ["644", "0644"]),
    ("What is the capital of South Korea?", ["Seoul"]),
    ("What is the chemical symbol for potassium?", ["K"]),
    ("In Python, which keyword handles exceptions after a try block?", ["except"]),
    ("What is the derivative of sin(x)?", ["cos(x)", "cos x"]),
    ("What is the worst-case time complexity of heapsort?", ["O(n log n)", "n log n"]),
]


def _make_split_tasks(
    *,
    topics: list[tuple[str, list[str], list[str]]],
    qa_items: list[tuple[str, list[str]]],
    split: str,
    target_count: int,
    seed: int,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    tasks: list[dict[str, Any]] = []
    idx = 0

    def add(
        category: str,
        prompt: str,
        constraints: list[dict[str, Any]],
        effort: float,
    ) -> None:
        nonlocal idx
        tasks.append(
            {
                "task_id": f"ifeval_{split}_{idx:04d}",
                "domain": "ifeval",
                "split": split,
                "category": category,
                "effort": effort,
                "prompt": prompt,
                "constraints": constraints,
            }
        )
        idx += 1

    # 1. Concise QA fast-mode (`effort=0.0`) anchor tasks
    for q, answers in qa_items:
        add(
            "concise_qa",
            f"Answer the following question concisely in at most 8 words with no explanation:\n{q}",
            [{"type": "concise_qa", "accepted_answers": answers, "max_words": 8}],
            effort=0.0,
        )

    # 2. Structured JSON schema tasks
    json_schemas = [
        (
            ["topic", "summary", "complexity_score"],
            {"topic": "string", "summary": "string", "complexity_score": "integer"},
        ),
        (
            ["name", "pros", "cons", "recommended"],
            {"name": "string", "pros": "array", "cons": "array", "recommended": "boolean"},
        ),
        (
            ["concept", "key_terms", "production_ready"],
            {"concept": "string", "key_terms": "array", "production_ready": "boolean"},
        ),
    ]
    for i, (topic, req_kws, forbid_kws) in enumerate(topics):
        keys, ktypes = json_schemas[i % len(json_schemas)]
        raw_only = (i % 2 == 0)
        eff = 0.0 if (i % 3 == 0) else 0.2
        fmt_rule = (
            "Output ONLY raw valid JSON with no markdown fences and no surrounding prose."
            if raw_only
            else "Output ONLY a single JSON object with no extra prose outside the JSON."
        )
        add(
            "json_schema",
            (
                f"Describe {topic} as a JSON object with exact keys {keys} "
                f"(types: {ktypes}). Include the words {req_kws} somewhere in the JSON values, "
                f"and do NOT use the words {forbid_kws}. {fmt_rule}"
            ),
            [
                {
                    "type": "json_schema",
                    "root_type": "object",
                    "required_keys": keys,
                    "exact_keys": True,
                    "key_types": ktypes,
                    "raw_only": raw_only,
                    "no_prose": True,
                },
                {"type": "required_keywords", "keywords": req_kws},
                {"type": "forbidden_keywords", "keywords": forbid_kws},
            ],
            effort=eff,
        )

    # 3. Exact bullet count + keyword + word count
    for i, (topic, req_kws, forbid_kws) in enumerate(topics):
        n_bullets = 3 + (i % 3)
        min_w = 25 + 5 * (i % 3)
        max_w = min_w + 55
        eff = 0.0 if (i % 4 == 0) else 0.2
        add(
            "bullets_keywords",
            (
                f"Explain key ideas of {topic} using EXACTLY {n_bullets} markdown bullet points "
                f"(each line starting with '- '). Output only the bullet lines with no title or closing note. "
                f"Use between {min_w} and {max_w} words total. "
                f"You MUST include the terms {', '.join(req_kws)} and MUST NOT mention {', '.join(forbid_kws)}."
            ),
            [
                {"type": "bullet_count", "count": n_bullets, "only_bullets": True},
                {"type": "word_count", "min": min_w, "max": max_w},
                {"type": "required_keywords", "keywords": req_kws},
                {"type": "forbidden_keywords", "keywords": forbid_kws},
            ],
            effort=eff,
        )

    # 4. Markdown table tasks
    table_templates = [
        (["Component", "Role", "Tradeoff"], 3),
        (["Stage", "Input", "Output", "Risk"], 4),
        (["Strategy", "Benefit", "Limitation"], 3),
    ]
    for i, (topic, req_kws, forbid_kws) in enumerate(topics):
        cols, n_rows = table_templates[i % len(table_templates)]
        add(
            "markdown_table",
            (
                f"Summarize {topic} in a GitHub-flavored Markdown table with exact columns "
                f"{cols} and EXACTLY {n_rows} data rows. "
                f"Include the word '{req_kws[0]}' and avoid the word '{forbid_kws[0]}'."
            ),
            [
                {"type": "markdown_table", "columns": cols, "rows": n_rows},
                {"type": "required_keywords", "keywords": [req_kws[0]]},
                {"type": "forbidden_keywords", "keywords": [forbid_kws[0]]},
            ],
            effort=0.2 if (i % 2 == 0) else 0.0,
        )

    # 5. Paragraph count + start/end phrase + forbidden words
    for i, (topic, req_kws, forbid_kws) in enumerate(topics):
        n_para = 2 + (i % 2)
        prefix = "OVERVIEW:" if i % 2 == 0 else "SUMMARY:"
        suffix = "END." if i % 2 == 0 else "DONE."
        add(
            "paragraphs_framing",
            (
                f"Write an explanation of {topic} in EXACTLY {n_para} paragraphs separated by a blank line. "
                f"Start your response with '{prefix}' and end your response with '{suffix}'. "
                f"Keep total length between 40 and 120 words and include '{req_kws[0]}' and '{req_kws[1]}'."
            ),
            [
                {"type": "paragraph_count", "count": n_para},
                {"type": "start_end", "starts_with": prefix, "ends_with": suffix},
                {"type": "word_count", "min": 40, "max": 120},
                {"type": "required_keywords", "keywords": req_kws},
            ],
            effort=0.2,
        )

    # 6. Casing + numbered list + strict length
    for i, (topic, req_kws, forbid_kws) in enumerate(topics):
        mode = "all_uppercase" if i % 2 == 0 else "all_lowercase"
        mode_desc = "ALL UPPERCASE LETTERS" if mode == "all_uppercase" else "all lowercase letters"
        n_items = 3 + (i % 2)
        add(
            "casing_numbered",
            (
                f"Give a numbered list (1. through {n_items}.) of best practices for {topic}. "
                f"Write your ENTIRE response in {mode_desc}, using at most 70 words, "
                f"and include the word '{req_kws[0]}'."
            ),
            [
                {"type": "numbered_list", "count": n_items},
                {"type": "casing", "mode": mode},
                {"type": "word_count", "max": 70},
                {"type": "required_keywords", "keywords": [req_kws[0]]},
            ],
            effort=0.0 if i % 2 == 0 else 0.2,
        )

    # 7. Code block + syntax validation + no-prose rules
    py_tasks = [
        ("moving average over a list of floats", "moving_average"),
        ("debounce wrapper or counter helper", "counter_helper"),
        ("parse key=value lines into a dict", "parse_kv"),
        ("chunk a list into fixed-size batches", "chunk_list"),
        ("flatten a nested list of integers", "flatten_ints"),
        ("merge two sorted lists in linear time", "merge_sorted"),
        ("compute histogram frequencies of strings", "word_freq"),
        ("safe dictionary deep get by dotted path", "deep_get"),
    ]
    for i, (topic, req_kws, _) in enumerate(topics):
        desc, fn_name = py_tasks[i % len(py_tasks)]
        add(
            "code_block",
            (
                f"Write a short, syntactically valid Python function `{fn_name}` related to {topic} "
                f"({desc}). Output ONLY a single ```python ... ``` fenced code block with NO prose "
                f"before or after the code block."
            ),
            [
                {
                    "type": "code_block",
                    "language": "python",
                    "count": 1,
                    "no_prose": True,
                    "validate_syntax": True,
                },
                {"type": "required_keywords", "keywords": [fn_name]},
            ],
            effort=0.0 if i % 2 == 0 else 0.2,
        )

    # 8. Exact word count & multi-constraint combos to hit target_count cleanly
    extra_idx = 0
    while len(tasks) < target_count:
        topic, req_kws, forbid_kws = topics[extra_idx % len(topics)]
        exact_w = 18 + (extra_idx % 12) * 2
        eff = 0.0 if (extra_idx % 3 == 0) else (0.2 if extra_idx % 3 == 1 else 0.7)
        if extra_idx % 2 == 0:
            add(
                "exact_word_count",
                (
                    f"Write a single concise paragraph about {topic} containing EXACTLY {exact_w} words. "
                    f"Include '{req_kws[0]}' and avoid '{forbid_kws[0]}'."
                ),
                [
                    {"type": "word_count", "exact": exact_w},
                    {"type": "paragraph_count", "count": 1},
                    {"type": "required_keywords", "keywords": [req_kws[0]]},
                    {"type": "forbidden_keywords", "keywords": [forbid_kws[0]]},
                ],
                effort=eff,
            )
        else:
            n_b = 4
            add(
                "combo_strict",
                (
                    f"List EXACTLY {n_b} facts about {topic} as markdown bullets ('- '), "
                    f"all in lowercase, between 30 and 75 words total, including '{req_kws[1]}' "
                    f"and omitting '{forbid_kws[1]}'."
                ),
                [
                    {"type": "bullet_count", "count": n_b, "only_bullets": True},
                    {"type": "casing", "mode": "all_lowercase"},
                    {"type": "word_count", "min": 30, "max": 75},
                    {"type": "required_keywords", "keywords": [req_kws[1]]},
                    {"type": "forbidden_keywords", "keywords": [forbid_kws[1]]},
                ],
                effort=eff,
            )
        extra_idx += 1

    rng.shuffle(tasks)
    return tasks[:target_count]


def build_ifeval_datasets(
    out_dir: str | Path = "/home/jimmy/Documents/Github/tinker-math-rl/data/ifeval",
    *,
    train_count: int = 400,
    test_count: int = 60,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate and save disjoint train (~400) and test (60) IFEval JSONL datasets."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    train_tasks = _make_split_tasks(
        topics=_TRAIN_TOPICS,
        qa_items=_TRAIN_CONCISE_QA,
        split="train",
        target_count=train_count,
        seed=seed,
    )
    test_tasks = _make_split_tasks(
        topics=_TEST_TOPICS,
        qa_items=_TEST_CONCISE_QA,
        split="test",
        target_count=test_count,
        seed=seed + 999,
    )

    train_path = out / "train_ifeval.jsonl"
    test_path = out / "test_ifeval.jsonl"
    with train_path.open("w", encoding="utf-8") as f:
        for t in train_tasks:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    with test_path.open("w", encoding="utf-8") as f:
        for t in test_tasks:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")

    return train_tasks, test_tasks


def load_ifeval_tasks(path: str | Path) -> list[dict[str, Any]]:
    p = Path(path)
    tasks: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                tasks.append(json.loads(s))
    return tasks


if __name__ == "__main__":
    tr, te = build_ifeval_datasets()
    print(f"Built IFEval datasets: train={len(tr)}, test={len(te)}")
