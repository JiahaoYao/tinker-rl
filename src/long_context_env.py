"""Long-Context Verifiable RL Environment (`LongContextEnv`) & Dataset Builder.

Provides 100% deterministic, zero-LLM-judge verifiable long-context RL tasks spanning
10K–34K tokens (train) and 10K–26K tokens (held-out test, local 32K VRAM compatible)
across four orthogonal families with strict 0% train/test overlap:

  1. `repo_xref`       — Real multi-file Python repository cross-referencing (AST-exact ground truth)
  2. `log_agg`         — Multi-needle structured telemetry / CI log filtering & aggregation
  3. `policy_override` — Conflicting technical spec & chronological policy-amendment resolution
  4. `doc_extract`     — Multi-document (`[DOC-xxx]`) structured JSON extraction with citations

Conforms to the `AgentEnv` protocol in `src/env.py` (`tool_schemas -> None`,
`max_turns_for -> 1`, `cleanup`, `initial_messages`, `step`).
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import random
import re
import statistics
import warnings
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from math_grader import strip_thinking

REPO_ROOT = Path("/home/jimmy/Documents/Github/tinker-math-rl")
REAL_SWE_REPOS_DIR = REPO_ROOT / "artifacts" / "real_swe_repos"
DEFAULT_OUT_DIR = REPO_ROOT / "data" / "long_context"

# Strictly disjoint Phase 4 train vs held-out test repositories (0% overlap)
TRAIN_REPOS: tuple[str, ...] = (
    "tobymao__sqlglot.036601ba",
    "lepture__mistune.bf54ef67",
    "pallets__click.fde47b4b",
    "davidhalter__parso.338a5760",
    "andialbrecht__sqlparse.e57923b3",
    "pyparsing__pyparsing.533adf47",
    "kayak__pypika.1c9646f0",
    "tkrajina__gpxpy.09fc46b3",
)

TEST_REPOS: tuple[str, ...] = (
    "pygments__pygments.27649ebb",
    "marshmallow-code__marshmallow.9716fc62",
    "jd__tenacity.0d40e76f",
    "pytest-dev__iniconfig.16793ead",
)

# ---------------------------------------------------------------------------
# Exact Inkling2 Tokenizer Helpers (cached lazily)
# ---------------------------------------------------------------------------
_RENDERER_CACHE: Any = None


def _get_renderer() -> Any:
    global _RENDERER_CACHE
    if _RENDERER_CACHE is None:
        from tml_renderers.renderers import Inkling2

        _RENDERER_CACHE = Inkling2()
    return _RENDERER_CACHE


def count_text_tokens(text: str) -> int:
    """Fast exact token count using Inkling2's H200kBaseChatTokenizer."""
    try:
        tok = _get_renderer().tokenizer
        return len(tok.encode_ordinary(text))
    except Exception:
        return max(1, len(text) // 4)


def count_rendered_prompt_tokens(prompt: str, effort: float | None = 0.2) -> int:
    """Exact rendered prompt token count through Inkling2 chat template."""
    try:
        from tml_renderers import chat
        from tml_renderers.tinker import token_spans_to_tinker_model_input

        renderer = _get_renderer()
        ml = chat.MessageList.from_openai_chat_dicts([{"role": "user", "content": prompt}])
        if effort is not None:
            spans, _ = renderer.render_for_completion_with_effort(ml, effort)
        else:
            spans, _ = renderer.render_for_completion(ml)
        mi = token_spans_to_tinker_model_input(spans)
        return sum(int(c.length) for c in mi.chunks)
    except Exception:
        return count_text_tokens(prompt) + 16


# ---------------------------------------------------------------------------
# JSON Extraction & Deterministic Verification
# ---------------------------------------------------------------------------
_FENCE_RE = re.compile(r"```([A-Za-z0-9_+-]*)[ \t]*\r?\n(.*?)```", re.DOTALL)


def _extract_balanced_json_objects(text: str) -> list[dict[str, Any]]:
    """Scan text for balanced `{...}` substrings that parse as JSON dicts."""
    objs: list[dict[str, Any]] = []
    n = len(text)
    i = 0
    while i < n:
        if text[i] == "{":
            depth = 0
            in_str = False
            esc = False
            j = i
            while j < n:
                ch = text[j]
                if in_str:
                    if esc:
                        esc = False
                    elif ch == "\\":
                        esc = True
                    elif ch == '"':
                        in_str = False
                else:
                    if ch == '"':
                        in_str = True
                    elif ch == "{":
                        depth += 1
                    elif ch == "}":
                        depth -= 1
                        if depth == 0:
                            cand = text[i : j + 1]
                            try:
                                parsed = json.loads(cand)
                                if isinstance(parsed, dict):
                                    objs.append(parsed)
                            except ValueError:
                                pass
                            i = j
                            break
                j += 1
        i += 1
    return objs


def extract_json_object(decoded_turn: str) -> tuple[dict[str, Any] | None, str]:
    """Strip thinking tokens and extract the final valid JSON object."""
    visible = strip_thinking(decoded_turn).strip()
    if not visible:
        return None, "empty visible response"

    # 1. Exact raw JSON object
    if visible.startswith("{") and visible.endswith("}"):
        try:
            obj = json.loads(visible)
            if isinstance(obj, dict):
                return obj, ""
        except ValueError:
            pass

    # 2. Fenced ```json ... ``` or ``` ... ``` blocks (prefer last valid JSON dict)
    fenced_dicts: list[dict[str, Any]] = []
    for lang, body in _FENCE_RE.findall(visible):
        if lang.strip().lower() in ("", "json", "jsonc"):
            try:
                obj = json.loads(body.strip())
                if isinstance(obj, dict):
                    fenced_dicts.append(obj)
            except ValueError:
                pass
    if fenced_dicts:
        return fenced_dicts[-1], ""

    # 3. Balanced brace scan from visible text (prefer last valid dict)
    scanned = _extract_balanced_json_objects(visible)
    if scanned:
        return scanned[-1], ""

    return None, "no valid JSON object found"


def _norm_citation_id(val: Any) -> str:
    """Normalize a citation string (strips outer whitespace and optional `[...]` wrapper)."""
    s = str(val).strip()
    if s.startswith("[") and s.endswith("]") and len(s) > 2:
        s = s[1:-1].strip()
    return s


def _norm_path(val: Any) -> str:
    s = str(val).strip().replace("\\", "/")
    while s.startswith("./"):
        s = s[2:]
    return s


def _values_equal(
    pred: Any,
    gold: Any,
    *,
    num_tol: float = 1e-3,
    mode: str = "exact",
) -> tuple[bool, str]:
    """Deterministic field comparison supporting exact, numeric tolerance, sets, and citation IDs."""
    if mode == "citation_id":
        if not isinstance(pred, str):
            return False, f"expected citation string, got {type(pred).__name__}"
        p_norm = _norm_citation_id(pred)
        g_norm = _norm_citation_id(gold)
        if p_norm != g_norm:
            return False, f"citation {p_norm!r} != expected {g_norm!r}"
        return True, "ok"

    if mode == "citation_set":
        if not isinstance(pred, list) or not all(isinstance(x, str) for x in pred):
            return False, f"expected list[str] citations, got {type(pred).__name__}"
        p_set = {_norm_citation_id(x) for x in pred}
        g_set = {_norm_citation_id(x) for x in gold}
        if len(pred) != len(p_set):
            return False, "duplicate entries in citations list"
        if p_set != g_set:
            return False, f"citations mismatch: missing={sorted(g_set - p_set)}, extra={sorted(p_set - g_set)}"
        return True, "ok"

    if mode == "path_set":
        if not isinstance(pred, list) or not all(isinstance(x, str) for x in pred):
            return False, f"expected list[str] file paths, got {type(pred).__name__}"
        p_set = {_norm_path(x) for x in pred}
        g_set = {_norm_path(x) for x in gold}
        if len(pred) != len(p_set):
            return False, "duplicate file paths"
        if p_set != g_set:
            return False, f"paths mismatch: missing={sorted(g_set - p_set)}, extra={sorted(p_set - g_set)}"
        return True, "ok"

    if mode == "path_exact":
        if not isinstance(pred, str):
            return False, f"expected path string, got {type(pred).__name__}"
        if _norm_path(pred) != _norm_path(gold):
            return False, f"path {pred!r} != expected {gold!r}"
        return True, "ok"

    if mode == "sorted_str_list":
        if not isinstance(pred, list) or not all(isinstance(x, str) for x in pred):
            return False, f"expected list[str], got {type(pred).__name__}"
        p_clean = [x.strip() for x in pred]
        g_clean = [str(x).strip() for x in gold]
        if p_clean != g_clean:
            return False, f"list {p_clean!r} != expected {g_clean!r}"
        return True, "ok"

    # Standard value equality (strict bool vs int separation!)
    if gold is None:
        return (pred is None), ("ok" if pred is None else f"expected null, got {pred!r}")

    if isinstance(gold, bool):
        if not isinstance(pred, bool):
            return False, f"expected bool {gold}, got {type(pred).__name__} ({pred!r})"
        return (pred is gold), ("ok" if pred is gold else f"{pred} != {gold}")

    if isinstance(gold, int):
        if isinstance(pred, bool) or not isinstance(pred, (int, float)):
            return False, f"expected integer {gold}, got {type(pred).__name__} ({pred!r})"
        if isinstance(pred, float) and not math.isfinite(pred):
            return False, f"non-finite float {pred!r}"
        if abs(float(pred) - float(gold)) > num_tol:
            return False, f"{pred} != {gold}"
        return True, "ok"

    if isinstance(gold, float):
        if isinstance(pred, bool) or not isinstance(pred, (int, float)):
            return False, f"expected number {gold}, got {type(pred).__name__} ({pred!r})"
        if not math.isfinite(float(pred)):
            return False, f"non-finite float {pred!r}"
        if abs(float(pred) - float(gold)) > num_tol:
            return False, f"{pred} != {gold} (tol={num_tol})"
        return True, "ok"

    if isinstance(gold, str):
        if not isinstance(pred, str):
            return False, f"expected string {gold!r}, got {type(pred).__name__}"
        if pred.strip() != gold.strip():
            return False, f"{pred.strip()!r} != {gold.strip()!r}"
        return True, "ok"

    if isinstance(gold, list):
        if not isinstance(pred, list) or len(pred) != len(gold):
            return False, f"list length/type mismatch: got {pred!r}, expected {gold!r}"
        for idx, (pv, gv) in enumerate(zip(pred, gold)):
            ok, msg = _values_equal(pv, gv, num_tol=num_tol, mode="exact")
            if not ok:
                return False, f"[{idx}]: {msg}"
        return True, "ok"

    if isinstance(gold, dict):
        if not isinstance(pred, dict):
            return False, f"expected dict, got {type(pred).__name__}"
        if set(pred.keys()) != set(gold.keys()):
            return False, f"keys {sorted(pred.keys())} != expected {sorted(gold.keys())}"
        for k, gv in gold.items():
            ok, msg = _values_equal(pred[k], gv, num_tol=num_tol, mode="exact")
            if not ok:
                return False, f"{k}: {msg}"
        return True, "ok"

    return (pred == gold), ("ok" if pred == gold else f"{pred!r} != {gold!r}")


def verify_long_context_response(
    decoded_turn: str,
    expected: dict[str, Any],
    verify_spec: dict[str, Any] | None = None,
) -> tuple[bool, dict[str, Any]]:
    """Deterministically verify a model's JSON response against exact expected fields & citations."""
    spec = verify_spec or {}
    num_tol = float(spec.get("numeric_tol", 1e-3))
    field_modes: dict[str, str] = dict(spec.get("field_modes", {}))

    parsed, err = extract_json_object(decoded_turn)
    if parsed is None:
        return False, {
            "is_correct": False,
            "json_valid": False,
            "fields_passed": 0,
            "fields_total": len(expected),
            "errors": [err],
            "pred": strip_thinking(decoded_turn)[:400],
            "gold": json.dumps(expected, ensure_ascii=False),
        }

    errors: list[str] = []
    # Require exact top-level key set (no missing or spurious top-level keys)
    exp_keys = set(expected.keys())
    got_keys = set(parsed.keys())
    missing_top = sorted(exp_keys - got_keys)
    extra_top = sorted(got_keys - exp_keys)
    if missing_top:
        errors.append(f"missing top-level keys: {missing_top}")
    if extra_top:
        errors.append(f"unexpected top-level keys: {extra_top}")

    fields_passed = 0
    fields_total = 0

    def _check_node(path: str, p_val: Any, g_val: Any) -> None:
        nonlocal fields_passed, fields_total
        mode = field_modes.get(path)
        if mode is not None:
            fields_total += 1
            ok, msg = _values_equal(p_val, g_val, num_tol=num_tol, mode=mode)
            if ok:
                fields_passed += 1
            else:
                errors.append(f"{path}: {msg}")
            return

        if isinstance(g_val, dict):
            if not isinstance(p_val, dict):
                fields_total += max(1, len(g_val))
                errors.append(f"{path}: expected object, got {type(p_val).__name__}")
                return
            gk = set(g_val.keys())
            pk = set(p_val.keys())
            if pk != gk:
                if gk - pk:
                    errors.append(f"{path}: missing keys {sorted(gk - pk)}")
                if pk - gk:
                    errors.append(f"{path}: extra keys {sorted(pk - gk)}")
            for sub_k, sub_g in g_val.items():
                sub_path = f"{path}.{sub_k}" if path else sub_k
                if sub_k not in p_val:
                    fields_total += 1
                    continue
                _check_node(sub_path, p_val[sub_k], sub_g)
            return

        fields_total += 1
        ok, msg = _values_equal(p_val, g_val, num_tol=num_tol, mode="exact")
        if ok:
            fields_passed += 1
        else:
            errors.append(f"{path}: {msg}")

    for top_k, top_g in expected.items():
        if top_k not in parsed:
            fields_total += 1
            continue
        _check_node(top_k, parsed[top_k], top_g)

    all_passed = len(errors) == 0 and fields_total > 0 and fields_passed == fields_total
    return all_passed, {
        "is_correct": all_passed,
        "json_valid": True,
        "fields_passed": fields_passed,
        "fields_total": fields_total,
        "errors": errors[:12],
        "pred": json.dumps(parsed, ensure_ascii=False)[:600],
        "gold": json.dumps(expected, ensure_ascii=False),
    }


# ---------------------------------------------------------------------------
# LongContextEnv (AgentEnv protocol)
# ---------------------------------------------------------------------------
class LongContextEnv:
    """Single-turn deterministic verifiable long-context RL environment."""

    def __init__(self) -> None:
        pass

    def tool_schemas(self, task: dict[str, Any]) -> list[dict[str, Any]] | None:
        return None

    def max_turns_for(self, task: dict[str, Any]) -> int:
        return 1

    def cleanup(self, task_id: str) -> None:
        return None

    def initial_messages(self, task: dict[str, Any]) -> list[dict[str, str]]:
        return [{"role": "user", "content": str(task["prompt"])}]

    def step(
        self, task: dict[str, Any], decoded_turn: str, turn_idx: int
    ) -> tuple[list[dict[str, str]] | None, float, bool, dict[str, Any]]:
        expected = task["expected"]
        verify_spec = task.get("verify_spec") or {}
        all_passed, info = verify_long_context_response(decoded_turn, expected, verify_spec)
        reward = 1.0 if all_passed else 0.0
        info["reward"] = reward
        info["family"] = str(task.get("family", "long_context"))
        info["domain"] = "long_context"
        return None, reward, True, info


def load_long_context_tasks(path: str | Path) -> list[dict[str, Any]]:
    """Load long-context tasks from a JSONL file."""
    p = Path(path)
    tasks: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                tasks.append(json.loads(s))
    return tasks


# ===========================================================================
# Dataset Builder: Family 1 — Repo-Scale Multi-File Cross-Reference (`repo_xref`)
# ===========================================================================
def _short_repo_name(repo_dir_name: str) -> str:
    # e.g. "tobymao__sqlglot.036601ba" -> "sqlglot"
    base = repo_dir_name.split("__")[-1]
    return base.split(".")[0]


def _load_repo_py_files(repo_dir_name: str, repos_root: Path) -> list[dict[str, Any]]:
    rp = repos_root / repo_dir_name
    if not rp.exists():
        raise FileNotFoundError(f"Missing SWE repo directory: {rp}")
    short = _short_repo_name(repo_dir_name)
    out: list[dict[str, Any]] = []
    for p in sorted(rp.rglob("*.py")):
        if any(part in (".git", "__pycache__", ".tox", "build", "dist") for part in p.parts):
            continue
        try:
            content = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if len(content) < 120 or len(content) > 42000:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                tree = ast.parse(content)
            except SyntaxError:
                continue
        rel = f"{short}/{p.relative_to(rp).as_posix()}"
        tok_est = count_text_tokens(f"=== FILE: {rel} ===\n{content}\n=== END FILE: {rel} ===\n\n")
        if tok_est > 8500 or tok_est < 30:
            continue
        out.append(
            {
                "repo": repo_dir_name,
                "short_repo": short,
                "path": rel,
                "content": content,
                "tree": tree,
                "tokens": tok_est,
            }
        )
    return out


def _base_simple_name(node: ast.expr) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _is_clean_literal_default(node: ast.expr) -> tuple[bool, Any]:
    if isinstance(node, ast.Constant):
        v = node.value
        if v is None or isinstance(v, (bool, int, float)):
            if isinstance(v, float) and not math.isfinite(v):
                return False, None
            return True, v
        if isinstance(v, str) and len(v) <= 32 and "\n" not in v and "\r" not in v and "\t" not in v:
            return True, v
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant):
        v = node.operand.value
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return True, -v
    return False, None


def _analyze_bundle_candidates(bundle: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Extract 100% AST-verified, zero-ambiguity cross-reference question candidates for a file bundle."""
    # Track top-level AND nested definitions so we strictly exclude any ambiguous symbol!
    top_base_subclasses: dict[str, list[tuple[str, str]]] = defaultdict(list)
    nested_base_subclasses: set[str] = set()

    top_method_classes: dict[str, list[tuple[str, str]]] = defaultdict(list)
    nested_method_classes: set[str] = set()

    top_symbol_files: dict[str, set[str]] = defaultdict(set)
    nested_symbol_names: set[str] = set()

    top_func_defs: dict[str, list[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef]]] = defaultdict(list)
    class_method_defs: dict[tuple[str, str], list[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef]]] = defaultdict(list)
    class_name_counts: dict[str, int] = defaultdict(int)

    for f in bundle:
        fpath = f["path"]
        tree: ast.Module = f["tree"]
        top_ids = {id(n) for n in tree.body}

        # Collect nested definitions anywhere inside functions/classes for ambiguity filtering
        for node in ast.walk(tree):
            if id(node) in top_ids:
                continue
            if isinstance(node, ast.ClassDef):
                nested_symbol_names.add(node.name)
                for b in node.bases:
                    bn = _base_simple_name(b)
                    if bn:
                        nested_base_subclasses.add(bn)
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        nested_method_classes.add(item.name)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                # Check if direct method of a top-level class vs nested function
                nested_symbol_names.add(node.name)

        # Inspect strict top-level definitions
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                class_name_counts[node.name] += 1
                top_symbol_files[node.name].add(fpath)
                for b in node.bases:
                    bn = _base_simple_name(b)
                    if bn:
                        top_base_subclasses[bn].append((node.name, fpath))
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        if not item.name.startswith("__"):
                            top_method_classes[item.name].append((node.name, fpath))
                        class_method_defs[(node.name, item.name)].append((fpath, item))
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                top_symbol_files[node.name].add(fpath)
                top_func_defs[node.name].append((fpath, node))

    candidates: list[dict[str, Any]] = []

    # Subtype 1A: All top-level classes directly inheriting from base class X
    ignored_bases = {"object", "Enum", "IntEnum", "ABC", "dict", "list", "tuple", "str", "int", "NamedTuple"}
    for base, pairs in sorted(top_base_subclasses.items()):
        if base in ignored_bases or base in nested_base_subclasses:
            continue
        cls_names = sorted({c for c, _ in pairs})
        cites = sorted({fp for _, fp in pairs})
        if 2 <= len(cls_names) <= 14 and len(cites) >= 2:
            candidates.append(
                {
                    "subtype": "subclasses_of_base",
                    "key": f"base:{base}",
                    "question": (
                        f"Identify all top-level classes in the provided repository files that directly inherit "
                        f"from base class `{base}` (whether written as `{base}` or `<module>.{base}` in the class header). "
                        f"Return a JSON object with exact keys:\n"
                        f'- `"answer"`: lexicographically sorted list of unique class names\n'
                        f'- `"citations"`: lexicographically sorted list of unique file paths (matching the `=== FILE: ... ===` headers) where those classes are defined.'
                    ),
                    "expected": {"answer": cls_names, "citations": cites},
                    "verify_spec": {
                        "field_modes": {
                            "answer": "sorted_str_list",
                            "citations": "path_set",
                        }
                    },
                }
            )

    # Subtype 1B: Unique top-level function OR unique Class.method exact signature + default value
    for fn_name, defs in sorted(top_func_defs.items()):
        if len(defs) != 1 or fn_name.startswith("_"):
            continue
        fpath, fn_node = defs[0]
        a = fn_node.args
        if not a.defaults or a.posonlyargs or a.kwonlyargs or a.vararg is not None or a.kwarg is not None:
            continue
        params = [arg.arg for arg in a.args]
        default_offset = len(params) - len(a.defaults)
        for d_idx, d_node in enumerate(a.defaults):
            ok_lit, lit_val = _is_clean_literal_default(d_node)
            if not ok_lit:
                continue
            pname = params[default_offset + d_idx]
            candidates.append(
                {
                    "subtype": "func_signature_default",
                    "key": f"fn:{fn_name}:{pname}",
                    "question": (
                        f"Find the top-level function `{fn_name}` in the provided repository files. "
                        f"Return a JSON object with exact keys:\n"
                        f'- `"answer"`: an object with exact keys `"file"` (exact file path from `=== FILE: ... ===`), '
                        f'`"parameters"` (ordered list of parameter names as declared in `def {fn_name}(...)`), '
                        f'and `"default_value"` (the exact JSON literal default value of parameter `{pname}`).\n'
                        f'- `"citations"`: list containing the exact file path where `{fn_name}` is defined.'
                    ),
                    "expected": {
                        "answer": {"file": fpath, "parameters": params, "default_value": lit_val},
                        "citations": [fpath],
                    },
                    "verify_spec": {
                        "field_modes": {
                            "answer.file": "path_exact",
                            "citations": "path_set",
                        }
                    },
                }
            )
            break

    for (cls_name, meth_name), defs in sorted(class_method_defs.items()):
        if len(defs) != 1 or class_name_counts[cls_name] != 1:
            continue
        if meth_name.startswith("_") and meth_name != "__init__":
            continue
        fpath, fn_node = defs[0]
        a = fn_node.args
        if not a.defaults or a.posonlyargs or a.kwonlyargs or a.vararg is not None or a.kwarg is not None:
            continue
        params = [arg.arg for arg in a.args]
        default_offset = len(params) - len(a.defaults)
        for d_idx, d_node in enumerate(a.defaults):
            ok_lit, lit_val = _is_clean_literal_default(d_node)
            if not ok_lit:
                continue
            pname = params[default_offset + d_idx]
            candidates.append(
                {
                    "subtype": "func_signature_default",
                    "key": f"meth:{cls_name}.{meth_name}:{pname}",
                    "question": (
                        f"Find the method `{cls_name}.{meth_name}` defined directly on top-level class `{cls_name}` "
                        f"in the provided repository files. Return a JSON object with exact keys:\n"
                        f'- `"answer"`: an object with exact keys `"file"` (exact file path from `=== FILE: ... ===`), '
                        f'`"parameters"` (ordered list of all parameter names as declared in `def {meth_name}(...)`, including `self`/`cls` if present), '
                        f'and `"default_value"` (the exact JSON literal default value of parameter `{pname}`).\n'
                        f'- `"citations"`: list containing the exact file path where `{cls_name}.{meth_name}` is defined.'
                    ),
                    "expected": {
                        "answer": {"file": fpath, "parameters": params, "default_value": lit_val},
                        "citations": [fpath],
                    },
                    "verify_spec": {
                        "field_modes": {
                            "answer.file": "path_exact",
                            "citations": "path_set",
                        }
                    },
                }
            )
            break

    # Subtype 1C: Count & list all files defining top-level class/function Z
    for sym, fset in sorted(top_symbol_files.items()):
        if sym.startswith("_") or sym in nested_symbol_names:
            continue
        if 2 <= len(fset) <= 9:
            files_sorted = sorted(fset)
            candidates.append(
                {
                    "subtype": "files_defining_symbol",
                    "key": f"sym:{sym}",
                    "question": (
                        f"Find every file in the provided repository snapshot that defines a top-level class or "
                        f"top-level function named `{sym}`. Return a JSON object with exact keys:\n"
                        f'- `"answer"`: an object with exact keys `"count"` (integer number of matching files) '
                        f'and `"files"` (lexicographically sorted list of matching file paths).\n'
                        f'- `"citations"`: the same sorted list of matching file paths.'
                    ),
                    "expected": {
                        "answer": {"count": len(files_sorted), "files": files_sorted},
                        "citations": files_sorted,
                    },
                    "verify_spec": {
                        "field_modes": {
                            "answer.files": "sorted_str_list",
                            "citations": "path_set",
                        }
                    },
                }
            )

    # Subtype 1D: All top-level classes directly defining method M
    for meth, pairs in sorted(top_method_classes.items()):
        if meth.startswith("_") or meth in nested_method_classes:
            continue
        cls_names = sorted({c for c, _ in pairs})
        cites = sorted({fp for _, fp in pairs})
        if 2 <= len(cls_names) <= 14 and len(cites) >= 2:
            candidates.append(
                {
                    "subtype": "classes_defining_method",
                    "key": f"method:{meth}",
                    "question": (
                        f"Identify all top-level classes in the provided repository files that directly define "
                        f"a method named `{meth}` in their class body (not merely inherited). "
                        f"Return a JSON object with exact keys:\n"
                        f'- `"answer"`: lexicographically sorted list of unique class names\n'
                        f'- `"citations"`: lexicographically sorted list of unique file paths defining those classes.'
                    ),
                    "expected": {"answer": cls_names, "citations": cites},
                    "verify_spec": {
                        "field_modes": {
                            "answer": "sorted_str_list",
                            "citations": "path_set",
                        }
                    },
                }
            )

    # Subtype 1E: Unique class C -> exact file path + sorted list of non-dunder methods defined directly on C
    for f in bundle:
        fpath = f["path"]
        for node in f["tree"].body:
            if not isinstance(node, ast.ClassDef):
                continue
            if node.name.startswith("_") or class_name_counts[node.name] != 1:
                continue
            direct_methods = sorted(
                {
                    item.name
                    for item in node.body
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and not item.name.startswith("__")
                }
            )
            if 3 <= len(direct_methods) <= 14:
                candidates.append(
                    {
                        "subtype": "class_methods_list",
                        "key": f"clsmeth:{node.name}",
                        "question": (
                            f"Find the top-level class `{node.name}` in the provided repository files. "
                            f"Return a JSON object with exact keys:\n"
                            f'- `"answer"`: an object with exact keys `"file"` (exact file path from `=== FILE: ... ===`) '
                            f'and `"methods"` (lexicographically sorted list of all method names defined directly in `{node.name}` '
                            f'excluding dunder methods whose names start with `__`).\n'
                            f'- `"citations"`: list containing the exact file path where `{node.name}` is defined.'
                        ),
                        "expected": {
                            "answer": {"file": fpath, "methods": direct_methods},
                            "citations": [fpath],
                        },
                        "verify_spec": {
                            "field_modes": {
                                "answer.file": "path_exact",
                                "answer.methods": "sorted_str_list",
                                "citations": "path_set",
                            }
                        },
                    }
                )

    return candidates


def _assemble_repo_bundle(
    primary_repo: str,
    repo_files_map: dict[str, list[dict[str, Any]]],
    all_split_repos: tuple[str, ...],
    rng: random.Random,
    target_tokens: int,
    min_tokens: int,
    max_tokens: int,
) -> list[dict[str, Any]]:
    """Build a 15–35 file bundle whose rendered prompt lands cleanly in [min_tokens, max_tokens]."""
    primary_pool = list(repo_files_map[primary_repo])
    rng.shuffle(primary_pool)

    # Supplement repos when needed so 15–35 files always hit [min_tokens, max_tokens] cleanly
    other_repos = [r for r in all_split_repos if r != primary_repo]
    rng.shuffle(other_repos)
    supplement_pool: list[dict[str, Any]] = []
    if len(primary_pool) < 28 or sum(f["tokens"] for f in primary_pool) < int(max_tokens * 1.4):
        for other in other_repos:
            extra = list(repo_files_map[other])
            rng.shuffle(extra)
            supplement_pool.extend(extra)
            if len(primary_pool) + len(supplement_pool) >= 60 and (
                sum(f["tokens"] for f in primary_pool) + sum(f["tokens"] for f in supplement_pool) >= max_tokens * 2
            ):
                break

    # Reserve ~550 tokens for instructions + question wrapper
    body_target = target_tokens - 500
    body_min = min_tokens - 250
    body_max = max_tokens - 600

    selected: list[dict[str, Any]] = []
    used_paths: set[str] = set()
    cur_tok = 0

    # If primary repo is very small (e.g., iniconfig / gpxpy), include all/most of its files first!
    if len(primary_pool) <= 14:
        for f in primary_pool:
            if cur_tok + f["tokens"] <= body_max and len(selected) < 35:
                selected.append(f)
                used_paths.add(f["path"])
                cur_tok += f["tokens"]

    combined_pool = [f for f in primary_pool + supplement_pool if f["path"] not in used_paths]
    # Pick medium files first if we still need to reach >= 15 files cleanly without overshooting
    small_med = [f for f in combined_pool if f["tokens"] <= 1400]
    large = [f for f in combined_pool if f["tokens"] > 1400]
    rng.shuffle(small_med)
    rng.shuffle(large)

    # First ensure we can reach >= 15 files comfortably
    for f in small_med:
        if len(selected) >= 15 and cur_tok >= body_target:
            break
        if len(selected) >= 35:
            break
        if cur_tok + f["tokens"] <= body_max:
            selected.append(f)
            used_paths.add(f["path"])
            cur_tok += f["tokens"]

    # Fill up to target tokens using remaining files
    rem = [f for f in combined_pool if f["path"] not in used_paths]
    rng.shuffle(rem)
    for f in rem:
        if cur_tok >= body_target and len(selected) >= 15:
            break
        if len(selected) >= 35:
            break
        if cur_tok + f["tokens"] <= body_max:
            selected.append(f)
            used_paths.add(f["path"])
            cur_tok += f["tokens"]

    # If still under body_min, swap smallest files with larger files from the pool
    if cur_tok < body_min:
        rem_big = sorted(
            [f for f in combined_pool if f["path"] not in used_paths],
            key=lambda x: x["tokens"],
            reverse=True,
        )
        for big in rem_big:
            if cur_tok >= body_min:
                break
            if len(selected) < 35 and cur_tok + big["tokens"] <= body_max:
                selected.append(big)
                used_paths.add(big["path"])
                cur_tok += big["tokens"]
            elif selected:
                # Replace smallest file in selected (except keep primary repo representation)
                replaceable = sorted(
                    [i for i, sf in enumerate(selected) if sf["repo"] != primary_repo or len(primary_pool) > 14],
                    key=lambda i: selected[i]["tokens"],
                )
                for idx in replaceable:
                    delta = big["tokens"] - selected[idx]["tokens"]
                    if delta > 0 and cur_tok + delta <= body_max:
                        used_paths.discard(selected[idx]["path"])
                        selected[idx] = big
                        used_paths.add(big["path"])
                        cur_tok += delta
                        break

    rng.shuffle(selected)
    return selected


def build_repo_xref_tasks(
    *,
    split: str,
    repos: tuple[str, ...],
    count: int,
    min_tokens: int,
    max_tokens: int,
    seed: int,
    repos_root: Path = REAL_SWE_REPOS_DIR,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    repo_files_map = {r: _load_repo_py_files(r, repos_root) for r in repos}
    tasks: list[dict[str, Any]] = []
    seen_q_sigs: set[tuple[str, str, tuple[str, ...]]] = set()
    subtype_counts: dict[str, int] = defaultdict(int)
    subtype_order = [
        "subclasses_of_base",
        "files_defining_symbol",
        "classes_defining_method",
        "func_signature_default",
        "class_methods_list",
    ]

    attempts = 0
    stall_on_idx = 0
    last_idx = -1
    while len(tasks) < count and attempts < count * 40:
        attempts += 1
        idx = len(tasks)
        if idx == last_idx:
            stall_on_idx += 1
        else:
            last_idx = idx
            stall_on_idx = 0

        repo_shift = stall_on_idx // 6
        primary_repo = repos[(idx + repo_shift) % len(repos)]
        # Prioritize whichever AST subtype currently has the lowest count for balanced coverage
        least_used_subtypes = sorted(subtype_order, key=lambda st: (subtype_counts[st], subtype_order.index(st)))
        desired_subtype = least_used_subtypes[stall_on_idx % len(least_used_subtypes)]
        # Spread target tokens smoothly across [min_tokens + 1200, max_tokens - 1200]
        frac = (idx + 0.5) / max(1, count)
        base_target = int((min_tokens + 1200) + frac * ((max_tokens - 1200) - (min_tokens + 1200)))
        target_tok = max(min_tokens + 900, min(max_tokens - 900, base_target + rng.randint(-1200, 1200)))

        bundle = _assemble_repo_bundle(
            primary_repo=primary_repo,
            repo_files_map=repo_files_map,
            all_split_repos=repos,
            rng=rng,
            target_tokens=target_tok,
            min_tokens=min_tokens,
            max_tokens=max_tokens,
        )
        if not (15 <= len(bundle) <= 35):
            continue

        cands = _analyze_bundle_candidates(bundle)
        if not cands:
            continue

        # Prefer candidates matching the least-used subtypes and citing the primary repo
        primary_short = _short_repo_name(primary_repo)
        preferred: list[dict[str, Any]] = []
        for st in least_used_subtypes:
            st_cands = [c for c in cands if c["subtype"] == st]
            prim_st = [c for c in st_cands if any(p.startswith(f"{primary_short}/") for p in c["expected"]["citations"])]
            rng.shuffle(prim_st)
            rng.shuffle(st_cands)
            preferred.extend(prim_st)
            preferred.extend(c for c in st_cands if c not in prim_st)

        chosen = None
        for cand in preferred:
            sig = (cand["subtype"], cand["key"], tuple(cand["expected"]["citations"]))
            if sig not in seen_q_sigs:
                chosen = cand
                seen_q_sigs.add(sig)
                break
        if chosen is None:
            continue

        files_block = "\n".join(
            f"=== FILE: {f['path']} ===\n{f['content'].rstrip()}\n=== END FILE: {f['path']} ===\n"
            for f in bundle
        )
        prompt = (
            "You are given a multi-file Python repository snapshot below. "
            "Read ALL files carefully and answer the cross-reference question with 100% precision.\n\n"
            f"{files_block}\n"
            "=== QUESTION ===\n"
            f"{chosen['question']}\n\n"
            "Output ONLY a single valid JSON object (raw JSON or inside a ```json ... ``` block) "
            "with exact keys and no other JSON objects."
        )
        tok_len = count_rendered_prompt_tokens(prompt)
        if not (min_tokens <= tok_len <= max_tokens):
            continue

        subtype_counts[chosen["subtype"]] += 1
        repos_used = sorted({f["repo"] for f in bundle})
        tasks.append(
            {
                "task_id": f"lc_{split}_repo_xref_{idx:04d}",
                "domain": "long_context",
                "split": split,
                "family": "repo_xref",
                "subtype": chosen["subtype"],
                "prompt": prompt,
                "expected": chosen["expected"],
                "verify_spec": chosen["verify_spec"],
                "prompt_tokens": tok_len,
                "meta": {
                    "primary_repo": primary_repo,
                    "repos_used": repos_used,
                    "num_files": len(bundle),
                },
            }
        )

    if len(tasks) != count:
        raise RuntimeError(f"repo_xref ({split}): only built {len(tasks)}/{count} tasks")
    return tasks


# ===========================================================================
# Dataset Builder: Family 2 — Multi-Needle Telemetry / CI Log Aggregation (`log_agg`)
# ===========================================================================
_LOG_VOCAB = {
    "train": {
        "services": [
            "auth-gateway",
            "billing-ledger",
            "order-router",
            "search-indexer",
            "media-transcoder",
            "cache-warmer",
            "fraud-scorer",
            "notif-relay",
            "ingest-collector",
            "schema-registry",
            "quota-enforcer",
            "session-broker",
            "audit-archiver",
            "catalog-sync",
            "edge-proxy",
            "metric-rollup",
        ],
        "regions": ["us-east-1", "us-west-2", "eu-central-1", "ap-northeast-1"],
        "envs": ["prod", "staging", "canary"],
        "metrics": ["latency_ms", "cost_usd", "payload_kb", "cpu_sec"],
        "host_prefix": "srv-tr",
        "event_base": 100_000,
        "base_date": datetime(2025, 1, 10, 0, 0, 0),
        "msgs": [
            "dispatch batch finalized cleanly",
            "shard flush acknowledged by replica",
            "pipeline stage checkpoint persisted",
            "upstream handshake verified",
            "worker lease renewed on pool",
            "compaction window drained",
            "payload checksum validated",
            "circuit threshold within budget",
        ],
    },
    "test": {
        "services": [
            "telemetry-mux",
            "checkout-orchestrator",
            "vector-ranker",
            "webhook-dispatcher",
            "artifact-mirror",
            "dns-resolver",
            "feature-store",
            "pipeline-scheduler",
            "secret-rotator",
            "ledger-reconciler",
            "token-minter",
            "stream-compactor",
            "alert-correlator",
            "policy-evaluator",
            "graph-traversal",
            "backup-verifier",
        ],
        "regions": ["ca-central-1", "eu-west-2", "sa-east-1", "ap-southeast-2"],
        "envs": ["live", "preprod", "shadow"],
        "metrics": ["duration_ms", "credit_units", "egress_mb", "gpu_sec"],
        "host_prefix": "node-ev",
        "event_base": 600_000,
        "base_date": datetime(2026, 7, 15, 0, 0, 0),
        "msgs": [
            "job envelope sealed for archival",
            "consensus commit persisted to wal",
            "segment index uploaded to bucket",
            "ingress rate bucket replenished",
            "snapshot manifest signed cleanly",
            "downstream ack received in quorum",
            "health probe passed invariant check",
            "queue cursor advanced past barrier",
        ],
    },
}


def build_log_agg_tasks(
    *,
    split: str,
    count: int,
    min_tokens: int,
    max_tokens: int,
    seed: int,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    vocab = _LOG_VOCAB[split]
    tasks: list[dict[str, Any]] = []
    other_statuses = ["failed", "cancelled", "timeout", "queued", "aborted"]

    for idx in range(count):
        frac = (idx + 0.5) / max(1, count)
        target_tok = int((min_tokens + 1200) + frac * ((max_tokens - 1200) - (min_tokens + 1200)))
        target_tok = max(min_tokens + 800, min(max_tokens - 800, target_tok + rng.randint(-800, 800)))

        target_svc = vocab["services"][idx % len(vocab["services"])]
        target_env = vocab["envs"][idx % len(vocab["envs"])]
        target_region = vocab["regions"][(idx // 2) % len(vocab["regions"])]
        metric_name = vocab["metrics"][idx % len(vocab["metrics"])]

        day_start = vocab["base_date"] + timedelta(days=idx * 2, hours=rng.randint(0, 6))
        win_start = day_start + timedelta(minutes=rng.randint(20, 60))
        win_duration_min = rng.randint(45, 110)
        win_end = win_start + timedelta(minutes=win_duration_min)

        num_matches = rng.randint(5, 12)
        evt_base_for_task = vocab["event_base"] + idx * 1500

        # Estimate lines needed (~56 tokens per structured JSON log line)
        est_lines = max(180, int((target_tok - 320) / 57))
        num_near_miss = min(40, max(20, est_lines // 10))

        # Generate distinct metric values for matching events so max_event_id is strictly unique
        used_match_vals: set[float] = set()
        match_records: list[dict[str, Any]] = []
        for _ in range(num_matches):
            while True:
                val = round(rng.uniform(12.5, 485.0), 2)
                if val not in used_match_vals:
                    used_match_vals.add(val)
                    break
            ts_dt = win_start + timedelta(seconds=rng.randint(0, win_duration_min * 60))
            rec = {
                "event_id": "",  # assigned sequentially AFTER merging so no event_id shortcut exists!
                "ts": ts_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "service": target_svc,
                "env": target_env,
                "region": target_region,
                "status": "completed",
                "is_retry": False,
                metric_name: val,
                "host": f"{vocab['host_prefix']}-{rng.randint(10, 99)}",
                "build": f"sha-{rng.randint(100000, 999999):06x}",
                "msg": rng.choice(vocab["msgs"]),
            }
            match_records.append(rec)

        # Generate hard near-miss distractors (fail exactly 1 filter criterion!)
        distractor_records: list[dict[str, Any]] = []
        for nm_i in range(num_near_miss):
            fail_kind = nm_i % 5
            svc = target_svc
            env = target_env
            reg = target_region
            status = "completed"
            is_retry = False
            ts_dt = win_start + timedelta(seconds=rng.randint(0, win_duration_min * 60))

            if fail_kind == 0:
                is_retry = True
            elif fail_kind == 1:
                status = rng.choice(other_statuses)
            elif fail_kind == 2:
                # Strictly outside window (either before start or after end by 1–12 minutes)
                if nm_i % 2 == 0:
                    ts_dt = win_start - timedelta(seconds=rng.randint(60, 720))
                else:
                    ts_dt = win_end + timedelta(seconds=rng.randint(60, 720))
            elif fail_kind == 3:
                env = rng.choice([e for e in vocab["envs"] if e != target_env])
            else:
                reg = rng.choice([r for r in vocab["regions"] if r != target_region])

            distractor_records.append(
                {
                    "event_id": "",
                    "ts": ts_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "service": svc,
                    "env": env,
                    "region": reg,
                    "status": status,
                    "is_retry": is_retry,
                    metric_name: round(rng.uniform(15.0, 590.0), 2),
                    "host": f"{vocab['host_prefix']}-{rng.randint(10, 99)}",
                    "build": f"sha-{rng.randint(100000, 999999):06x}",
                    "msg": rng.choice(vocab["msgs"]),
                }
            )

        def make_bg_record() -> dict[str, Any]:
            svc = rng.choice([s for s in vocab["services"] if s != target_svc])
            ts_dt = day_start + timedelta(seconds=rng.randint(0, 6 * 3600))
            return {
                "event_id": "",
                "ts": ts_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "service": svc,
                "env": rng.choice(vocab["envs"]),
                "region": rng.choice(vocab["regions"]),
                "status": rng.choice(["completed", "completed", "failed", "cancelled", "timeout"]),
                "is_retry": rng.random() < 0.22,
                metric_name: round(rng.uniform(5.0, 620.0), 2),
                "host": f"{vocab['host_prefix']}-{rng.randint(10, 99)}",
                "build": f"sha-{rng.randint(100000, 999999):06x}",
                "msg": rng.choice(vocab["msgs"]),
            }

        bg_count = max(120, est_lines - len(match_records) - len(distractor_records))
        bg_records = [make_bg_record() for _ in range(bg_count)]

        def assemble_prompt(bg_list: list[dict[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
            non_match = distractor_records + bg_list
            rng.shuffle(non_match)
            total_slots = len(non_match) + len(match_records)
            # Spread matching needles evenly across early, middle, and late strata
            chosen_positions: set[int] = set()
            stride = total_slots / len(match_records)
            for m_i in range(len(match_records)):
                lo = int(m_i * stride)
                hi = max(lo, min(total_slots - 1, int((m_i + 1) * stride) - 1))
                pos = rng.randint(lo, hi)
                while pos in chosen_positions:
                    pos = (pos + 1) % total_slots
                chosen_positions.add(pos)

            merged: list[dict[str, Any]] = []
            m_iter = iter(match_records)
            nm_iter = iter(non_match)
            for pos in range(total_slots):
                base_rec = next(m_iter) if pos in chosen_positions else next(nm_iter)
                merged.append({**base_rec, "event_id": f"EVT-{evt_base_for_task + pos + 1:06d}"})

            log_blob = "\n".join(json.dumps(r, ensure_ascii=False) for r in merged)
            w_start_s = win_start.strftime("%Y-%m-%dT%H:%M:%SZ")
            w_end_s = win_end.strftime("%Y-%m-%dT%H:%M:%SZ")
            p = (
                "You are analyzing a production CI & telemetry NDJSON log stream. "
                "Each line is a JSON object representing one event.\n\n"
                "=== TELEMETRY LOGS ===\n"
                f"{log_blob}\n"
                "=== END TELEMETRY LOGS ===\n\n"
                "=== QUERY ===\n"
                "Filter ALL log events that satisfy EVERY ONE of the following conditions:\n"
                f'1. `service == "{target_svc}"`\n'
                f'2. `env == "{target_env}"`\n'
                f'3. `region == "{target_region}"`\n'
                f'4. `status == "completed"` (exclude failed, cancelled, timeout, queued, aborted)\n'
                f"5. `is_retry == false` (strictly exclude retries)\n"
                f'6. Timestamp `ts` is within `[{w_start_s}, {w_end_s}]` inclusive.\n\n'
                "Compute and return ONLY a single valid JSON object with exact keys:\n"
                '- `"count"`: integer number of matching events\n'
                f'- `"total_value"`: exact sum of `{metric_name}` across all matching events (rounded to 2 decimal places)\n'
                f'- `"max_event_id"`: the `event_id` of the matching event with the highest `{metric_name}`\n'
                '- `"citations"`: lexicographically sorted list of all matching `event_id` strings.'
            )
            return p, merged

        # Adjust background log count so exact rendered token count lands cleanly in [min_tokens, max_tokens]
        prompt, all_records = assemble_prompt(bg_records)
        tok_len = count_rendered_prompt_tokens(prompt)
        for _adj in range(4):
            if min_tokens <= tok_len <= max_tokens:
                break
            per_line = max(40.0, (tok_len - 320) / max(1, len(all_records)))
            delta_lines = int(round((target_tok - tok_len) / per_line))
            if delta_lines > 0:
                bg_records.extend(make_bg_record() for _ in range(delta_lines))
            elif delta_lines < 0:
                keep = max(40, len(bg_records) + delta_lines)
                bg_records = bg_records[:keep]
            prompt, all_records = assemble_prompt(bg_records)
            tok_len = count_rendered_prompt_tokens(prompt)

        if not (min_tokens <= tok_len <= max_tokens):
            raise RuntimeError(f"log_agg ({split}) idx={idx} tok_len={tok_len} out of [{min_tokens}, {max_tokens}]")

        # Programmatically re-verify ground truth directly from `all_records` (zero discrepancy possible!)
        w_start_s = win_start.strftime("%Y-%m-%dT%H:%M:%SZ")
        w_end_s = win_end.strftime("%Y-%m-%dT%H:%M:%SZ")
        verified_matches = [
            r
            for r in all_records
            if r["service"] == target_svc
            and r["env"] == target_env
            and r["region"] == target_region
            and r["status"] == "completed"
            and r["is_retry"] is False
            and (w_start_s <= r["ts"] <= w_end_s)
        ]
        assert len(verified_matches) == num_matches, f"unexpected match count {len(verified_matches)} vs {num_matches}"
        total_val = round(sum(float(r[metric_name]) for r in verified_matches), 2)
        max_rec = max(verified_matches, key=lambda r: float(r[metric_name]))
        cites = sorted(r["event_id"] for r in verified_matches)

        expected = {
            "count": len(verified_matches),
            "total_value": total_val,
            "max_event_id": max_rec["event_id"],
            "citations": cites,
        }
        tasks.append(
            {
                "task_id": f"lc_{split}_log_agg_{idx:04d}",
                "domain": "long_context",
                "split": split,
                "family": "log_agg",
                "prompt": prompt,
                "expected": expected,
                "verify_spec": {
                    "numeric_tol": 1e-3,
                    "field_modes": {
                        "citations": "citation_set",
                    },
                },
                "prompt_tokens": tok_len,
                "meta": {
                    "service": target_svc,
                    "metric": metric_name,
                    "num_lines": len(all_records),
                    "num_matches": len(verified_matches),
                    "event_id_min": min(r["event_id"] for r in all_records),
                    "event_id_max": max(r["event_id"] for r in all_records),
                },
            }
        )

    return tasks


# ===========================================================================
# Dataset Builder: Family 3 — Conflicting Spec & Chronological Policy Override
# ===========================================================================
_POLICY_VOCAB = {
    "train": {
        "systems": [
            "Atlas Ingress Controller",
            "Chronos Job Scheduler",
            "Cobalt Storage Fabric",
            "Helios Event Bus",
            "Kestrel Query Engine",
            "Lumen Edge Cache",
            "Meridian Identity Vault",
            "Nimbus Telemetry Sink",
            "Obsidian Billing Core",
            "Pegasus Batch Runner",
            "Quartz Metadata Store",
            "Solstice Model Router",
            "Vanguard Secrets Mesh",
            "Ember Stream Broker",
            "Falcon Artifact Hub",
        ],
        "owners": [
            "platform-core-sre",
            "data-infra-ops",
            "security-eng-east",
            "runtime-reliability",
            "storage-fabric-team",
            "edge-routing-guild",
            "compute-fleet-ops",
            "identity-trust-group",
        ],
        "regions": ["us-east-va", "us-west-or", "eu-central-fra", "ap-east-tyo", "us-central-ia"],
        "ciphers": ["AES-256-GCM", "CHACHA20-POLY1305", "AES-192-GCM", "XCHACHA20-POLY1305"],
        "params": [
            ("max_retries", "int", (2, 12)),
            ("rate_limit_rps", "int", (150, 4800)),
            ("session_ttl_minutes", "int", (15, 240)),
            ("retention_days", "int", (14, 365)),
            ("batch_limit", "int", (32, 1024)),
            ("oncall_owner", "owner", None),
            ("failover_region", "region", None),
            ("encryption_cipher", "cipher", None),
        ],
        "doc_base": 1000,
        "base_date": datetime(2024, 2, 1),
        "filler_topics": [
            "Network Topology & Peering Matrix",
            "Capacity Planning & Headroom Assumptions",
            "Observability Cardinality Guardrails",
            "Disaster Recovery Drill Checklist",
            "Schema Evolution & Backward Compatibility",
            "TLS Certificate Rotation Runbook",
            "Cold-Start Mitigation Strategy",
            "Multi-Tenant Fairness & Isolation",
            "Audit Trail Integrity & Hashing",
            "Canary Rollback Gate Criteria",
        ],
    },
    "test": {
        "systems": [
            "Borealis Mesh Gateway",
            "Cygnus Workflow Coordinator",
            "Draco Columnar Vault",
            "Halcyon Message Relay",
            "Lyra Index Federation",
            "Mirage CDN Origin",
            "Polaris Key Custodian",
            "Rigel Trace Pipeline",
            "Vega Settlement Ledger",
            "Zephyr Worker Grid",
            "Aether Feature Catalog",
            "Cassiopeia Inference Proxy",
        ],
        "owners": [
            "mesh-sre-north",
            "ledger-custody-ops",
            "federation-eng-west",
            "inference-platform-team",
            "vault-hardening-crew",
            "pipeline-control-sre",
            "cdn-origin-ops",
            "grid-dispatch-group",
        ],
        "regions": ["ca-montreal-1", "eu-north-sto", "sa-sp-1", "ap-south-syd", "eu-west-dub"],
        "ciphers": ["AEGIS-256", "AES-256-OCB", "ASCON-128A", "CAMELLIA-256-GCM"],
        "params": [
            ("retry_ceiling", "int", (3, 15)),
            ("ingress_cap_qps", "int", (200, 5500)),
            ("lease_window_minutes", "int", (10, 180)),
            ("archive_horizon_days", "int", (30, 540)),
            ("chunk_cap_items", "int", (64, 2048)),
            ("escalation_team", "owner", None),
            ("standby_zone", "region", None),
            ("transport_suite", "cipher", None),
        ],
        "doc_base": 6000,
        "base_date": datetime(2026, 1, 5),
        "filler_topics": [
            "Inter-Region Replication Bandwidth Model",
            "Queue Partitioning & Rebalance Semantics",
            "Deterministic Build Provenance Rules",
            "Chaos Injection Blast-Radius Controls",
            "Hardware Enclave Attestation Flow",
            "Zero-Downtime Migration Playbook",
            "Admission Control Queue Priorities",
            "Structured Log Scrubbing Policy",
            "Cold Storage Tiering Lifecycle",
            "Postmortem Blameless Review Protocol",
        ],
    },
}


def _sample_param_value(
    kind: str,
    bounds: tuple[int, int] | None,
    vocab: dict[str, Any],
    rng: random.Random,
    exclude: set[Any],
) -> Any:
    for _ in range(50):
        if kind == "int":
            lo, hi = bounds or (10, 100)
            step = 10 if hi >= 200 else 1
            val = rng.randrange(lo, hi + 1, step)
        elif kind == "owner":
            val = rng.choice(vocab["owners"])
        elif kind == "region":
            val = rng.choice(vocab["regions"])
        else:
            val = rng.choice(vocab["ciphers"])
        if val not in exclude:
            return val
    return val


def _make_filler_section(
    doc_id: str,
    title: str,
    other_system: str,
    date_str: str,
    rng: random.Random,
    vocab: dict[str, Any],
    paragraphs: int = 5,
) -> str:
    lines = [
        f"## [{doc_id}] {title} — {other_system}",
        f"Effective Date: {date_str} | Status: ACTIVE | Scope: {other_system}",
        "",
    ]
    for p_i in range(paragraphs):
        owner = rng.choice(vocab["owners"])
        reg = rng.choice(vocab["regions"])
        n1 = rng.randint(120, 980)
        n2 = rng.randint(5, 95)
        n3 = rng.randint(10, 60)
        lines.append(
            f"Paragraph {p_i + 1}: For subsystem `{other_system}`, operational baseline review #{rng.randint(100, 999)} "
            f"managed by `{owner}` in `{reg}` sets advisory telemetry sampling at {n1} events/sec with p99 queue depth "
            f"budget {n2} slots and graceful drain window {n3} seconds. Operators verifying steady-state saturation must "
            f"correlate shard skew, connection-pool churn, checkpoint lag, and memory watermark telemetry before "
            f"initiating automated rebalancing or manual traffic shifts across secondary availability zones."
        )
        lines.append("")
    return "\n".join(lines)


def build_policy_override_tasks(
    *,
    split: str,
    count: int,
    min_tokens: int,
    max_tokens: int,
    seed: int,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    vocab = _POLICY_VOCAB[split]
    tasks: list[dict[str, Any]] = []

    for idx in range(count):
        frac = (idx + 0.5) / max(1, count)
        target_tok = int((min_tokens + 1200) + frac * ((max_tokens - 1200) - (min_tokens + 1200)))
        target_tok = max(min_tokens + 800, min(max_tokens - 800, target_tok + rng.randint(-800, 800)))

        target_sys = vocab["systems"][idx % len(vocab["systems"])]
        other_systems = [s for s in vocab["systems"] if s != target_sys]
        chosen_params = rng.sample(vocab["params"], 4)

        doc_seq = vocab["doc_base"] + idx * 40
        spec_id = f"SPEC-{doc_seq:04d}"
        base_dt = vocab["base_date"] + timedelta(days=idx * 3)

        # Base spec sets initial values for all 4 parameters
        param_history: dict[str, list[tuple[str, str, Any]]] = {}  # pname -> [(date_str, doc_id, val)]
        base_vals: dict[str, Any] = {}
        for pname, pkind, pbounds in chosen_params:
            v = _sample_param_value(pkind, pbounds, vocab, rng, set())
            base_vals[pname] = v
            param_history[pname] = [(base_dt.strftime("%Y-%m-%d"), spec_id, v)]

        base_section = (
            f"## [{spec_id}] Primary Architecture Specification — {target_sys}\n"
            f"Effective Date: {base_dt.strftime('%Y-%m-%d')} | Status: ACTIVE | Scope: {target_sys}\n\n"
            f"This baseline specification establishes the initial production operating parameters for `{target_sys}`.\n"
            + "\n".join(f"- `{pname}`: `{base_vals[pname]}`" for pname, _, _ in chosen_params)
            + "\n\nAll subsequent ACTIVE addenda or errata with a strictly later Effective Date supersede the "
            "corresponding fields listed above.\n"
        )

        # Create 3–5 later dated ACTIVE addenda + 1 RETRACTED draft addendum (hard distractor!)
        # Shuffle addendum ID numbers so doc-ID ordering CANNOT be used as a shortcut for Effective Date!
        num_addenda = rng.randint(3, 5)
        addendum_num_pool = [doc_seq + 1 + k for k in range(num_addenda + 1)]
        rng.shuffle(addendum_num_pool)
        addenda_sections: list[tuple[str, str]] = []  # (date_str, markdown_text)
        cur_dt = base_dt
        for a_i in range(num_addenda):
            cur_dt = cur_dt + timedelta(days=rng.randint(12, 42))
            d_str = cur_dt.strftime("%Y-%m-%d")
            add_num = addendum_num_pool[a_i]
            add_id = f"ADD-{add_num:04d}" if a_i % 2 == 0 else f"ERR-{add_num:04d}"
            # Update 1–3 parameters per addendum
            k_upd = rng.randint(1, 3)
            upd_params = rng.sample(chosen_params, k_upd)
            # Ensure on the last addendum at least 2 params have been overridden overall
            if a_i == num_addenda - 1:
                unchanged = [p for p in chosen_params if len(param_history[p[0]]) == 1]
                if len(unchanged) >= 3:
                    upd_params = unchanged[:2]

            bullet_lines: list[str] = []
            for pname, pkind, pbounds in upd_params:
                prev_vals = {x[2] for x in param_history[pname]}
                new_val = _sample_param_value(pkind, pbounds, vocab, rng, prev_vals)
                prev_doc = param_history[pname][-1][1]
                param_history[pname].append((d_str, add_id, new_val))
                bullet_lines.append(
                    f"- `{pname}`: `{new_val}` (supersedes `{prev_doc}`)"
                )

            txt = (
                f"## [{add_id}] Policy Amendment — {target_sys}\n"
                f"Effective Date: {d_str} | Status: ACTIVE | Scope: {target_sys}\n\n"
                f"Following quarterly reliability review for `{target_sys}`, the following parameter updates "
                f"take effect on {d_str}:\n"
                + "\n".join(bullet_lines)
                + f"\n\nAll other parameters of `{target_sys}` remain governed by their latest ACTIVE specification.\n"
            )
            addenda_sections.append((d_str, txt))

        # Add 1 clearly labeled RETRACTED addendum with an even later date (tests Status filtering!)
        retract_dt = cur_dt + timedelta(days=rng.randint(5, 18))
        retract_id = f"ADD-{addendum_num_pool[num_addenda]:04d}"
        r_param = chosen_params[0]
        r_fake_val = _sample_param_value(
            r_param[1], r_param[2], vocab, rng, {x[2] for x in param_history[r_param[0]]}
        )
        retracted_section = (
            f"## [{retract_id}] Proposed Amendment (RETRACTED) — {target_sys}\n"
            f"Effective Date: {retract_dt.strftime('%Y-%m-%d')} | Status: RETRACTED | Scope: {target_sys}\n\n"
            f"NOTICE: This amendment was RETRACTED prior to rollout and MUST NOT be applied.\n"
            f"- `{r_param[0]}`: `{r_fake_val}` (RETRACTED — do not use)\n"
        )

        # Anti-shortcut ordering: shuffle addenda so they are NOT in chronological order in the document!
        # Guarantee at least one out-of-order inversion (an earlier-dated addendum placed AFTER a later-dated one)
        if len(addenda_sections) >= 2:
            shuffled_addenda = list(addenda_sections)
            rng.shuffle(shuffled_addenda)
            dates_in_doc = [d for d, _ in shuffled_addenda]
            if dates_in_doc == sorted(dates_in_doc):
                shuffled_addenda[-1], shuffled_addenda[-2] = shuffled_addenda[-2], shuffled_addenda[-1]
            key_blocks = [base_section] + [txt for _, txt in shuffled_addenda] + [retracted_section]
        else:
            key_blocks = [base_section] + [txt for _, txt in addenda_sections] + [retracted_section]

        # Build distractor sections (other subsystems + unrelated specs) sized to hit target_tok
        filler_counter = doc_seq + 10
        fillers: list[str] = []

        def add_filler() -> None:
            nonlocal filler_counter
            filler_counter += 1
            f_doc = f"NOTE-{filler_counter:04d}"
            f_title = rng.choice(vocab["filler_topics"])
            f_sys = rng.choice(other_systems)
            f_dt = (base_dt + timedelta(days=rng.randint(1, 200))).strftime("%Y-%m-%d")
            fillers.append(_make_filler_section(f_doc, f_title, f_sys, f_dt, rng, vocab, paragraphs=5))

        # Each 5-paragraph filler is ~530 tokens
        init_fillers = max(16, int((target_tok - 1600) / 530))
        for _ in range(init_fillers):
            add_filler()

        param_names = [p[0] for p in chosen_params]

        def render_doc(filler_list: list[str]) -> str:
            # Scatter key_blocks across the entire document (early, middle, late)
            total_slots = len(filler_list) + len(key_blocks)
            stride = total_slots / len(key_blocks)
            key_positions: list[int] = []
            used_pos: set[int] = set()
            for k_i in range(len(key_blocks)):
                lo = int(k_i * stride)
                hi = max(lo, min(total_slots - 1, int((k_i + 1) * stride) - 1))
                pos = rng.randint(lo, hi)
                while pos in used_pos:
                    pos = (pos + 1) % total_slots
                used_pos.add(pos)
                key_positions.append(pos)

            pos_to_key = dict(zip(key_positions, key_blocks))
            f_iter = iter(filler_list)
            sections: list[str] = []
            for pos in range(total_slots):
                if pos in pos_to_key:
                    sections.append(pos_to_key[pos])
                else:
                    sections.append(next(f_iter))

            body = "\n\n---\n\n".join(sections)
            return (
                f"You are reviewing a multi-section technical specification and amendment binder for `{target_sys}` "
                "(alongside notes for other subsystems).\n"
                "Resolution rules:\n"
                f"1. Consider ONLY sections with `Scope: {target_sys}` and `Status: ACTIVE`.\n"
                "2. Completely ignore any section with `Status: RETRACTED` or belonging to another subsystem.\n"
                "3. Sections may appear OUT OF CHRONOLOGICAL ORDER in the binder. For each parameter, "
                "the authoritative final effective value is the one set by the ACTIVE section with the **latest `Effective Date` (YYYY-MM-DD)**.\n\n"
                "=== SPECIFICATION BINDER ===\n"
                f"{body}\n"
                "=== END SPECIFICATION BINDER ===\n\n"
                "=== QUESTION ===\n"
                f"Determine the FINAL effective values and authoritative Doc IDs for `{target_sys}` for these exact 4 parameters: "
                f"{param_names}.\n"
                "Return ONLY a single valid JSON object with exact structure:\n"
                "{\n"
                '  "values": {<param_name>: <final_effective_value>, ...},\n'
                '  "superseding_doc_ids": {<param_name>: "<EXACT_DOC_ID>", ...}\n'
                "}"
            )

        prompt = render_doc(fillers)
        tok_len = count_rendered_prompt_tokens(prompt)
        for _adj in range(5):
            if min_tokens <= tok_len <= max_tokens:
                break
            per_sec = max(300.0, (tok_len - 1200) / max(1, len(fillers)))
            delta = int(round((target_tok - tok_len) / per_sec))
            if delta > 0:
                for _ in range(delta):
                    add_filler()
            elif delta < 0:
                fillers = fillers[: max(6, len(fillers) + delta)]
            prompt = render_doc(fillers)
            tok_len = count_rendered_prompt_tokens(prompt)

        if not (min_tokens <= tok_len <= max_tokens):
            raise RuntimeError(f"policy_override ({split}) idx={idx} tok_len={tok_len} out of [{min_tokens}, {max_tokens}]")

        # Ground truth = strictly latest Effective Date in param_history for each param
        final_values: dict[str, Any] = {}
        final_docs: dict[str, str] = {}
        field_modes: dict[str, str] = {}
        for pname in param_names:
            latest_dt_str, latest_doc_id, latest_val = max(param_history[pname], key=lambda t: t[0])
            final_values[pname] = latest_val
            final_docs[pname] = latest_doc_id
            field_modes[f"superseding_doc_ids.{pname}"] = "citation_id"

        expected = {
            "values": final_values,
            "superseding_doc_ids": final_docs,
        }
        tasks.append(
            {
                "task_id": f"lc_{split}_policy_override_{idx:04d}",
                "domain": "long_context",
                "split": split,
                "family": "policy_override",
                "prompt": prompt,
                "expected": expected,
                "verify_spec": {
                    "numeric_tol": 1e-3,
                    "field_modes": field_modes,
                },
                "prompt_tokens": tok_len,
                "meta": {
                    "target_system": target_sys,
                    "doc_ids": sorted({d for h in param_history.values() for _, d, _ in h} | {retract_id}),
                    "num_addenda": num_addenda,
                },
            }
        )

    return tasks


# ===========================================================================
# Dataset Builder: Family 4 — Multi-Document Structured JSON Extraction (`doc_extract`)
# ===========================================================================
_DOC_EXTRACT_VOCAB = {
    "train": {
        "doc_num_min": 1,
        "doc_num_max": 499,
        "codenames": [
            "Helios",
            "Cobalt",
            "Kestrel",
            "Lumen",
            "Meridian",
            "Nimbus",
            "Obsidian",
            "Pegasus",
            "Quartz",
            "Solstice",
            "Vanguard",
            "Cinder",
            "Ember",
            "Falcon",
            "Granite",
        ],
        "researchers": [
            "Dr. Maya Lin",
            "Dr. Owen Patel",
            "Dr. Clara Rossi",
            "Dr. Nathan Brooks",
            "Dr. Priya Nair",
            "Dr. Lucas Meyer",
            "Dr. Hannah Cho",
            "Dr. Mateo Silva",
            "Dr. Sofia Novak",
            "Dr. Daniel Okafor",
            "Dr. Rachel Kim",
            "Dr. Victor Alvarez",
        ],
        "datasets": [
            "corpus-alpha-v2",
            "bench-omega-v4",
            "synth-delta-v3",
            "trace-sigma-v5",
            "telemetry-kappa-v2",
            "eval-theta-v6",
            "curated-zeta-v1",
            "mixture-gamma-v3",
        ],
        "statuses": [
            "staging_approved",
            "canary_active",
            "shadow_eval",
            "frozen_rc2",
            "production_ga",
        ],
        "clusters": [
            "h100-pod-east",
            "b200-rack-central",
            "tpu-slice-west",
            "a100-pool-north",
            "mi300-ring-south",
        ],
        "memo_types": [
            "Weekly Experiment Log",
            "Ablation Study Memo",
            "Training Telemetry Digest",
            "Evaluation Sign-Off Note",
            "Compute Allocation Ledger",
            "Release Readiness Brief",
        ],
    },
    "test": {
        "doc_num_min": 501,
        "doc_num_max": 999,
        "codenames": [
            "Borealis",
            "Cygnus",
            "Draco",
            "Halcyon",
            "Lyra",
            "Mirage",
            "Polaris",
            "Rigel",
            "Vega",
            "Zephyr",
            "Aether",
            "Arcturus",
        ],
        "researchers": [
            "Dr. Elena Vance",
            "Dr. Samuel Park",
            "Dr. Amara Osei",
            "Dr. Henrik Lind",
            "Dr. Naomi Sato",
            "Dr. Gabriel Costa",
            "Dr. Tessa Moreau",
            "Dr. Ibrahim Haddad",
            "Dr. Chloe Bennett",
            "Dr. Arjun Mehta",
            "Dr. Freya Lindqvist",
            "Dr. Julian Ortiz",
        ],
        "datasets": [
            "archive-aurora-r2",
            "suite-celeste-r4",
            "pack-horizon-r3",
            "stream-nebulon-r5",
            "bundle-prism-r1",
            "shard-veritas-r6",
            "collection-zenith-r2",
            "slice-orionis-r3",
        ],
        "statuses": [
            "pilot_cleared",
            "rollout_phase1",
            "audit_pending",
            "signed_v3",
            "live_verified",
        ],
        "clusters": [
            "gpu-cell-zurich",
            "accel-bay-osaka",
            "fabric-node-toronto",
            "pod-grid-sydney",
            "rack-mesh-dublin",
        ],
        "memo_types": [
            "Lab Notebook Entry",
            "Benchmark Audit Dispatch",
            "Cluster Utilization Summary",
            "Model Governance Bulletin",
            "Milestone Verification Memo",
            "Deployment Gate Report",
        ],
    },
}


def _make_memo_body(
    doc_id: str,
    memo_type: str,
    entity_mention: str | None,
    fact_sentence: str | None,
    distractor_entities: list[str],
    vocab: dict[str, Any],
    rng: random.Random,
    paragraphs: int = 5,
) -> str:
    # Use neutral track titles (no entity leak in header!) so the reader must inspect memo bodies
    track_label = rng.choice(["Track-A", "Track-B", "Track-C", "Track-D", "Ops-Review", "Eval-Sync"])
    lines = [
        f"[{doc_id}] {memo_type} ({track_label})",
        f"Author: {rng.choice(vocab['researchers'])} | Cluster: {rng.choice(vocab['clusters'])}",
        "",
    ]
    fact_slot = rng.randint(0, max(0, paragraphs - 1)) if fact_sentence else -1
    for p_i in range(paragraphs):
        d_ent = rng.choice(distractor_entities)
        d_res = rng.choice(vocab["researchers"])
        d_ds = rng.choice(vocab["datasets"])
        d_cl = rng.choice(vocab["clusters"])
        d_score = round(rng.uniform(55.0, 96.5), 1)
        d_hrs = rng.randint(200, 4800)
        d_st = rng.choice(vocab["statuses"])
        # Distractor paragraphs ALWAYS refer strictly to distractor entities (NEVER the target entity!)
        para = (
            f"Note {p_i + 1}: Routine engineering synchronization for `{d_ent}` on `{d_cl}` "
            f"(coordinated with {d_res}) observed steady throughput across shard checkpoints using `{d_ds}`. "
            f"Preliminary telemetry for `{d_ent}` logged validation_score={d_score}, compute_hours={d_hrs}, "
            f"and status={d_st}. Downstream regression monitors confirmed stable gradient norms, "
            f"bounded KV-cache utilization, and deterministic seed reproducibility across evaluation sweeps."
        )
        if p_i == fact_slot and fact_sentence is not None:
            # Embed the exact authoritative fact cleanly inside the paragraph
            para = f"{para} {fact_sentence}"
        lines.append(para)
        lines.append("")
    return "\n".join(lines)


def build_doc_extract_tasks(
    *,
    split: str,
    count: int,
    min_tokens: int,
    max_tokens: int,
    seed: int,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    vocab = _DOC_EXTRACT_VOCAB[split]
    tasks: list[dict[str, Any]] = []

    all_fields = [
        "lead_researcher",
        "dataset_version",
        "validation_score",
        "compute_hours",
        "target_cluster",
        "deployment_status",
    ]

    for idx in range(count):
        frac = (idx + 0.5) / max(1, count)
        target_tok = int((min_tokens + 1200) + frac * ((max_tokens - 1200) - (min_tokens + 1200)))
        target_tok = max(min_tokens + 800, min(max_tokens - 800, target_tok + rng.randint(-800, 800)))

        num_docs = rng.randint(22, 34)  # strictly within 20–35 labeled memos!
        span = vocab["doc_num_max"] - vocab["doc_num_min"] + 1 - num_docs
        start_num = vocab["doc_num_min"] + ((idx * 17) % max(1, span))
        doc_ids = [f"DOC-{start_num + k:03d}" for k in range(num_docs)]

        base_code = vocab["codenames"][idx % len(vocab["codenames"])]
        target_ver = 10 + (idx % 85)
        target_entity = f"Project {base_code}-{target_ver}"
        # Confusable siblings with same prefix + other codenames
        siblings = [
            f"Project {base_code}-{target_ver - 2}",
            f"Project {base_code}-{target_ver + 3}",
            f"Project {base_code}-{target_ver + 7}",
        ]
        other_codes = [c for c in vocab["codenames"] if c != base_code]
        distractor_entities = siblings + [
            f"Project {rng.choice(other_codes)}-{rng.randint(10, 95)}" for _ in range(5)
        ]

        # Select 4–6 fields to extract for target_entity
        num_fields = 4 + (idx % 3)  # cycles cleanly over 4, 5, 6
        chosen_fields = all_fields[:num_fields]

        record: dict[str, Any] = {}
        fact_sentences: dict[str, str] = {}
        for f_name in chosen_fields:
            if f_name == "lead_researcher":
                v = rng.choice(vocab["researchers"])
                record[f_name] = v
                fact_sentences[f_name] = (
                    f"Officially confirmed for `{target_entity}`: the assigned `lead_researcher` is `{v}`."
                )
            elif f_name == "dataset_version":
                v = rng.choice(vocab["datasets"])
                record[f_name] = v
                fact_sentences[f_name] = (
                    f"Officially confirmed for `{target_entity}`: the locked `dataset_version` is `{v}`."
                )
            elif f_name == "validation_score":
                v = round(rng.uniform(62.1, 97.9), 1)
                record[f_name] = v
                fact_sentences[f_name] = (
                    f"Officially confirmed for `{target_entity}`: the final `validation_score` reached `{v}`."
                )
            elif f_name == "compute_hours":
                v = rng.randint(450, 8950)
                record[f_name] = v
                fact_sentences[f_name] = (
                    f"Officially confirmed for `{target_entity}`: total verified `compute_hours` equals `{v}`."
                )
            elif f_name == "target_cluster":
                v = rng.choice(vocab["clusters"])
                record[f_name] = v
                fact_sentences[f_name] = (
                    f"Officially confirmed for `{target_entity}`: the designated `target_cluster` is `{v}`."
                )
            else:  # deployment_status
                v = rng.choice(vocab["statuses"])
                record[f_name] = v
                fact_sentences[f_name] = (
                    f"Officially confirmed for `{target_entity}`: the current `deployment_status` is `{v}`."
                )

        # Assign each fact to a distinct memo spread across early, middle, and late documents
        stride = num_docs / len(chosen_fields)
        fact_doc_indices: list[int] = []
        used_idx: set[int] = set()
        for f_i in range(len(chosen_fields)):
            lo = int(f_i * stride)
            hi = max(lo, min(num_docs - 1, int((f_i + 1) * stride) - 1))
            d_idx = rng.randint(lo, hi)
            while d_idx in used_idx:
                d_idx = (d_idx + 1) % num_docs
            used_idx.add(d_idx)
            fact_doc_indices.append(d_idx)

        doc_idx_to_field = dict(zip(fact_doc_indices, chosen_fields))
        citations = {f_name: doc_ids[d_idx] for d_idx, f_name in doc_idx_to_field.items()}

        # Choose paragraphs per memo to match target_tok cleanly
        # Roughly ~105 tokens per paragraph
        paras_per_doc = max(3, min(14, int(round((target_tok - 450) / (num_docs * 105)))))

        def build_prompt_with_paras(p_cnt: int) -> str:
            sub_rng = random.Random(seed * 1000 + idx * 31 + p_cnt)
            memos: list[str] = []
            for d_i, did in enumerate(doc_ids):
                m_type = sub_rng.choice(vocab["memo_types"])
                if d_i in doc_idx_to_field:
                    fname = doc_idx_to_field[d_i]
                    memos.append(
                        _make_memo_body(
                            did,
                            m_type,
                            entity_mention=target_entity,
                            fact_sentence=fact_sentences[fname],
                            distractor_entities=distractor_entities,
                            vocab=vocab,
                            rng=sub_rng,
                            paragraphs=p_cnt,
                        )
                    )
                else:
                    memos.append(
                        _make_memo_body(
                            did,
                            m_type,
                            entity_mention=None,
                            fact_sentence=None,
                            distractor_entities=distractor_entities,
                            vocab=vocab,
                            rng=sub_rng,
                            paragraphs=p_cnt,
                        )
                    )
            corpus = "\n---\n\n".join(memos)
            return (
                f"You are given {num_docs} labeled engineering memos (`[{doc_ids[0]}]` through `[{doc_ids[-1]}]`). "
                "Several similarly named projects appear across the memos; extract facts ONLY for the exact target project requested.\n\n"
                "=== MEMO ARCHIVE ===\n"
                f"{corpus}\n"
                "=== END MEMO ARCHIVE ===\n\n"
                "=== EXTRACTION REQUEST ===\n"
                f"Extract the exact structured record for **`{target_entity}`** (do NOT confuse it with sibling projects!) "
                f"for these exact {len(chosen_fields)} fields: {chosen_fields}.\n"
                "Return ONLY a single valid JSON object with exact structure:\n"
                "{\n"
                '  "record": {<field_name>: <exact_value>, ...},\n'
                '  "citations": {<field_name>: "<DOC-xxx>", ...}\n'
                "}\n"
                "Use exact numeric types for numbers (`validation_score` float, `compute_hours` int) and exact document IDs like `\"DOC-012\"` for citations."
            )

        prompt = build_prompt_with_paras(paras_per_doc)
        tok_len = count_rendered_prompt_tokens(prompt)
        for _adj in range(6):
            if min_tokens <= tok_len <= max_tokens:
                break
            if tok_len < min_tokens:
                paras_per_doc += 1
            else:
                paras_per_doc = max(2, paras_per_doc - 1)
            prompt = build_prompt_with_paras(paras_per_doc)
            tok_len = count_rendered_prompt_tokens(prompt)

        if not (min_tokens <= tok_len <= max_tokens):
            raise RuntimeError(f"doc_extract ({split}) idx={idx} tok_len={tok_len} out of [{min_tokens}, {max_tokens}]")

        field_modes = {f"citations.{f}": "citation_id" for f in chosen_fields}
        expected = {"record": record, "citations": citations}
        tasks.append(
            {
                "task_id": f"lc_{split}_doc_extract_{idx:04d}",
                "domain": "long_context",
                "split": split,
                "family": "doc_extract",
                "prompt": prompt,
                "expected": expected,
                "verify_spec": {
                    "numeric_tol": 1e-3,
                    "field_modes": field_modes,
                },
                "prompt_tokens": tok_len,
                "meta": {
                    "target_entity": target_entity,
                    "num_docs": num_docs,
                    "doc_ids": doc_ids,
                },
            }
        )

    return tasks


# ===========================================================================
# Top-Level Dataset Builder & Overlap / Gold Self-Verification
# ===========================================================================
def build_long_context_datasets(
    out_dir: str | Path = DEFAULT_OUT_DIR,
    *,
    train_count: int = 300,
    test_count: int = 48,
    train_min_tokens: int = 10_000,
    train_max_tokens: int = 34_000,
    test_min_tokens: int = 10_000,
    test_max_tokens: int = 26_000,
    seed: int = 202605,
    repos_root: Path = REAL_SWE_REPOS_DIR,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate and save disjoint train (300) and held-out test (48) long-context JSONL datasets."""
    if train_count % 4 != 0 or test_count % 4 != 0:
        raise ValueError("train_count and test_count must be divisible by 4 (4 families)")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    n_tr = train_count // 4
    n_te = test_count // 4

    train_tasks = (
        build_repo_xref_tasks(
            split="train",
            repos=TRAIN_REPOS,
            count=n_tr,
            min_tokens=train_min_tokens,
            max_tokens=train_max_tokens,
            seed=seed + 11,
            repos_root=repos_root,
        )
        + build_log_agg_tasks(
            split="train",
            count=n_tr,
            min_tokens=train_min_tokens,
            max_tokens=train_max_tokens,
            seed=seed + 22,
        )
        + build_policy_override_tasks(
            split="train",
            count=n_tr,
            min_tokens=train_min_tokens,
            max_tokens=train_max_tokens,
            seed=seed + 33,
        )
        + build_doc_extract_tasks(
            split="train",
            count=n_tr,
            min_tokens=train_min_tokens,
            max_tokens=train_max_tokens,
            seed=seed + 44,
        )
    )

    test_tasks = (
        build_repo_xref_tasks(
            split="test",
            repos=TEST_REPOS,
            count=n_te,
            min_tokens=test_min_tokens,
            max_tokens=test_max_tokens,
            seed=seed + 1011,
            repos_root=repos_root,
        )
        + build_log_agg_tasks(
            split="test",
            count=n_te,
            min_tokens=test_min_tokens,
            max_tokens=test_max_tokens,
            seed=seed + 1022,
        )
        + build_policy_override_tasks(
            split="test",
            count=n_te,
            min_tokens=test_min_tokens,
            max_tokens=test_max_tokens,
            seed=seed + 1033,
        )
        + build_doc_extract_tasks(
            split="test",
            count=n_te,
            min_tokens=test_min_tokens,
            max_tokens=test_max_tokens,
            seed=seed + 1044,
        )
    )

    # Interleave families deterministically
    rng_tr = random.Random(seed + 701)
    rng_te = random.Random(seed + 702)
    rng_tr.shuffle(train_tasks)
    rng_te.shuffle(test_tasks)

    train_path = out / "train_long_context.jsonl"
    test_path = out / "test_long_context.jsonl"
    with train_path.open("w", encoding="utf-8") as f:
        for t in train_tasks:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    with test_path.open("w", encoding="utf-8") as f:
        for t in test_tasks:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")

    return train_tasks, test_tasks


def verify_long_context_datasets(
    train_tasks: list[dict[str, Any]],
    test_tasks: list[dict[str, Any]],
) -> dict[str, Any]:
    """Run exhaustive deterministic verification on gold answers, negatives, overlap, and token lengths."""
    env = LongContextEnv()

    # 1. Verify 100% gold pass & 100% negative rejection
    gold_ok = 0
    fenced_gold_ok = 0
    thinking_gold_ok = 0
    empty_reject = 0
    wrong_reject = 0
    all_tasks = train_tasks + test_tasks

    for t in all_tasks:
        gold_json = json.dumps(t["expected"], ensure_ascii=False)
        _, r1, done1, i1 = env.step(t, gold_json, 0)
        if r1 == 1.0 and done1 and i1["is_correct"]:
            gold_ok += 1

        _, r2, _, i2 = env.step(t, f"Here is the answer:\n```json\n{gold_json}\n```", 0)
        if r2 == 1.0 and i2["is_correct"]:
            fenced_gold_ok += 1

        _, r3, _, i3 = env.step(
            t, f"<|content_thought|>Checking citations carefully.<|content_text|>{gold_json}", 0
        )
        if r3 == 1.0 and i3["is_correct"]:
            thinking_gold_ok += 1

        _, r_empty, _, i_empty = env.step(t, "", 0)
        if r_empty == 0.0 and not i_empty["is_correct"]:
            empty_reject += 1

        # Perturb expected object slightly to verify strict negative rejection
        bad_obj = json.loads(gold_json)
        first_k = next(iter(bad_obj))
        bad_obj[first_k] = "__WRONG_VALUE__"
        _, r_bad, _, i_bad = env.step(t, json.dumps(bad_obj), 0)
        if r_bad == 0.0 and not i_bad["is_correct"]:
            wrong_reject += 1

    # 2. Strict 0% train/test overlap checks
    tr_prompts = {t["prompt"] for t in train_tasks}
    te_prompts = {t["prompt"] for t in test_tasks}
    prompt_overlap = len(tr_prompts & te_prompts)

    tr_repos = {r for t in train_tasks if t["family"] == "repo_xref" for r in t["meta"]["repos_used"]}
    te_repos = {r for t in test_tasks if t["family"] == "repo_xref" for r in t["meta"]["repos_used"]}
    repo_overlap = sorted(tr_repos & te_repos)

    tr_doc_ids = {
        d
        for t in train_tasks
        for d in (t["meta"].get("doc_ids") or [])
    }
    te_doc_ids = {
        d
        for t in test_tasks
        for d in (t["meta"].get("doc_ids") or [])
    }
    doc_id_overlap = sorted(tr_doc_ids & te_doc_ids)

    tr_entities = {
        e
        for t in train_tasks
        for e in (
            [t["meta"].get("target_entity"), t["meta"].get("target_system"), t["meta"].get("service")]
        )
        if e
    }
    te_entities = {
        e
        for t in test_tasks
        for e in (
            [t["meta"].get("target_entity"), t["meta"].get("target_system"), t["meta"].get("service")]
        )
        if e
    }
    entity_overlap = sorted(tr_entities & te_entities)

    tr_evt_ids = {
        c for t in train_tasks if t["family"] == "log_agg" for c in t["expected"]["citations"]
    }
    te_evt_ids = {
        c for t in test_tasks if t["family"] == "log_agg" for c in t["expected"]["citations"]
    }
    evt_overlap = sorted(tr_evt_ids & te_evt_ids)

    def _tok_stats(ts: list[dict[str, Any]]) -> dict[str, Any]:
        vals = [int(t["prompt_tokens"]) for t in ts]
        by_fam: dict[str, dict[str, int]] = {}
        for fam in ("repo_xref", "log_agg", "policy_override", "doc_extract"):
            fv = [int(t["prompt_tokens"]) for t in ts if t["family"] == fam]
            if fv:
                by_fam[fam] = {
                    "count": len(fv),
                    "min": min(fv),
                    "median": int(statistics.median(fv)),
                    "max": max(fv),
                }
        return {
            "count": len(vals),
            "min": min(vals),
            "median": int(statistics.median(vals)),
            "max": max(vals),
            "by_family": by_fam,
        }

    report = {
        "total_tasks": len(all_tasks),
        "gold_pass": f"{gold_ok}/{len(all_tasks)}",
        "fenced_gold_pass": f"{fenced_gold_ok}/{len(all_tasks)}",
        "thinking_gold_pass": f"{thinking_gold_ok}/{len(all_tasks)}",
        "empty_reject": f"{empty_reject}/{len(all_tasks)}",
        "wrong_reject": f"{wrong_reject}/{len(all_tasks)}",
        "overlap": {
            "prompts": prompt_overlap,
            "repos": repo_overlap,
            "doc_ids": doc_id_overlap,
            "entities": entity_overlap,
            "event_ids": evt_overlap,
        },
        "train_repos_covered": sorted(tr_repos),
        "test_repos_covered": sorted(te_repos),
        "train_tokens": _tok_stats(train_tasks),
        "test_tokens": _tok_stats(test_tasks),
    }

    assert gold_ok == len(all_tasks), f"gold_ok={gold_ok}/{len(all_tasks)}"
    assert fenced_gold_ok == len(all_tasks), f"fenced_gold_ok={fenced_gold_ok}/{len(all_tasks)}"
    assert thinking_gold_ok == len(all_tasks), f"thinking_gold_ok={thinking_gold_ok}/{len(all_tasks)}"
    assert empty_reject == len(all_tasks), f"empty_reject={empty_reject}/{len(all_tasks)}"
    assert wrong_reject == len(all_tasks), f"wrong_reject={wrong_reject}/{len(all_tasks)}"
    assert prompt_overlap == 0
    assert not repo_overlap
    assert not doc_id_overlap
    assert not entity_overlap
    assert not evt_overlap
    assert set(tr_repos) <= set(TRAIN_REPOS)
    assert set(te_repos) <= set(TEST_REPOS)
    assert report["train_tokens"]["max"] <= 40_000
    assert report["test_tokens"]["max"] <= 26_000

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Build & verify Phase 5 Long-Context RL datasets")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--train-count", type=int, default=300)
    parser.add_argument("--test-count", type=int, default=48)
    parser.add_argument("--seed", type=int, default=202605)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()

    if args.verify_only:
        tr = load_long_context_tasks(args.out_dir / "train_long_context.jsonl")
        te = load_long_context_tasks(args.out_dir / "test_long_context.jsonl")
    else:
        tr, te = build_long_context_datasets(
            out_dir=args.out_dir,
            train_count=args.train_count,
            test_count=args.test_count,
            seed=args.seed,
        )

    rep = verify_long_context_datasets(tr, te)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
