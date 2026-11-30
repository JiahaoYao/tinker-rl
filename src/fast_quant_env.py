"""Fast-Mode (`effort=0.0`) Quantization-Resilient RL Environment (`FastQuantEnv`) & Dataset Builder.

Targets local 2–3 bit quantization stability when thinking is disabled (`effort=0.0`) by
reinforcing crisp, explicit step-by-step scratchpad arithmetic (penalizing ultra-terse mental
leaps that collapse under aggressive quantization) alongside strict zero-thinking IFEval
constraint adherence and clean self-contained Python single-turn coding (`bwrap`).

Datasets built:
  - `data/fast_quant/train_fast_quant.jsonl` (600 tasks; `domain="fast_quant"`;
    85% `effort=0.0` / 15% `effort=0.2` stratified across 300 `arith_step` + 200 `ifeval` + 100 `code_fast`)
  - `data/fast_quant/test_fast_quant.jsonl` (60 held-out tasks; ALL `effort=0.0`;
    30 `arith_step` + 20 newly generated disjoint `ifeval` + 10 disjoint `code_fast`;
    strictly 0% overlap with train, `data/test/gsm8k.json`, `data/ifeval/test_ifeval.jsonl`,
    and `data/code/test/*`).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import re
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

from coding_env import (
    CodingSingleTurnEnv,
    _extract_required_signatures,
    build_coding_prompt,
    extract_python_code,
    grade_code_solution,
)
from ifeval_env import load_ifeval_tasks, verify_constraints
from math_grader import extract_answer, grade_answer, strip_thinking
from sandbox import PythonSandbox

REPO_ROOT = Path("/home/jimmy/Documents/Github/tinker-math-rl")
DATA_ROOT = REPO_ROOT / "data"
DEFAULT_OUT_DIR = DATA_ROOT / "fast_quant"

ARITH_STEP_INSTRUCTION = (
    "Solve the following problem clearly step by step. "
    "Show each intermediate arithmetic calculation explicitly line by line (using '='), "
    "and put your final answer inside \\boxed{}."
)

ARITH_CONCISE_INSTRUCTION = (
    "Solve concisely and put your final numerical answer inside \\boxed{}."
)

# Explicit arithmetic calculation step detector (e.g., "48 / 2 = 24", "9 * 2 = $18", "3x - 5 = 10")
_CALC_EQ_RE = re.compile(r"\d[^=\n]{0,40}=\s*(?:\\?\$)?\s*[-+]?\d")
_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:[''-][A-Za-z0-9]+)*")


def _norm_text_key(text: str) -> str:
    return " ".join(str(text).strip().lower().split())


def score_arith_step_response(
    decoded_turn: str,
    gold_answer: object,
    *,
    terse_reward: float = 0.65,
    overlong_reward: float = 0.85,
    min_calc_steps: int = 2,
    min_single_step_words: int = 25,
    max_concise_words: int = 300,
) -> tuple[float, dict[str, Any]]:
    """Grade `arith_step` response with step-by-step quant-resilience shaping.

    Rules:
      - Answer MUST satisfy `grade_answer(extract_answer(decoded_turn), gold)` for `is_correct=True`.
      - Wrong answer -> `reward = 0.0`, `is_correct = False`.
      - Correct + (`>= 2` explicit calculation steps OR `>= 25` words) + concise (`<= 300` words)
        -> `reward = 1.0`, `is_correct = True`.
      - Correct + ultra-terse mental leap (`< 2` calc steps AND `< 25` words)
        -> `reward = 0.65`, `is_correct = True`.
      - Correct + overly verbose (`> 300` words) -> `reward = 0.85`, `is_correct = True`.
    """
    pred = extract_answer(decoded_turn)
    ok = grade_answer(pred, gold_answer)
    visible = strip_thinking(decoded_turn).strip()
    calc_matches = _CALC_EQ_RE.findall(visible)
    calc_steps = len(calc_matches)
    calc_lines = sum(1 for ln in visible.splitlines() if _CALC_EQ_RE.search(ln))
    word_count = len(_WORD_RE.findall(visible))

    has_explicit_steps = (calc_steps >= min_calc_steps) or (word_count >= min_single_step_words)
    is_concise = word_count <= max_concise_words
    ultra_terse = not has_explicit_steps
    overlong = word_count > max_concise_words

    if not ok:
        reward = 0.0
    elif ultra_terse:
        reward = float(terse_reward)
    elif is_concise:
        reward = 1.0
    else:
        reward = float(overlong_reward)

    return reward, {
        "is_correct": ok,
        "reward": reward,
        "pred": pred,
        "gold": str(gold_answer),
        "calc_steps": calc_steps,
        "calc_lines": calc_lines,
        "word_count": word_count,
        "has_explicit_steps": has_explicit_steps,
        "ultra_terse": ultra_terse,
        "overlong": overlong,
        "kind": "arith_step",
        "domain": "fast_quant",
    }


# ---------------------------------------------------------------------------
# FastQuantEnv (AgentEnv protocol)
# ---------------------------------------------------------------------------
class FastQuantEnv:
    """Single-turn fast-mode (`effort=0.0`) quant-resilient environment across math, IFEval, and code."""

    def __init__(
        self,
        sandbox: PythonSandbox | None = None,
        *,
        timeout_s: float = 5.0,
        max_memory_mb: int = 512,
        max_concurrent: int = 12,
        terse_reward: float = 0.65,
        overlong_reward: float = 0.85,
        ifeval_partial_credit: bool = False,
    ) -> None:
        self.sandbox = sandbox or PythonSandbox(
            timeout_s=timeout_s,
            max_memory_mb=max_memory_mb,
            max_concurrent=max_concurrent,
        )
        self.code_env = CodingSingleTurnEnv(
            sandbox=self.sandbox,
            partial_credit=False,
        )
        self.terse_reward = float(terse_reward)
        self.overlong_reward = float(overlong_reward)
        self.ifeval_partial_credit = bool(ifeval_partial_credit)

    def tool_schemas(self, task: dict[str, Any]) -> list[dict[str, Any]] | None:
        return None

    def max_turns_for(self, task: dict[str, Any]) -> int:
        return 1

    def cleanup(self, task_id: str) -> None:
        return None

    def initial_messages(self, task: dict[str, Any]) -> list[dict[str, str]]:
        kind = str(task.get("kind", "arith_step"))
        if kind == "code_fast":
            return self.code_env.initial_messages(task)
        if kind == "ifeval":
            return [{"role": "user", "content": str(task["prompt"])}]
        # arith_step: on train split, mix 50% plain "Solve concisely" prompts (matching local gsm8k_fast)
        # so the model learns compact explicit step-by-step arithmetic even without an explicit hint!
        if task.get("split") == "train" and task.get("problem"):
            if sum(ord(c) for c in str(task.get("task_id") or "")) % 2 == 0:
                return [{"role": "user", "content": f"{str(task['problem']).strip()}\n\n{ARITH_CONCISE_INSTRUCTION}"}]
        if task.get("prompt"):
            return [{"role": "user", "content": str(task["prompt"])}]
        return [{"role": "user", "content": f"{str(task['problem']).strip()}\n\n{ARITH_STEP_INSTRUCTION}"}]

    def _step_arith_step(
        self, task: dict[str, Any], decoded_turn: str
    ) -> tuple[list[dict[str, str]] | None, float, bool, dict[str, Any]]:
        reward, info = score_arith_step_response(
            decoded_turn,
            task["answer"],
            terse_reward=self.terse_reward,
            overlong_reward=self.overlong_reward,
        )
        return None, reward, True, info

    def _step_ifeval(
        self, task: dict[str, Any], decoded_turn: str
    ) -> tuple[list[dict[str, str]] | None, float, bool, dict[str, Any]]:
        constraints = task.get("constraints", [])
        all_ok, frac, details = verify_constraints(decoded_turn, constraints)
        reward = 1.0 if all_ok else (frac if self.ifeval_partial_credit else 0.0)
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
                "kind": "ifeval",
                "domain": "fast_quant",
            },
        )

    async def step_async(
        self, task: dict[str, Any], decoded_turn: str, turn_idx: int
    ) -> tuple[list[dict[str, str]] | None, float, bool, dict[str, Any]]:
        kind = str(task.get("kind", "arith_step"))
        if kind == "arith_step":
            return self._step_arith_step(task, decoded_turn)
        if kind == "ifeval":
            return self._step_ifeval(task, decoded_turn)
        if kind == "code_fast":
            code = extract_python_code(decoded_turn)
            grade = await grade_code_solution(
                code,
                task,
                self.sandbox,
                partial_credit=False,
            )
            info = grade.to_info()
            info["kind"] = "code_fast"
            info["domain"] = "fast_quant"
            return None, float(grade.reward), True, info
        raise ValueError(f"Unsupported fast_quant task kind: {kind!r}")

    def step(
        self, task: dict[str, Any], decoded_turn: str, turn_idx: int
    ) -> tuple[list[dict[str, str]] | None, float, bool, dict[str, Any]]:
        kind = str(task.get("kind", "arith_step"))
        if kind == "arith_step":
            return self._step_arith_step(task, decoded_turn)
        if kind == "ifeval":
            return self._step_ifeval(task, decoded_turn)
        return asyncio.run(self.step_async(task, decoded_turn, turn_idx))


def load_fast_quant_tasks(path: str | Path) -> list[dict[str, Any]]:
    """Load fast_quant tasks from a JSONL file."""
    p = Path(path)
    tasks: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                tasks.append(json.loads(s))
    return tasks


# ===========================================================================
# Brand-New Disjoint Held-Out Test IFEval Tasks (0% overlap with train/test_ifeval)
# ===========================================================================
_FQ_TEST_IFEVAL_TOPICS: list[tuple[str, list[str], list[str]]] = [
    ("B-link tree locking", ["sibling", "latch"], ["spinlock", "blockchain"]),
    ("deterministic simulation testing", ["seed", "faults"], ["flaky", "production"]),
    ("RDMA kernel bypass", ["verbs", "pinned"], ["ethernet", "bluetooth"]),
    ("structured concurrency", ["nursery", "cancellation"], ["orphan", "callback"]),
    ("tail-latency hedging", ["percentile", "replica"], ["synchronous", "batching"]),
    ("wait-free ring buffers", ["atomic", "cursor"], ["mutex", "semaphore"]),
    ("adaptive radix trees", ["prefix", "node"], ["btree", "hashtable"]),
    ("epoch-based reclamation", ["grace", "retired"], ["mark-sweep", "refcount"]),
    ("QUIC connection migration", ["cid", "handover"], ["tcp", "telnet"]),
    ("incremental view maintenance", ["delta", "trigger"], ["recompute", "fullscan"]),
]

_FQ_TEST_CONCISE_QA: list[tuple[str, list[str]]] = [
    ("What HTTP status code means 'Gateway Timeout'?", ["504"]),
    ("What is the default TCP port for SMTP?", ["25"]),
    ("What is 23 * 27?", ["621"]),
    ("What is 2^11?", ["2048"]),
    ("What is the chemical symbol for silver?", ["Ag"]),
    ("What is the capital of Norway?", ["Oslo"]),
]

_FQ_TEST_PY_TASKS: list[tuple[str, str, str]] = [
    (
        "compute running prefix sums of a list of integers",
        "prefix_sums",
        "```python\ndef prefix_sums(nums: list[int]) -> list[int]:\n    out, total = [], 0\n    for x in nums:\n        total += x\n        out.append(total)\n    return out\n```",
    ),
    (
        "clamp a float value between low and high bounds",
        "clamp_value",
        "```python\ndef clamp_value(x: float, low: float, high: float) -> float:\n    return max(low, min(high, x))\n```",
    ),
    (
        "deduplicate items in a list while preserving first-seen order",
        "dedup_ordered",
        "```python\ndef dedup_ordered(items: list) -> list:\n    seen = set()\n    return [x for x in items if not (x in seen or seen.add(x))]\n```",
    ),
]


def _build_disjoint_test_ifeval_tasks() -> list[tuple[dict[str, Any], str]]:
    """Build 20 brand-new disjoint IFEval test tasks (all `effort=0.0`) with gold verifications."""
    out: list[tuple[dict[str, Any], str]] = []
    idx = 0

    def add(category: str, prompt: str, constraints: list[dict[str, Any]], sample_gold: str) -> None:
        nonlocal idx
        task = {
            "task_id": f"fq_test_ifeval_{idx:04d}",
            "domain": "fast_quant",
            "split": "test",
            "kind": "ifeval",
            "category": category,
            "effort": 0.0,
            "prompt": prompt,
            "constraints": constraints,
        }
        out.append((task, sample_gold))
        idx += 1

    # 1. 4 concise_qa tasks
    for q, answers in _FQ_TEST_CONCISE_QA[:4]:
        add(
            "concise_qa",
            f"Respond to this factual question concisely in at most 6 words with no extra explanation:\n{q}",
            [{"type": "concise_qa", "accepted_answers": answers, "max_words": 6}],
            answers[0],
        )

    # 2. 3 json_schema tasks
    for i in range(3):
        topic, req_kws, forbid_kws = _FQ_TEST_IFEVAL_TOPICS[i]
        keys = ["mechanism", "benefit", "overhead_level"]
        ktypes = {"mechanism": "string", "benefit": "string", "overhead_level": "integer"}
        raw_only = i % 2 == 0
        fmt_rule = (
            "Output ONLY raw valid JSON with no markdown fences and no surrounding prose."
            if raw_only
            else "Output ONLY a single JSON object with no extra prose outside the JSON."
        )
        prompt = (
            f"Summarize {topic} as a JSON object with exact keys {keys} (types: {ktypes}). "
            f"Include the words {req_kws} in the JSON string values and strictly avoid {forbid_kws}. {fmt_rule}"
        )
        constraints = [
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
        ]
        gold_obj = {
            "mechanism": f"{topic} uses {req_kws[0]} coordination",
            "benefit": f"reduces contention with {req_kws[1]} control",
            "overhead_level": 2,
        }
        gold_str = json.dumps(gold_obj) if raw_only else f"```json\n{json.dumps(gold_obj)}\n```"
        add("json_schema", prompt, constraints, gold_str)

    # 3. 3 bullets_keywords tasks
    for i in range(3, 6):
        topic, req_kws, forbid_kws = _FQ_TEST_IFEVAL_TOPICS[i]
        n_b = 3 + (i % 2)
        prompt = (
            f"Describe {topic} using EXACTLY {n_b} markdown bullet lines (each starting with '- '). "
            f"Output only those bullet lines, 25 to 75 words total, including '{req_kws[0]}' and '{req_kws[1]}', "
            f"and omitting '{forbid_kws[0]}' and '{forbid_kws[1]}'."
        )
        constraints = [
            {"type": "bullet_count", "count": n_b, "only_bullets": True},
            {"type": "word_count", "min": 25, "max": 75},
            {"type": "required_keywords", "keywords": req_kws},
            {"type": "forbidden_keywords", "keywords": forbid_kws},
        ]
        bullets = [
            f"- {topic} organizes concurrent operations using {req_kws[0]} primitives for predictable behavior.",
            f"- Clean {req_kws[1]} handling keeps tail behavior stable under heavy operational load.",
            "- Engineers monitor throughput and memory footprint continuously to verify invariants.",
            "- Automated stress tests validate edge cases before deployment.",
        ][:n_b]
        add("bullets_keywords", prompt, constraints, "\n".join(bullets))

    # 4. 3 markdown_table tasks
    for i in range(6, 9):
        topic, req_kws, forbid_kws = _FQ_TEST_IFEVAL_TOPICS[i]
        cols = ["Aspect", "Design", "Tradeoff"]
        prompt = (
            f"Present {topic} in a GitHub-flavored Markdown table with exact columns {cols} "
            f"and EXACTLY 3 data rows. Include '{req_kws[0]}' and do NOT mention '{forbid_kws[0]}'."
        )
        constraints = [
            {"type": "markdown_table", "columns": cols, "rows": 3},
            {"type": "required_keywords", "keywords": [req_kws[0]]},
            {"type": "forbidden_keywords", "keywords": [forbid_kws[0]]},
        ]
        gold = (
            "| Aspect | Design | Tradeoff |\n"
            "|---|---|---|\n"
            f"| Core | Uses {req_kws[0]} structure | Extra bookkeeping |\n"
            "| Memory | Compact layout | Pointer tuning |\n"
            "| Latency | Fast common path | Edge complexity |"
        )
        add("markdown_table", prompt, constraints, gold)

    # 5. 2 paragraphs_framing tasks
    for i in (0, 9):
        topic, req_kws, forbid_kws = _FQ_TEST_IFEVAL_TOPICS[i]
        prefix = "BRIEF:" if i == 0 else "NOTES:"
        suffix = "COMPLETE." if i == 0 else "VERIFIED."
        prompt = (
            f"Explain {topic} in EXACTLY 2 paragraphs separated by a blank line. "
            f"Start your response with '{prefix}' and end with '{suffix}'. "
            f"Use 35 to 95 words total, include '{req_kws[0]}' and '{req_kws[1]}', and avoid '{forbid_kws[0]}'."
        )
        constraints = [
            {"type": "paragraph_count", "count": 2},
            {"type": "start_end", "starts_with": prefix, "ends_with": suffix},
            {"type": "word_count", "min": 35, "max": 95},
            {"type": "required_keywords", "keywords": req_kws},
            {"type": "forbidden_keywords", "keywords": [forbid_kws[0]]},
        ]
        gold = (
            f"{prefix} {topic} improves systems reliability by structuring work around {req_kws[0]} "
            "guarantees so concurrent callers avoid unexpected stalls during bursts.\n\n"
            f"In production systems, careful {req_kws[1]} policies preserve correctness across retries "
            f"and simplify operational debugging during live traffic shifts. {suffix}"
        )
        add("paragraphs_framing", prompt, constraints, gold)

    # 6. 2 casing_numbered tasks
    for i, mode in ((2, "all_lowercase"), (4, "all_uppercase")):
        topic, req_kws, _ = _FQ_TEST_IFEVAL_TOPICS[i]
        mode_desc = "all lowercase letters" if mode == "all_lowercase" else "ALL UPPERCASE LETTERS"
        prompt = (
            f"Provide a numbered list (1. through 3.) of engineering guidelines for {topic}. "
            f"Write your ENTIRE response in {mode_desc}, use at most 55 words, and include '{req_kws[0]}'."
        )
        constraints = [
            {"type": "numbered_list", "count": 3},
            {"type": "casing", "mode": mode},
            {"type": "word_count", "max": 55},
            {"type": "required_keywords", "keywords": [req_kws[0]]},
        ]
        raw_gold = (
            f"1. measure {req_kws[0]} overhead early.\n"
            "2. bound queue depth under burst traffic.\n"
            "3. verify invariants with automated tests."
        )
        gold = raw_gold.lower() if mode == "all_lowercase" else raw_gold.upper()
        add("casing_numbered", prompt, constraints, gold)

    # 7. 3 code_block tasks
    for desc, fn_name, gold_code in _FQ_TEST_PY_TASKS:
        prompt = (
            f"Write a short, syntactically valid Python 3 function `{fn_name}` to {desc}. "
            "Output ONLY a single ```python ... ``` fenced code block with NO prose before or after."
        )
        constraints = [
            {
                "type": "code_block",
                "language": "python",
                "count": 1,
                "no_prose": True,
                "validate_syntax": True,
            },
            {"type": "required_keywords", "keywords": [fn_name]},
        ]
        add("code_block", prompt, constraints, gold_code)

    assert len(out) == 20, f"expected 20 disjoint test ifeval tasks, got {len(out)}"
    return out


# ===========================================================================
# Verified KodCode Sampler (bwrap-verified canonical solutions!)
# ===========================================================================
_DISALLOWED_LIBS = (
    "numpy",
    "pandas",
    "scipy",
    "torch",
    "tensorflow",
    "matplotlib",
    "sklearn",
    "requests",
    "flask",
    "django",
    "sqlite3",
    "cv2",
    "PIL",
    "sympy",
    "networkx",
    "bs4",
    "aiohttp",
    "fastapi",
    "sqlalchemy",
    "psycopg",
    "redis",
    "yaml",
)


def _load_code_test_prefixes(data_root: Path) -> set[str]:
    prefixes: set[str] = set()
    code_test_dir = data_root / "code" / "test"
    if not code_test_dir.exists():
        return prefixes
    for p in sorted(code_test_dir.glob("*.json")):
        try:
            rows = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        for r in rows:
            prob = r.get("problem") or r.get("instruct_prompt") or r.get("prompt") or ""
            if prob:
                prefixes.add(_norm_text_key(prob)[:160])
    return prefixes


async def _select_verified_kodcode_tasks(
    kodcode_rows: list[dict[str, Any]],
    *,
    train_count: int,
    test_count: int,
    forbidden_prefixes: set[str],
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Filter clean short/medium KodCode tasks and bwrap-verify 100% of canonical solutions."""
    rng = random.Random(seed)
    candidates: list[dict[str, Any]] = []
    seen_pref: set[str] = set(forbidden_prefixes)

    for idx, row in enumerate(kodcode_rows):
        prob = str(row.get("problem") or "").strip()
        sol = str(row.get("solutions") or "").strip()
        tests = str(row.get("tests") or "").strip()
        if not prob or not sol or not tests:
            continue
        if not (240 <= len(prob) <= 1250 and 45 <= len(sol) <= 950 and len(tests) <= 2200):
            continue
        if "def test_" not in tests or "pytest" in tests:
            continue
        combined = sol + "\n" + tests
        if any(lib in combined for lib in _DISALLOWED_LIBS):
            continue
        # Ensure clean signature injection matches CodingSingleTurnEnv
        sigs = _extract_required_signatures(prob, sol, tests)
        prob_final = prob
        if sigs:
            stub = "\n".join(sigs)
            prob_final = f"{prob_final.rstrip()}\n\nUse the exact signature:\n```python\n{stub}\n```"
        pref = _norm_text_key(prob)[:160]
        if pref in seen_pref:
            continue
        seen_pref.add(pref)
        candidates.append(
            {
                "orig_idx": idx,
                "problem": prob_final,
                "raw_problem": prob,
                "tests": tests,
                "canonical_solution": sol,
            }
        )

    rng.shuffle(candidates)
    sandbox = PythonSandbox(timeout_s=4.0, max_memory_mb=512, max_concurrent=12)

    needed = train_count + test_count
    verified: list[dict[str, Any]] = []
    batch_size = 32
    cursor = 0
    while len(verified) < needed and cursor < len(candidates):
        batch = candidates[cursor : cursor + batch_size]
        cursor += batch_size
        results = await asyncio.gather(
            *[
                grade_code_solution(
                    item["canonical_solution"],
                    item,
                    sandbox,
                    partial_credit=False,
                )
                for item in batch
            ]
        )
        for item, res in zip(batch, results, strict=True):
            if res.passed and not res.timed_out:
                verified.append(item)
                if len(verified) >= needed:
                    break

    if len(verified) < needed:
        raise RuntimeError(f"Only verified {len(verified)}/{needed} KodCode tasks inside bwrap")

    return verified[:train_count], verified[train_count : train_count + test_count]


# ===========================================================================
# Main Dataset Builder & Exhaustive Self-Verification
# ===========================================================================
def _assign_stratified_efforts(n: int, *, zero_ratio: float = 0.85) -> list[float]:
    n_zero = int(round(n * zero_ratio))
    n_low = n - n_zero
    return [0.0] * n_zero + [0.2] * n_low


def _clean_gsm8k_step_solution(raw_solution: str, gold_answer: str) -> str:
    """Convert a GSM8K `<<expr=val>>` reference solution into a clean step-by-step response for self-tests."""
    cleaned = re.sub(r"<<[^<>]*>>", "", raw_solution)
    cleaned = re.sub(r"####.*$", "", cleaned, flags=re.MULTILINE).strip()
    return f"{cleaned}\n\nFinal answer: \\boxed{{{gold_answer}}}"


async def build_fast_quant_datasets_async(
    out_dir: str | Path = DEFAULT_OUT_DIR,
    *,
    data_root: Path = DATA_ROOT,
    seed: int = 202605,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[tuple[dict[str, Any], str]]]:
    """Build `train_fast_quant.jsonl` (600 tasks) and `test_fast_quant.jsonl` (60 tasks)."""
    rng = random.Random(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Load existing test sets strictly to guarantee 0% leakage/overlap
    test_gsm8k_rows = json.loads((data_root / "test" / "gsm8k.json").read_text(encoding="utf-8"))
    test_math_rows = json.loads((data_root / "test" / "math.json").read_text(encoding="utf-8"))
    test_amc23_rows = json.loads((data_root / "test" / "amc23.json").read_text(encoding="utf-8"))
    forbidden_math_probs = {
        _norm_text_key(r["problem"])
        for r in (test_gsm8k_rows + test_math_rows + test_amc23_rows)
        if r.get("problem")
    }

    # 1. Arith-step tasks: 300 train (180 GSM8K + 70 MATH L1-3 + 50 AMC L<=3) + 30 test (GSM8K tail)
    train_gsm8k_all = json.loads((data_root / "train" / "gsm8k.json").read_text(encoding="utf-8"))
    # Reserve last 500 items of train/gsm8k.json strictly for held-out test pool (0% overlap with train AND data/test/gsm8k.json!)
    gsm8k_train_pool = [
        r
        for r in train_gsm8k_all[:-500]
        if r.get("problem") and r.get("answer") is not None and _norm_text_key(r["problem"]) not in forbidden_math_probs
    ]
    gsm8k_test_pool = [
        r
        for r in train_gsm8k_all[-500:]
        if r.get("problem") and r.get("answer") is not None and _norm_text_key(r["problem"]) not in forbidden_math_probs
    ]

    train_math_all = json.loads((data_root / "train" / "math.json").read_text(encoding="utf-8"))
    math_l13_pool = [
        r
        for r in train_math_all
        if r.get("problem")
        and r.get("answer") is not None
        and str(r.get("difficulty")) in ("1.0", "2.0", "3.0")
        and _norm_text_key(r["problem"]) not in forbidden_math_probs
    ]

    train_amc_all = json.loads((data_root / "train" / "amc.json").read_text(encoding="utf-8"))
    amc_pool = []
    for r in train_amc_all:
        if not r.get("problem") or r.get("answer") is None:
            continue
        try:
            diff = float(r.get("difficulty", 99.0))
        except Exception:
            continue
        if 1.0 <= diff <= 3.0 and _norm_text_key(r["problem"]) not in forbidden_math_probs:
            amc_pool.append(r)

    rng.shuffle(gsm8k_train_pool)
    rng.shuffle(gsm8k_test_pool)
    rng.shuffle(math_l13_pool)
    rng.shuffle(amc_pool)

    # Deduplicate across all selected arith items
    used_arith_keys: set[str] = set()

    def _pick_unique(pool: list[dict[str, Any]], k: int, source_tag: str) -> list[dict[str, Any]]:
        picked: list[dict[str, Any]] = []
        for r in pool:
            key = _norm_text_key(r["problem"])
            if key in used_arith_keys:
                continue
            used_arith_keys.add(key)
            picked.append({**r, "_source": source_tag})
            if len(picked) == k:
                break
        if len(picked) != k:
            raise RuntimeError(f"Only picked {len(picked)}/{k} items from {source_tag}")
        return picked

    arith_train_raw = (
        _pick_unique(gsm8k_train_pool, 180, "gsm8k_train")
        + _pick_unique(math_l13_pool, 70, "math_l1_3")
        + _pick_unique(amc_pool, 50, "amc_l1_3")
    )
    rng.shuffle(arith_train_raw)
    arith_train_effs = _assign_stratified_efforts(len(arith_train_raw), zero_ratio=0.85)
    rng.shuffle(arith_train_effs)

    train_arith_tasks: list[dict[str, Any]] = []
    for i, (r, eff) in enumerate(zip(arith_train_raw, arith_train_effs, strict=True)):
        prob_str = str(r["problem"]).strip()
        ans_str = str(r["answer"]).strip()
        item: dict[str, Any] = {
            "task_id": f"fq_train_arith_{i:04d}",
            "domain": "fast_quant",
            "split": "train",
            "kind": "arith_step",
            "source": r["_source"],
            "effort": eff,
            "problem": prob_str,
            "prompt": f"{prob_str}\n\n{ARITH_STEP_INSTRUCTION}",
            "answer": ans_str,
        }
        if r.get("solution"):
            item["reference_solution"] = str(r["solution"])
        train_arith_tasks.append(item)

    arith_test_raw = _pick_unique(gsm8k_test_pool, 30, "gsm8k_tail_heldout")
    test_arith_tasks: list[dict[str, Any]] = []
    for i, r in enumerate(arith_test_raw):
        prob_str = str(r["problem"]).strip()
        ans_str = str(r["answer"]).strip()
        test_arith_tasks.append(
            {
                "task_id": f"fq_test_arith_{i:04d}",
                "domain": "fast_quant",
                "split": "test",
                "kind": "arith_step",
                "source": r["_source"],
                "effort": 0.0,
                "problem": prob_str,
                "prompt": f"{prob_str}\n\n{ARITH_STEP_INSTRUCTION}",
                "answer": ans_str,
                "reference_solution": str(r.get("solution", "")),
            }
        )

    # 2. IFEval tasks: 200 stratified from train_ifeval.jsonl + 20 newly generated disjoint test tasks
    ifeval_train_all = load_ifeval_tasks(data_root / "ifeval" / "train_ifeval.jsonl")
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for row in ifeval_train_all:
        by_cat.setdefault(str(row.get("category", "other")), []).append(row)
    for rows in by_cat.values():
        rng.shuffle(rows)

    selected_if_train: list[dict[str, Any]] = []
    cat_keys = sorted(by_cat.keys())
    while len(selected_if_train) < 200:
        progressed = False
        for ck in cat_keys:
            if by_cat[ck] and len(selected_if_train) < 200:
                selected_if_train.append(by_cat[ck].pop())
                progressed = True
        if not progressed:
            break
    assert len(selected_if_train) == 200
    rng.shuffle(selected_if_train)
    if_effs = _assign_stratified_efforts(len(selected_if_train), zero_ratio=0.85)
    rng.shuffle(if_effs)

    train_ifeval_tasks: list[dict[str, Any]] = []
    for i, (row, eff) in enumerate(zip(selected_if_train, if_effs, strict=True)):
        train_ifeval_tasks.append(
            {
                "task_id": f"fq_train_ifeval_{i:04d}",
                "source_task_id": str(row.get("task_id", "")),
                "domain": "fast_quant",
                "split": "train",
                "kind": "ifeval",
                "category": str(row.get("category", "")),
                "effort": eff,
                "prompt": str(row["prompt"]),
                "constraints": row["constraints"],
            }
        )

    test_ifeval_with_gold = _build_disjoint_test_ifeval_tasks()
    test_ifeval_tasks = [t for t, _ in test_ifeval_with_gold]

    # 3. Code tasks: 100 train + 10 test clean bwrap-verified KodCode tasks
    kodcode_all = json.loads((data_root / "code" / "train" / "kodcode.json").read_text(encoding="utf-8"))
    code_test_prefixes = _load_code_test_prefixes(data_root)
    kc_train_raw, kc_test_raw = await _select_verified_kodcode_tasks(
        kodcode_all,
        train_count=100,
        test_count=10,
        forbidden_prefixes=code_test_prefixes,
        seed=seed + 77,
    )
    code_effs = _assign_stratified_efforts(len(kc_train_raw), zero_ratio=0.85)
    rng.shuffle(code_effs)

    train_code_tasks: list[dict[str, Any]] = []
    for i, (row, eff) in enumerate(zip(kc_train_raw, code_effs, strict=True)):
        train_code_tasks.append(
            {
                "task_id": f"fq_train_code_{i:04d}",
                "domain": "fast_quant",
                "split": "train",
                "kind": "code_fast",
                "source": "kodcode",
                "effort": eff,
                "problem": row["problem"],
                "tests": row["tests"],
                "canonical_solution": row["canonical_solution"],
            }
        )

    test_code_tasks: list[dict[str, Any]] = []
    for i, row in enumerate(kc_test_raw):
        test_code_tasks.append(
            {
                "task_id": f"fq_test_code_{i:04d}",
                "domain": "fast_quant",
                "split": "test",
                "kind": "code_fast",
                "source": "kodcode",
                "effort": 0.0,
                "problem": row["problem"],
                "tests": row["tests"],
                "canonical_solution": row["canonical_solution"],
            }
        )

    train_tasks = train_arith_tasks + train_ifeval_tasks + train_code_tasks
    test_tasks = test_arith_tasks + test_ifeval_tasks + test_code_tasks
    rng.shuffle(train_tasks)
    rng.shuffle(test_tasks)

    assert len(train_tasks) == 600, f"expected 600 train tasks, got {len(train_tasks)}"
    assert len(test_tasks) == 60, f"expected 60 test tasks, got {len(test_tasks)}"

    train_path = out / "train_fast_quant.jsonl"
    test_path = out / "test_fast_quant.jsonl"
    with train_path.open("w", encoding="utf-8") as f:
        for t in train_tasks:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")
    with test_path.open("w", encoding="utf-8") as f:
        for t in test_tasks:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")

    return train_tasks, test_tasks, test_ifeval_with_gold


async def verify_fast_quant_datasets_async(
    train_tasks: list[dict[str, Any]],
    test_tasks: list[dict[str, Any]],
    test_ifeval_with_gold: list[tuple[dict[str, Any], str]] | None = None,
    *,
    data_root: Path = DATA_ROOT,
) -> dict[str, Any]:
    """Exhaustively verify FastQuantEnv grading, shaping rewards, bwrap execution, and 0% overlap."""
    env = FastQuantEnv()

    # 1. Verify arith_step quant-resilience reward shaping across ALL arith tasks
    arith_all = [t for t in (train_tasks + test_tasks) if t["kind"] == "arith_step"]
    arith_step_full = 0
    arith_terse_penalized = 0
    arith_wrong_zero = 0
    arith_overlong_shaped = 0
    for t in arith_all:
        ans = t["answer"]
        # (a) Well-reasoned concise step-by-step response -> reward == 1.0, is_correct == True
        step_resp = (
            "Step 1: Compute the first intermediate value: 12 + 8 = 20.\n"
            "Step 2: Apply the final scaling calculation: 20 * 2 = 40.\n"
            f"Therefore, the final answer is \\boxed{{{ans}}}."
        )
        _, r_full, _, i_full = env.step(t, step_resp, 0)
        if r_full == 1.0 and i_full["is_correct"]:
            arith_step_full += 1

        # (b) Ultra-terse mental leap -> reward == 0.65, is_correct == True
        terse_resp = f"\\boxed{{{ans}}}"
        _, r_terse, _, i_terse = env.step(t, terse_resp, 0)
        if abs(r_terse - 0.65) < 1e-6 and i_terse["is_correct"] and i_terse["ultra_terse"]:
            arith_terse_penalized += 1

        # (c) Wrong answer -> reward == 0.0, is_correct == False
        wrong_resp = "Step 1: 1 + 1 = 2.\nStep 2: 2 + 2 = 4.\n\\boxed{999999991}"
        _, r_bad, _, i_bad = env.step(t, wrong_resp, 0)
        if r_bad == 0.0 and not i_bad["is_correct"]:
            arith_wrong_zero += 1

        # (d) Overly verbose (>300 words) correct answer -> reward == 0.85, is_correct == True
        long_resp = (
            "Step 1: 10 + 5 = 15.\nStep 2: 15 * 2 = 30.\n"
            + ("careful verification step detail " * 80)
            + f"\\boxed{{{ans}}}"
        )
        _, r_long, _, i_long = env.step(t, long_resp, 0)
        if abs(r_long - 0.85) < 1e-6 and i_long["is_correct"] and i_long["overlong"]:
            arith_overlong_shaped += 1

    # Also test realistic GSM8K reference solutions on all 30 test arith_step tasks!
    test_gsm_ref_full = 0
    for t in [x for x in test_tasks if x["kind"] == "arith_step"]:
        ref = _clean_gsm8k_step_solution(t.get("reference_solution", ""), t["answer"])
        _, r_ref, _, i_ref = env.step(t, ref, 0)
        if r_ref == 1.0 and i_ref["is_correct"]:
            test_gsm_ref_full += 1

    # 2. Verify all 20 newly generated disjoint test IFEval tasks with synthetic gold & empty reject
    test_ifeval_gold_ok = 0
    test_ifeval_empty_reject = 0
    if test_ifeval_with_gold is not None:
        for t, gold in test_ifeval_with_gold:
            _, r_ok, _, i_ok = env.step(t, gold, 0)
            if r_ok == 1.0 and i_ok["is_correct"]:
                test_ifeval_gold_ok += 1
            _, r_no, _, i_no = env.step(t, "", 0)
            if r_no == 0.0 and not i_no["is_correct"]:
                test_ifeval_empty_reject += 1

    # 3. Verify all 110 code_fast tasks via `FastQuantEnv.step_async` in bwrap (gold passes, broken fails)
    code_all = [t for t in (train_tasks + test_tasks) if t["kind"] == "code_fast"]
    code_gold_res = await asyncio.gather(
        *[
            env.step_async(t, f"```python\n{t['canonical_solution']}\n```", 0)
            for t in code_all
        ]
    )
    code_gold_ok = sum(1 for _, r, _, info in code_gold_res if r == 1.0 and info["is_correct"])

    # Verify negative code fails cleanly on a 15-task sample (all 10 test + 5 train)
    neg_sample = [t for t in test_tasks if t["kind"] == "code_fast"] + code_all[:5]
    code_neg_res = await asyncio.gather(
        *[env.step_async(t, "```python\ndef broken():\n    raise RuntimeError('fail')\n```", 0) for t in neg_sample]
    )
    code_neg_reject = sum(1 for _, r, _, info in code_neg_res if r == 0.0 and not info["is_correct"])

    # 4. Strict 0% overlap audits
    def _task_key(t: dict[str, Any]) -> str:
        return _norm_text_key(t.get("problem") or t.get("prompt") or "")

    tr_keys = {_task_key(t) for t in train_tasks}
    te_keys = {_task_key(t) for t in test_tasks}
    tr_te_overlap = len(tr_keys & te_keys)

    test_gsm8k_all = json.loads((data_root / "test" / "gsm8k.json").read_text(encoding="utf-8"))
    gsm8k_all_keys = {_norm_text_key(r["problem"]) for r in test_gsm8k_all}
    gsm8k_top60_keys = {_norm_text_key(r["problem"]) for r in test_gsm8k_all[:60]}

    te_arith_keys = {_norm_text_key(t["problem"]) for t in test_tasks if t["kind"] == "arith_step"}
    tr_arith_keys = {_norm_text_key(t["problem"]) for t in train_tasks if t["kind"] == "arith_step"}
    overlap_test_vs_gsm8k_all = len(te_arith_keys & gsm8k_all_keys)
    overlap_test_vs_gsm8k_60 = len(te_arith_keys & gsm8k_top60_keys)
    overlap_train_vs_gsm8k_all = len(tr_arith_keys & gsm8k_all_keys)

    ifeval_train_prompts = {
        _norm_text_key(r["prompt"]) for r in load_ifeval_tasks(data_root / "ifeval" / "train_ifeval.jsonl")
    }
    ifeval_test_prompts = {
        _norm_text_key(r["prompt"]) for r in load_ifeval_tasks(data_root / "ifeval" / "test_ifeval.jsonl")
    }
    te_if_prompts = {_norm_text_key(t["prompt"]) for t in test_tasks if t["kind"] == "ifeval"}
    tr_if_prompts = {_norm_text_key(t["prompt"]) for t in train_tasks if t["kind"] == "ifeval"}
    overlap_test_vs_ifeval_test = len(te_if_prompts & ifeval_test_prompts)
    overlap_test_vs_ifeval_train = len(te_if_prompts & ifeval_train_prompts)
    overlap_train_vs_ifeval_test = len(tr_if_prompts & ifeval_test_prompts)

    code_test_prefixes = _load_code_test_prefixes(data_root)
    te_code_prefs = {_norm_text_key(t["problem"])[:160] for t in test_tasks if t["kind"] == "code_fast"}
    tr_code_prefs = {_norm_text_key(t["problem"])[:160] for t in train_tasks if t["kind"] == "code_fast"}
    overlap_code_vs_test_bench = len((te_code_prefs | tr_code_prefs) & code_test_prefixes)

    # Prompt length stats (chars + words)
    def _prompt_stats(ts: list[dict[str, Any]]) -> dict[str, Any]:
        lens = [len(env.initial_messages(t)[0]["content"]) for t in ts]
        return {
            "count": len(ts),
            "kinds": dict(Counter(t["kind"] for t in ts)),
            "efforts": dict(Counter(t["effort"] for t in ts)),
            "domains": dict(Counter(t["domain"] for t in ts)),
            "prompt_chars_min": min(lens),
            "prompt_chars_median": int(statistics.median(lens)),
            "prompt_chars_max": max(lens),
        }

    report = {
        "train": _prompt_stats(train_tasks),
        "test": _prompt_stats(test_tasks),
        "verification": {
            "arith_step_full_1.0": f"{arith_step_full}/{len(arith_all)}",
            "arith_step_terse_0.65": f"{arith_terse_penalized}/{len(arith_all)}",
            "arith_step_overlong_0.85": f"{arith_overlong_shaped}/{len(arith_all)}",
            "arith_step_wrong_0.0": f"{arith_wrong_zero}/{len(arith_all)}",
            "test_gsm8k_reference_1.0": f"{test_gsm_ref_full}/30",
            "test_ifeval_gold_1.0": (
                f"{test_ifeval_gold_ok}/{len(test_ifeval_with_gold)}"
                if test_ifeval_with_gold is not None
                else "n/a"
            ),
            "test_ifeval_empty_0.0": (
                f"{test_ifeval_empty_reject}/{len(test_ifeval_with_gold)}"
                if test_ifeval_with_gold is not None
                else "n/a"
            ),
            "code_fast_bwrap_gold_1.0": f"{code_gold_ok}/{len(code_all)}",
            "code_fast_bwrap_neg_0.0": f"{code_neg_reject}/{len(neg_sample)}",
        },
        "overlap": {
            "train_vs_test": tr_te_overlap,
            "test_vs_gsm8k_test_all": overlap_test_vs_gsm8k_all,
            "test_vs_gsm8k_test_top60": overlap_test_vs_gsm8k_60,
            "train_vs_gsm8k_test_all": overlap_train_vs_gsm8k_all,
            "test_vs_ifeval_test": overlap_test_vs_ifeval_test,
            "test_vs_ifeval_train": overlap_test_vs_ifeval_train,
            "train_vs_ifeval_test": overlap_train_vs_ifeval_test,
            "code_vs_code_test_benchmarks": overlap_code_vs_test_bench,
        },
    }

    assert arith_step_full == len(arith_all)
    assert arith_terse_penalized == len(arith_all)
    assert arith_overlong_shaped == len(arith_all)
    assert arith_wrong_zero == len(arith_all)
    assert code_gold_ok == len(code_all)
    assert code_neg_reject == len(neg_sample)
    if test_ifeval_with_gold is not None:
        assert test_ifeval_gold_ok == len(test_ifeval_with_gold)
        assert test_ifeval_empty_reject == len(test_ifeval_with_gold)
    assert all(v == 0 for v in report["overlap"].values()), f"Overlap detected: {report['overlap']}"
    assert all(t["effort"] == 0.0 for t in test_tasks), "All test_fast_quant tasks must have effort=0.0"
    assert all(t["domain"] == "fast_quant" for t in train_tasks + test_tasks)

    return report


def build_fast_quant_datasets(
    out_dir: str | Path = DEFAULT_OUT_DIR,
    *,
    data_root: Path = DATA_ROOT,
    seed: int = 202605,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    tr, te, _ = asyncio.run(build_fast_quant_datasets_async(out_dir=out_dir, data_root=data_root, seed=seed))
    return tr, te


def main() -> None:
    parser = argparse.ArgumentParser(description="Build & verify Phase 5 Fast-Quant RL datasets")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--seed", type=int, default=202605)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()

    async def _run() -> None:
        if args.verify_only:
            tr = load_fast_quant_tasks(args.out_dir / "train_fast_quant.jsonl")
            te = load_fast_quant_tasks(args.out_dir / "test_fast_quant.jsonl")
            te_if_gold = None
        else:
            tr, te, te_if_gold = await build_fast_quant_datasets_async(
                out_dir=args.out_dir,
                seed=args.seed,
            )
        rep = await verify_fast_quant_datasets_async(tr, te, te_if_gold)
        print(json.dumps(rep, indent=2))

    asyncio.run(_run())


if __name__ == "__main__":
    main()
