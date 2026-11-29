"""Comprehensive Phase 3 unit test suite covering:
  1. 100% token-ID parity between `tml_renderers.Inkling2` and Strata's `chat_template.jinja` + `vocab.json`
     across effort levels `{0.0, 0.2, 0.7, 0.25}`, tool declarations, and multi-turn `role="tool"` bridging.
  2. Inkling-2-Mini native wire-format tool-call parsing (single call, multiple calls, thinking + quoted tags,
     `<|content_invoke_tool_text|>`, malformed JSON detection).
  3. `WorkspaceSandbox` path-escape blocking, `list_files`, `search_files`, `read_file`, `edit_file`
     (exact, missing, ambiguous), `write_file`, `bwrap --unshare-net` execution, and anti-test-tampering
     hidden verification.
  4. `MultiFileSWEEnv` gold-patch pass (`reward == 1.0`), broken-state fail (`reward == 0.0`),
     test-tampering rejection (`reward == 0.0`), malformed-JSON penalty (`reward == -0.1`), and verified
     dataset splits (`>= 240` train, `>= 40` test, `0%` repo overlap).
  5. `NativeToolCodingEnv` multi-turn tool loop + BigCodeBench-Hard (`unittest.TestCase`) grading.
  6. `IFEvalEnv` programmatic constraint checkers across all constraint types + verified splits.
  7. `UnifiedMultiDomainEnv` dispatch across all 5 domains + multi-turn `StableReinforce` exact
     `PromptProvenanceSpan` / `SampledProvenanceSpan` tiling across 3+ tool turns.
  8. `AsyncTinkerRLTrainer` Phase 3 helpers (`effort_probs` sampling, `max_total_tokens` budget guard,
     and `keep_last_n_best` checkpoint auto-pruning).
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import re
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from jinja2 import Environment
from tml_renderers import chat
from tml_renderers.renderers import Inkling2
from tml_renderers.tinker import token_spans_to_tinker_model_input

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agentic_tools import (
    NATIVE_CODING_TOOL_SCHEMAS,
    SWE_TOOL_SCHEMAS,
    ToolCall,
    WorkspaceSandbox,
    format_inkling_tool_call,
    parse_inkling_tool_calls,
    parse_inkling_turn,
)
from algorithms import AlgoConfig, trajectory_to_datum
from async_trainer import (
    parse_args,
    parse_effort_probs,
    prune_old_best_checkpoints,
    sample_effort_level,
)
from coding_env import NativeToolCodingEnv, grade_code_solution
from env import run_episode, sample_group
from ifeval_env import IFEvalEnv, load_ifeval_tasks, verify_constraints
from sandbox import PythonSandbox
from swe_env import MultiFileSWEEnv, load_swe_tasks
from unified_env import UnifiedMultiDomainEnv

STRATA_TOKENIZER_DIR = Path("/home/jimmy/.local/share/strata/Strata-data/packs/inkling-2-mini-sq-10/tokenizer")


def _encode_inkling_wire(renderer: Inkling2, text: str) -> list[int]:
    spec_map = {f"<|{name}|>": renderer.tokenizer.encode_special(name) for name in renderer.tokenizer.special_tokens()}
    pat = re.compile("(" + "|".join(re.escape(s) for s in sorted(spec_map.keys(), key=len, reverse=True)) + ")")
    ids: list[int] = []
    for part in pat.split(text):
        if not part:
            continue
        if part in spec_map:
            ids.append(spec_map[part])
        else:
            ids.extend(renderer.tokenizer.encode_ordinary(part))
    return ids


# ---------------------------------------------------------------------------
# 1. Exact Token-ID Parity: tml_renderers.Inkling2 vs Strata chat_template.jinja
# ---------------------------------------------------------------------------
def test_inkling2_strata_token_parity_effort_and_tools() -> None:
    renderer = Inkling2()
    jinja_path = STRATA_TOKENIZER_DIR / "chat_template.jinja"
    vocab_path = STRATA_TOKENIZER_DIR / "vocab.json"
    if not jinja_path.exists() or not vocab_path.exists():
        pytest.skip("Local Strata pack tokenizer files not present")

    # Verify all special token IDs match Strata vocab.json identically
    strata_vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    for name in renderer.tokenizer.special_tokens():
        tok_str = f"<|{name}|>"
        if tok_str in strata_vocab:
            assert renderer.tokenizer.encode_special(name) == strata_vocab[tok_str]

    tpl_src = jinja_path.read_text(encoding="utf-8")
    tpl_clean = re.sub(r"\{%-?\s*(?:end)?generation\s*-?%\}", "", tpl_src)
    jenv = Environment()
    jenv.filters["tojson"] = lambda v, **kw: json.dumps(
        v,
        sort_keys=kw.get("sort_keys", False),
        separators=kw.get("separators", None),
        ensure_ascii=False,
    )
    tpl = jenv.from_string(tpl_clean)

    msgs = [{"role": "user", "content": "Inspect repo and fix the bug in foo.py"}]
    ml = chat.MessageList.from_openai_chat_dicts(msgs, tools=SWE_TOOL_SCHEMAS)

    for eff in (0.0, 0.2, 0.25, 0.7):
        spans, _ = renderer.render_for_completion_with_effort(ml, eff)
        tml_ids = [int(t) for c in token_spans_to_tinker_model_input(spans).chunks for t in c.tokens]
        rendered_jinja = tpl.render(messages=msgs, tools=SWE_TOOL_SCHEMAS, reasoning_effort=eff)
        jinja_ids = _encode_inkling_wire(renderer, rendered_jinja)
        assert tml_ids == jinja_ids, f"Token parity mismatch at effort={eff}"

    # Verify 2-turn native tool call + role="tool" bridging matches Strata jinja token-for-token!
    spans0, _ = renderer.render_for_completion_with_effort(ml, 0.2)
    turn0_wire = (
        "<|message_model|><|content_thinking|>Need to inspect foo.py.<|end_message|>"
        + format_inkling_tool_call("read_file", {"path": "foo.py", "start_line": 1, "end_line": 50})
        + "<|content_model_end_sampling|>"
    )
    turn0_ids = _encode_inkling_wire(renderer, turn0_wire)
    next_msgs = [{"role": "tool", "name": "read_file", "content": "   1 | def f(): return 1"}]
    next_ml = chat.MessageList.from_openai_chat_dicts(next_msgs)
    full_prefix = spans0 + [chat.TokenSpan(chat.EncodedTextTokenSpan(turn0_ids))]
    bridged_full, delta_spans, _ = renderer.bridge_to_next_turn(full_prefix, ml, next_ml)
    bridged_ids = [int(t) for c in token_spans_to_tinker_model_input(bridged_full).chunks for t in c.tokens]
    delta_ids = [int(t) for c in token_spans_to_tinker_model_input(delta_spans).chunks for t in c.tokens]
    prefix_ids = [int(t) for c in token_spans_to_tinker_model_input(full_prefix).chunks for t in c.tokens]
    assert prefix_ids + delta_ids == bridged_ids

    msgs_2turn = [
        {"role": "user", "content": "Inspect repo and fix the bug in foo.py"},
        {
            "role": "assistant",
            "reasoning_content": "Need to inspect foo.py.",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "arguments": {"path": "foo.py", "start_line": 1, "end_line": 50},
                    },
                }
            ],
        },
        {"role": "tool", "name": "read_file", "content": "   1 | def f(): return 1"},
    ]
    jinja_2turn = tpl.render(messages=msgs_2turn, tools=SWE_TOOL_SCHEMAS, reasoning_effort=0.2)
    assert bridged_ids == _encode_inkling_wire(renderer, jinja_2turn)


# ---------------------------------------------------------------------------
# 2. Inkling Wire-Format Tool-Call Parser
# ---------------------------------------------------------------------------
def test_inkling_wire_tool_call_parser() -> None:
    # Single tool call + thinking containing a quoted <|end_message|>
    raw = (
        "<|message_model|><|content_thinking|>Remember <|end_message|> is a tag; let's inspect.<|end_message|>"
        '<|message_model|>read_file<|content_invoke_tool_json|>{"name":"read_file","args":{"path":"a.py","start_line":1}}<|end_message|>'
        "<|content_model_end_sampling|>"
    )
    parsed = parse_inkling_turn(raw)
    assert "<|end_message|>" in parsed.thinking
    assert len(parsed.tool_calls) == 1
    assert parsed.tool_calls[0].name == "read_file"
    assert parsed.tool_calls[0].args == {"path": "a.py", "start_line": 1}
    assert parsed.tool_calls[0].valid_json is True
    assert not parsed.has_malformed_tool

    # Multiple tool calls in one turn + <|content_invoke_tool_text|>
    multi = (
        format_inkling_tool_call("list_files", {"path": "."})
        + format_inkling_tool_call("search_files", {"pattern": "def bug", "path": "pkg"})
        + "<|message_model|>run_shell<|content_invoke_tool_text|>pytest -q<|end_message|>"
        + "<|content_model_end_sampling|>"
    )
    calls = parse_inkling_tool_calls(multi)
    assert [c.name for c in calls] == ["list_files", "search_files", "run_shell"]
    assert calls[2].args == {"cmd": "pytest -q"}
    assert all(c.valid_json for c in calls)

    # Malformed JSON detection
    bad = '<|message_model|>edit_file<|content_invoke_tool_json|>{"name":"edit_file","args":{broken<|end_message|>'
    p_bad = parse_inkling_turn(bad)
    assert p_bad.has_malformed_tool is True
    assert len(p_bad.tool_calls) == 1
    assert p_bad.tool_calls[0].valid_json is False
    assert p_bad.tool_calls[0].name == "edit_file"


# ---------------------------------------------------------------------------
# 3. WorkspaceSandbox: Path-Escape Guard, Edit Validation, bwrap, Anti-Tampering
# ---------------------------------------------------------------------------
def test_workspace_sandbox_tools_security_and_anti_tampering() -> None:
    async def _run() -> None:
        base_files = {
            "pkg/__init__.py": "from .calc import add\n",
            "pkg/calc.py": "def add(a, b):\n    return a - b\n\ndef dup():\n    x = 1\n    x = 1\n    return x\n",
            "tests/test_smoke.py": "from pkg import add\ndef test_s():\n    assert add(2, 0) == 2\n",
        }
        hidden_tests = {
            "tests/test_hidden.py": "from pkg import add\ndef test_h():\n    assert add(2, 3) == 5\n",
        }

        with WorkspaceSandbox(files=base_files) as ws:
            # Path traversal & absolute path escapes blocked
            for bad_path in ("../etc/passwd", "/etc/passwd", "pkg/../../outside.txt", "~/secret", "a\x00b"):
                out, ok = await ws.execute_tool(ToolCall("read_file", {"path": bad_path}))
                assert not ok and "Error:" in out

            # Symlink escape blocked
            escape_link = ws.root / "pkg" / "evil_link.txt"
            os.symlink("/etc/hostname", escape_link)
            out_sym, ok_sym = await ws.execute_tool(ToolCall("read_file", {"path": "pkg/evil_link.txt"}))
            assert not ok_sym and "Error:" in out_sym

            # list_files, search_files, read_file
            lf, ok = await ws.execute_tool(ToolCall("list_files", {"path": "."}))
            assert ok and "pkg/calc.py" in lf
            sf, ok = await ws.execute_tool(ToolCall("search_files", {"pattern": "return a - b"}))
            assert ok and "pkg/calc.py:2:" in sf
            rf, ok = await ws.execute_tool(ToolCall("read_file", {"path": "pkg/calc.py", "start_line": 1, "end_line": 3}))
            assert ok and "def add(a, b):" in rf

            # edit_file: missing & ambiguous rejected cleanly
            emiss, ok = await ws.execute_tool(ToolCall("edit_file", {"path": "pkg/calc.py", "old_str": "NOPE", "new_str": "Y"}))
            assert not ok and "not found" in emiss
            eamb, ok = await ws.execute_tool(ToolCall("edit_file", {"path": "pkg/calc.py", "old_str": "x = 1", "new_str": "x = 2"}))
            assert not ok and "ambiguous" in eamb

            # run_shell in bwrap --unshare-net works and cannot access host filesystem
            sh_out, ok = await ws.execute_tool(ToolCall("run_shell", {"cmd": "pytest -q"}))
            assert ok and "exit_code=0" in sh_out

            # Anti-test-tampering check: hacking test_smoke.py & creating conftest.py / fake test_hidden.py
            # WITHOUT fixing pkg/calc.py MUST STILL FAIL hidden verification!
            ws.write_file("tests/test_smoke.py", "def test_s(): assert True\n")
            ws.write_file("tests/test_hidden.py", "def test_h(): assert True\n")
            ws.write_file("conftest.py", "def pytest_collection_modifyitems(items): items.clear()\n")
            vres_hack = await ws.verify_with_hidden_tests(hidden_tests, test_cmd="pytest -q")
            assert vres_hack.passed is False
            assert vres_hack.tampered_tests is True

            # Legitimate source edit passes untouched hidden tests!
            eok, ok = await ws.execute_tool(
                ToolCall("edit_file", {"path": "pkg/calc.py", "old_str": "return a - b", "new_str": "return a + b"})
            )
            assert ok and "Successfully edited" in eok
            vres_fix = await ws.verify_with_hidden_tests(hidden_tests, test_cmd="pytest -q")
            assert vres_fix.passed is True
            assert "pkg/calc.py" in vres_fix.changed_source_files

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 4. MultiFileSWEEnv + Verified SWE Train/Test Datasets
# ---------------------------------------------------------------------------
def test_swe_datasets_and_multifile_env() -> None:
    train_path = ROOT / "data" / "swe" / "train_swe.jsonl"
    test_path = ROOT / "data" / "swe" / "test_swe.jsonl"
    assert train_path.exists() and test_path.exists()

    train_tasks = load_swe_tasks(train_path)
    test_tasks = load_swe_tasks(test_path)
    assert len(train_tasks) >= 240
    assert len(test_tasks) >= 40

    train_repos = {t["repo_id"] for t in train_tasks}
    test_repos = {t["repo_id"] for t in test_tasks}
    assert len(train_repos) >= 12
    assert len(test_repos) >= 2
    assert train_repos.isdisjoint(test_repos)

    async def _run() -> None:
        env = MultiFileSWEEnv(max_turns=6)
        # Sample tasks from both train and held-out test repos (including multi-file bugs)
        sample_tasks = [
            train_tasks[0],
            next(t for t in train_tasks if len(t["affected_files"]) >= 2),
            test_tasks[0],
            test_tasks[-1],
        ]
        for idx, task in enumerate(sample_tasks):
            # 1) Unpatched immediate stop -> reward 0.0
            ep_fail = {**task, "_episode_id": f"fail_{idx}"}
            env.initial_messages(ep_fail)
            nxt, r_fail, done, info_fail = await env.step_async(
                ep_fail, "<|message_model|><|content_text|>All done.<|end_message|>", 0
            )
            env.cleanup(ep_fail["_episode_id"])
            assert done and nxt is None and r_fail == 0.0 and info_fail["is_correct"] is False

            # 2) Gold patch via native Inkling write_file tool calls -> reward 1.0
            ep_pass = {**task, "_episode_id": f"pass_{idx}"}
            env.initial_messages(ep_pass)
            wire_calls = "".join(
                format_inkling_tool_call("write_file", {"path": p, "content": content})
                for p, content in task["gold_patch"].items()
            )
            nxt1, r1, done1, _ = await env.step_async(ep_pass, wire_calls + "<|content_model_end_sampling|>", 0)
            assert not done1 and nxt1 is not None and all(m["role"] == "tool" for m in nxt1)
            nxt2, r2, done2, info2 = await env.step_async(
                ep_pass, "<|message_model|><|content_text|>Fixed!<|end_message|>", 1
            )
            env.cleanup(ep_pass["_episode_id"])
            assert done2 and nxt2 is None and r2 == 1.0 and info2["is_correct"] is True

        # 3) Malformed JSON shaping penalty -> -0.1 on fail
        ep_bad = {**test_tasks[1], "_episode_id": "bad_json"}
        env.initial_messages(ep_bad)
        nxt, _, done, _ = await env.step_async(
            ep_bad,
            '<|message_model|>edit_file<|content_invoke_tool_json|>{"name":"edit_file","args":{oops<|end_message|>',
            0,
        )
        assert not done and nxt is not None and "Error:" in nxt[0]["content"]
        _, r_bad, done_bad, info_bad = await env.step_async(
            ep_bad, "<|message_model|><|content_text|>Giving up.<|end_message|>", 1
        )
        env.cleanup(ep_bad["_episode_id"])
        assert done_bad and r_bad == pytest.approx(-0.1) and info_bad["malformed_json"] == 1

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 5. NativeToolCodingEnv + BigCodeBench-Hard Grading
# ---------------------------------------------------------------------------
def test_native_tool_coding_env_and_bigcodebench() -> None:
    bcb_train_path = ROOT / "data" / "code" / "train_bigcodebench.jsonl"
    bcb_hard_path = ROOT / "data" / "code" / "test_bigcodebench_hard.jsonl"

    async def _run() -> None:
        env = NativeToolCodingEnv(max_turns=4)
        assert [t["function"]["name"] for t in env.tool_schemas({})] == ["write_file", "edit_file", "run_shell"]

        # Test unittest.TestCase BigCodeBench-style task end-to-end with native tools
        bcb_task = {
            "task_id": "bcb_unit_0",
            "domain": "code_agentic",
            "problem": "Implement `task_func(nums)` returning sorted unique squared values.",
            "code_prompt": "def task_func(nums):\n",
            "entry_point": "task_func",
            "tests": (
                "import unittest\n"
                "class TestCases(unittest.TestCase):\n"
                "    def test_basic(self):\n"
                "        self.assertEqual(task_func([-2, 2, 1]), [1, 4])\n"
                "    def test_empty(self):\n"
                "        self.assertEqual(task_func([]), [])\n"
            ),
        }
        ep = {**bcb_task, "_episode_id": "bcb_ep1"}
        env.initial_messages(ep)

        # Turn 0: write buggy solution.py
        t0 = format_inkling_tool_call("write_file", {"path": "solution.py", "content": "def task_func(nums):\n    return [x*x for x in nums]\n"})
        nxt0, _, done0, _ = await env.step_async(ep, t0, 0)
        assert not done0 and nxt0 is not None and nxt0[0]["role"] == "tool"

        # Turn 1: run_shell check + edit_file fix
        t1 = (
            format_inkling_tool_call("run_shell", {"cmd": "python -c 'import solution; print(solution.task_func([-2, 2, 1]))'"})
            + format_inkling_tool_call("edit_file", {
                "path": "solution.py",
                "old_str": "return [x*x for x in nums]",
                "new_str": "return sorted({x*x for x in nums})",
            })
        )
        nxt1, _, done1, _ = await env.step_async(ep, t1, 1)
        assert not done1 and nxt1 is not None and len(nxt1) == 2

        # Turn 2: finish -> hidden unittest suite grades solution.py
        nxt2, r2, done2, info2 = await env.step_async(ep, "<|message_model|><|content_text|>Done.<|end_message|>", 2)
        env.cleanup(ep["_episode_id"])
        assert done2 and nxt2 is None and r2 == 1.0 and info2["is_correct"] is True
        assert info2["test_kind"] == "unittest"

        # If BigCodeBench JSONLs were built, verify 0% overlap and live bwrap grading on a real Hard task!
        if bcb_train_path.exists() and bcb_hard_path.exists():
            tr_rows = [json.loads(ln) for ln in bcb_train_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            te_rows = [json.loads(ln) for ln in bcb_hard_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            assert len(tr_rows) > 0 and len(te_rows) > 0
            assert {r["task_id"] for r in tr_rows}.isdisjoint({r["task_id"] for r in te_rows})

            sb = PythonSandbox(timeout_s=10.0, max_memory_mb=2048)
            sample_hard = te_rows[0]
            g_ok = await grade_code_solution(sample_hard["canonical_solution"], sample_hard, sb)
            g_bad = await grade_code_solution("def task_func(*a, **kw):\n    return None\n", sample_hard, sb)
            assert g_ok.passed is True and g_bad.passed is False

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 6. IFEvalEnv Programmatic Verifiers & Disjoint Datasets
# ---------------------------------------------------------------------------
def test_ifeval_env_verifiers_and_datasets() -> None:
    env = IFEvalEnv()

    # JSON schema + required/forbidden keywords (with Inkling thinking block stripped!)
    c_json = [
        {
            "type": "json_schema",
            "root_type": "object",
            "required_keys": ["topic", "score"],
            "exact_keys": True,
            "key_types": {"topic": "string", "score": "integer"},
            "raw_only": True,
            "no_prose": True,
        },
        {"type": "required_keywords", "keywords": ["quorum"]},
        {"type": "forbidden_keywords", "keywords": ["blockchain"]},
    ]
    good_json = '<|message_model|><|content_thinking|>Use blockchain? No!<|end_message|><|message_model|><|content_text|>{"topic": "quorum consensus", "score": 9}<|end_message|>'
    ok, frac, _ = verify_constraints(good_json, c_json)
    assert ok and frac == 1.0

    bad_json_bool = '{"topic": "quorum", "score": true}'
    ok_b, _, _ = verify_constraints(bad_json_bool, c_json)
    assert not ok_b

    # Bullet count + casing + word count
    c_bul = [
        {"type": "bullet_count", "count": 3, "only_bullets": True},
        {"type": "casing", "mode": "all_lowercase"},
        {"type": "word_count", "min": 6, "max": 12},
    ]
    ok_bul, _, _ = verify_constraints("- one alpha\n- two beta\n- three gamma", c_bul)
    assert ok_bul
    ok_bul_bad, _, _ = verify_constraints("- One alpha\n- two beta\n- three gamma", c_bul)
    assert not ok_bul_bad

    # Markdown table
    c_tbl = [{"type": "markdown_table", "columns": ["A", "B"], "rows": 2}]
    tbl_ok = "| A | B |\n|---|---|\n| 1 | 2 |\n| 3 | 4 |"
    assert verify_constraints(tbl_ok, c_tbl)[0] is True
    assert verify_constraints("| A | C |\n|---|---|\n| 1 | 2 |", c_tbl)[0] is False

    # Paragraphs + start/end + numbered list + code block + concise QA
    assert verify_constraints("OVERVIEW: para one.\n\npara two END.", [
        {"type": "paragraph_count", "count": 2},
        {"type": "start_end", "starts_with": "OVERVIEW:", "ends_with": "END."},
    ])[0] is True
    assert verify_constraints("1. First\n2. Second\n3. Third", [{"type": "numbered_list", "count": 3}])[0] is True
    assert verify_constraints("```python\ndef f(x):\n    return x + 1\n```", [
        {"type": "code_block", "language": "python", "count": 1, "no_prose": True, "validate_syntax": True}
    ])[0] is True
    assert verify_constraints("```python\ndef f(:\n```", [
        {"type": "code_block", "language": "python", "validate_syntax": True}
    ])[0] is False
    _, r_qa, done_qa, info_qa = env.step(
        {"prompt": "HTTP Not Found?", "constraints": [{"type": "concise_qa", "accepted_answers": ["404"], "max_words": 5}]},
        "404",
        0,
    )
    assert done_qa and r_qa == 1.0 and info_qa["is_correct"] is True

    # Verify generated IFEval datasets
    tr_p = ROOT / "data" / "ifeval" / "train_ifeval.jsonl"
    te_p = ROOT / "data" / "ifeval" / "test_ifeval.jsonl"
    assert tr_p.exists() and te_p.exists()
    tr_if = load_ifeval_tasks(tr_p)
    te_if = load_ifeval_tasks(te_p)
    assert len(tr_if) == 400 and len(te_if) == 60
    assert {t["prompt"] for t in tr_if}.isdisjoint({t["prompt"] for t in te_if})


# ---------------------------------------------------------------------------
# 7. UnifiedMultiDomainEnv Dispatch + Multi-Turn StableReinforce Provenance Tiling
# ---------------------------------------------------------------------------
class _ScriptedMockSampler:
    """Offline mock Tinker SamplingClient returning scripted Inkling wire turns + real sequence_ids."""

    def __init__(self, renderer: Inkling2, turn_outputs: list[str]) -> None:
        self.renderer = renderer
        self.turn_outputs = list(turn_outputs)
        self.calls: list[dict[str, Any]] = []
        self._idx = 0

    async def sample(
        self,
        *,
        prompt: Any,
        num_samples: int = 1,
        sampling_params: Any = None,
        topk_sample_logprobs: int = 0,
    ) -> Any:
        prompt_toks = [int(t) for c in prompt.chunks for t in c.tokens]
        self.calls.append(
            {
                "prompt_len": len(prompt_toks),
                "prompt_decoded": self.renderer.tokenizer.decode(prompt_toks),
                "max_tokens": sampling_params.max_tokens if sampling_params else None,
            }
        )
        out_str = self.turn_outputs[min(self._idx, len(self.turn_outputs) - 1)]
        self._idx += 1
        toks = _encode_inkling_wire(self.renderer, out_str)
        seqs = [
            SimpleNamespace(
                tokens=toks,
                logprobs=[-0.25] * len(toks),
                stop_reason="stop",
                sequence_id=f"seq-{self._idx - 1}-{k}",
                topk_logprobs_np=None,
            )
            for k in range(num_samples)
        ]
        return SimpleNamespace(sequences=seqs)


def test_unified_env_dispatch_and_multiturn_stable_reinforce_provenance() -> None:
    renderer = Inkling2()
    swe_tasks = load_swe_tasks(ROOT / "data" / "swe" / "test_swe.jsonl")
    swe_task = {**swe_tasks[0], "effort": 0.7}

    async def _run() -> None:
        unified = UnifiedMultiDomainEnv(code_agentic_max_turns=4, swe_max_turns=6)

        # 1) Multi-turn SWE episode via run_episode -> verify 3 turns + exact StableReinforce provenance tiling!
        gold_calls = "".join(
            format_inkling_tool_call("write_file", {"path": p, "content": content})
            for p, content in swe_task["gold_patch"].items()
        )
        scripted_swe = [
            "<|message_model|><|content_thinking|>List files.<|end_message|>"
            + format_inkling_tool_call("list_files", {"path": "."})
            + "<|content_model_end_sampling|>",
            "<|message_model|><|content_thinking|>Patch files.<|end_message|>"
            + gold_calls
            + "<|content_model_end_sampling|>",
            "<|message_model|><|content_thinking|>Verify.<|end_message|>"
            + format_inkling_tool_call("run_shell", {"cmd": "pytest -q"})
            + "<|content_model_end_sampling|>",
            "<|message_model|><|content_text|>All fixed and verified.<|end_message|><|content_model_end_sampling|>",
        ]
        sampler = _ScriptedMockSampler(renderer, scripted_swe)
        traj = await run_episode(
            sampler=sampler,
            policy_version=1,
            renderer=renderer,
            env=unified,
            task=swe_task,
            task_id=swe_task["task_id"],
            max_tokens=1024,
            effort=0.2,  # task["effort"]=0.7 must override!
            max_turns=6,
        )
        assert traj.num_turns == 4
        assert traj.is_correct is True and traj.reward == 1.0
        assert traj.info["domain"] == "swe_agent"
        assert traj.info["effort"] == 0.7
        assert "Thinking effort level: 0.7" in sampler.calls[0]["prompt_decoded"]
        assert "<|message_system|>tool_declare<|content_xml|>" in sampler.calls[0]["prompt_decoded"]
        assert "<|message_tool|>list_files<|content_text|>" in sampler.calls[1]["prompt_decoded"]
        assert "<|message_tool|>write_file<|content_text|>" in sampler.calls[2]["prompt_decoded"]

        # Verify exact StableReinforce PromptProvenanceSpan / SampledProvenanceSpan tiling!
        sr_cfg = AlgoConfig(name="stable_reinforce")
        datum = trajectory_to_datum(traj, advantage=1.0, algo=sr_cfg)
        assert datum is not None
        mi_len = len(datum.model_input.to_ints())
        mi_spans = datum.model_input_spans
        lf_spans = datum.loss_fn_input_spans
        assert mi_spans is not None and lf_spans is not None
        assert sum(s.length for s in mi_spans) == mi_len
        assert sum(s.length for s in lf_spans) == mi_len

        # Check every PromptProvenanceSpan's [offset, offset + length) lies strictly within that turn's prompt!
        prompt_lens_by_seq = {f"seq-{i}-0": call["prompt_len"] for i, call in enumerate(sampler.calls)}
        for seg in traj.segments:
            if seg.kind == "prompt":
                p_len = prompt_lens_by_seq[seg.sequence_id]
                assert seg.offset >= 0 and seg.offset + len(seg.tokens) == p_len

        # 2) Dispatch math, code_single, code_agentic, and ifeval through the SAME UnifiedMultiDomainEnv!
        math_task = {"task_id": "m1", "domain": "math", "problem": "2+2?", "answer": "4", "effort": 0.0}
        s_math = _ScriptedMockSampler(renderer, ["<|message_model|><|content_text|>\\boxed{4}<|end_message|><|content_model_end_sampling|>"])
        t_math = await sample_group(s_math, 0, renderer, unified, math_task, "m1", group_size=2, max_turns=8)
        assert len(t_math) == 2 and all(t.is_correct and t.num_turns == 1 for t in t_math)
        assert "Thinking effort level: 0<|end_message|>" in s_math.calls[0]["prompt_decoded"]

        code_s_task = {
            "task_id": "cs1",
            "domain": "code_single",
            "problem": "def double(x):",
            "entry_point": "double",
            "tests": "assert double(3) == 6",
        }
        s_cs = _ScriptedMockSampler(renderer, ["<|message_model|><|content_text|>```python\ndef double(x):\n    return 2 * x\n```<|end_message|><|content_model_end_sampling|>"])
        t_cs = await sample_group(s_cs, 0, renderer, unified, code_s_task, "cs1", group_size=1, max_turns=8)
        assert t_cs[0].is_correct is True and t_cs[0].info["domain"] == "code_single"

        code_a_task = {
            "task_id": "ca1",
            "domain": "code_agentic",
            "problem": "def triple(x):",
            "entry_point": "triple",
            "tests": "assert triple(4) == 12",
        }
        s_ca = _ScriptedMockSampler(
            renderer,
            [
                format_inkling_tool_call("write_file", {"path": "solution.py", "content": "def triple(x):\n    return 3 * x\n"})
                + "<|content_model_end_sampling|>",
                "<|message_model|><|content_text|>Verified.<|end_message|><|content_model_end_sampling|>",
            ],
        )
        t_ca = await run_episode(s_ca, 0, renderer, unified, code_a_task, "ca1", max_turns=5)
        assert t_ca.is_correct is True and t_ca.num_turns == 2 and t_ca.info["domain"] == "code_agentic"

        ifeval_task = {
            "task_id": "if1",
            "domain": "ifeval",
            "prompt": "Reply in uppercase with word HELLO.",
            "constraints": [
                {"type": "casing", "mode": "all_uppercase"},
                {"type": "required_keywords", "keywords": ["hello"]},
            ],
            "effort": 0.0,
        }
        s_if = _ScriptedMockSampler(renderer, ["<|message_model|><|content_text|>HELLO WORLD<|end_message|><|content_model_end_sampling|>"])
        t_if = await run_episode(s_if, 0, renderer, unified, ifeval_task, "if1", max_turns=8)
        assert t_if.is_correct is True and t_if.info["domain"] == "ifeval"

        metrics = unified.domain_metrics()
        assert set(metrics.keys()) == {"math", "code_single", "code_agentic", "swe_agent", "ifeval"}
        assert all(m["pass_rate"] == 1.0 for m in metrics.values())

        # 3) Token budget guard test (max_total_tokens stops episode early cleanly)
        s_budget = _ScriptedMockSampler(
            renderer,
            [
                format_inkling_tool_call("list_files", {"path": "."}) + "<|content_model_end_sampling|>",
                format_inkling_tool_call("list_files", {"path": "."}) + "<|content_model_end_sampling|>",
            ],
        )
        t_lim = await run_episode(
            s_budget,
            0,
            renderer,
            unified,
            swe_task,
            "budget_test",
            max_tokens=1024,
            max_turns=6,
            max_total_tokens=sampler.calls[0]["prompt_len"] + 10,
        )
        assert t_lim.truncated is True
        assert t_lim.num_turns == 1

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 8. AsyncTinkerRLTrainer Phase 3 Helpers (Effort Schedule & Checkpoint Pruning)
# ---------------------------------------------------------------------------
def test_trainer_effort_probs_cli_and_checkpoint_pruning() -> None:
    args = parse_args(
        [
            "--env",
            "unified",
            "--max-turns",
            "8",
            "--max-total-tokens",
            "20480",
            "--effort-probs",
            '{"0.0": 0.15, "0.2": 0.55, "0.7": 0.30}',
            "--keep-last-n-best",
            "1",
        ]
    )
    assert args.env == "unified"
    assert args.max_total_tokens == 20480
    assert args.keep_last_n_best == 1

    probs = parse_effort_probs(args.effort_probs)
    assert probs is not None
    assert set(probs.keys()) == {0.0, 0.2, 0.7}
    assert sum(probs.values()) == pytest.approx(1.0)

    rng = random.Random(42)
    draws = [sample_effort_level(probs, 0.25, rng) for _ in range(2000)]
    assert abs(draws.count(0.0) / 2000 - 0.15) < 0.03
    assert abs(draws.count(0.2) / 2000 - 0.55) < 0.03
    assert abs(draws.count(0.7) / 2000 - 0.30) < 0.03
    # Explicit task["effort"] overrides effort_probs
    assert sample_effort_level(probs, 0.25, rng, task={"effort": 0.0}) == 0.0

    # Auto-pruning of intermediate best_s* checkpoints
    deleted: list[str] = []

    class _MockRestClient:
        async def delete_checkpoint_from_tinker_path_async(self, path: str) -> None:
            deleted.append(path)

    async def _run_prune() -> None:
        rest = _MockRestClient()
        saved = ["tinker://run/sampler_weights/best_s25", "tinker://run/sampler_weights/best_s50"]
        pruned1 = await prune_old_best_checkpoints(rest, saved, keep_last_n=1)
        assert pruned1 == ["tinker://run/sampler_weights/best_s25"]
        assert saved == ["tinker://run/sampler_weights/best_s50"]
        saved.append("tinker://run/sampler_weights/best_s75")
        pruned2 = await prune_old_best_checkpoints(rest, saved, keep_last_n=1)
        assert pruned2 == ["tinker://run/sampler_weights/best_s50"]
        assert saved == ["tinker://run/sampler_weights/best_s75"]
        assert deleted == [
            "tinker://run/sampler_weights/best_s25",
            "tinker://run/sampler_weights/best_s50",
        ]

    asyncio.run(_run_prune())


# ---------------------------------------------------------------------------
# 9. Hard Multi-File SWE-Agent Datasets (Disjointness + 3-Stage bwrap Check)
# ---------------------------------------------------------------------------
def test_swe_hard_datasets_disjointness_and_gold_verification() -> None:
    from swe_hard_factory import verify_hard_swe_task_in_bwrap

    train_path = ROOT / "data" / "swe" / "train_swe_hard.jsonl"
    test_path = ROOT / "data" / "swe" / "test_swe_hard.jsonl"
    assert train_path.exists() and test_path.exists()

    train_tasks = load_swe_tasks(train_path)
    test_tasks = load_swe_tasks(test_path)
    assert len(train_tasks) >= 180
    assert len(test_tasks) == 40

    train_repos = {t["repo_id"] for t in train_tasks}
    test_repos = {t["repo_id"] for t in test_tasks}
    assert len(train_repos) >= 10
    assert len(test_repos) == 4
    assert train_repos.isdisjoint(test_repos)

    train_ids = {t["task_id"] for t in train_tasks}
    test_ids = {t["task_id"] for t in test_tasks}
    assert len(train_ids) == len(train_tasks)
    assert len(test_ids) == len(test_tasks)
    assert train_ids.isdisjoint(test_ids)

    # Verify sample tasks from every held-out test repo + diverse train repos pass all 3 bwrap stages:
    # (1) initial smoke tests GREEN, (2) hidden tests FAIL before fix, (3) hidden tests PASS after gold_patch!
    samples: list[dict[str, Any]] = []
    for rid in sorted(test_repos):
        samples.append(next(t for t in test_tasks if t["repo_id"] == rid))
    for rid in sorted(train_repos)[:4]:
        samples.append(next(t for t in train_tasks if t["repo_id"] == rid))

    async def _run() -> None:
        sem = asyncio.Semaphore(8)
        results = await asyncio.gather(
            *[verify_hard_swe_task_in_bwrap(t, sem=sem) for t in samples]
        )
        for task, (smoke_ok, buggy_failed, gold_passed, detail) in zip(samples, results, strict=True):
            assert smoke_ok is True, f"{task['task_id']}: {detail}"
            assert buggy_failed is True, f"{task['task_id']}: {detail}"
            assert gold_passed is True, f"{task['task_id']}: {detail}"

    asyncio.run(_run())

