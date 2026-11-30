"""Unit tests for Phase 5 environments, effort-conditional length bonus, configs, and Strata soup/SQ-11-HQ."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path("/home/jimmy/Documents/Github/tinker-math-rl")
sys.path.insert(0, str(REPO_ROOT / "src"))

from async_trainer import AsyncTinkerRLTrainer, apply_length_efficiency_bonus, parse_args
from env import Trajectory
from export_strata_sq10 import _resolve_preset_codes, _ties_merge, parse_lora_soup_spec
from fast_quant_env import FastQuantEnv, load_fast_quant_tasks
from long_context_env import LongContextEnv, load_long_context_tasks
from pi_terminal_env import PI_TOOL_SCHEMAS, PiTerminalEnv, load_pi_terminal_tasks
from real_swe_env import load_real_swe_tasks
from research_data_env import RESEARCH_DATA_TOOL_SCHEMAS, ResearchDataEnv, load_research_data_tasks
from unified_env import CANONICAL_DOMAINS, UnifiedMultiDomainEnv


def test_effort_conditional_length_bonus() -> None:
    def _mk() -> list[Trajectory]:
        return [
            Trajectory("t1", 0, [], reward=1.0, is_correct=True, num_turns=1, total_sampled_tokens=200, truncated=False),
            Trajectory("t1", 0, [], reward=1.0, is_correct=True, num_turns=1, total_sampled_tokens=4000, truncated=False),
            Trajectory("t1", 0, [], reward=0.0, is_correct=False, num_turns=1, total_sampled_tokens=1000, truncated=False),
        ]

    # Gated OFF at effort=0.0 when min_effort=0.01
    t0 = _mk()
    applied0 = apply_length_efficiency_bonus(t0, length_bonus=0.05, min_effort=0.01, episode_effort=0.0, budget=16384)
    assert applied0 is False
    assert [t.reward for t in t0] == [1.0, 1.0, 0.0]

    # Active at effort=0.2 when min_effort=0.01
    t2 = _mk()
    applied2 = apply_length_efficiency_bonus(t2, length_bonus=0.05, min_effort=0.01, episode_effort=0.2, budget=16384)
    assert applied2 is True
    assert t2[0].reward > t2[1].reward > 1.0
    assert t2[2].reward == 0.0

    # Backwards-compat: min_effort=0.0 still applies at effort=0.0
    tb = _mk()
    assert apply_length_efficiency_bonus(tb, length_bonus=0.05, min_effort=0.0, episode_effort=0.0, budget=16384) is True


def test_phase5_yaml_configs_parse_and_init() -> None:
    cfg_paths = [
        REPO_ROOT / "configs/phase5_v5_apex_agent.yaml",
        REPO_ROOT / "configs/phase5_pi_terminal_agent.yaml",
        REPO_ROOT / "configs/phase5_research_data_agent.yaml",
        REPO_ROOT / "configs/phase5_fast_quant_closure.yaml",
    ]
    for cp in cfg_paths:
        assert cp.is_file(), f"Missing config: {cp}"
        args = parse_args(["--config", str(cp)])
        assert args.base_model == "thinkingmachines/Inkling-2-Mini:peft:65536:free"
        assert args.keep_last_n_best == 1
        assert args.length_bonus_min_effort >= 0.01
        trainer = AsyncTinkerRLTrainer(args)
        assert len(trainer.curriculum.tasks) > 0


def test_phase5_zero_overlap_all_datasets() -> None:
    # 1. Real SWE v5 train vs Phase 4 test & Phase 5 hard test
    tr_rs = load_real_swe_tasks(REPO_ROOT / "data/swe/train_real_swe_v5.jsonl")
    te_p4 = load_real_swe_tasks(REPO_ROOT / "data/swe/test_real_swe.jsonl")
    te_p5 = load_real_swe_tasks(REPO_ROOT / "data/swe/test_real_swe_v5_hard.jsonl")
    assert len(tr_rs) >= 500
    assert len(te_p5) >= 24
    assert {t["repo"] for t in tr_rs}.isdisjoint({t["repo"] for t in te_p4})
    assert {t["repo"] for t in tr_rs}.isdisjoint({t["repo"] for t in te_p5})
    assert {t["repo"] for t in te_p4}.isdisjoint({t["repo"] for t in te_p5})

    # 2. Long-Context
    tr_lc = load_long_context_tasks(REPO_ROOT / "data/long_context/train_long_context.jsonl")
    te_lc = load_long_context_tasks(REPO_ROOT / "data/long_context/test_long_context.jsonl")
    assert len(tr_lc) == 300 and len(te_lc) == 48
    assert {t["task_id"] for t in tr_lc}.isdisjoint({t["task_id"] for t in te_lc})

    # 3. Fast-Quant
    tr_fq = load_fast_quant_tasks(REPO_ROOT / "data/fast_quant/train_fast_quant.jsonl")
    te_fq = load_fast_quant_tasks(REPO_ROOT / "data/fast_quant/test_fast_quant.jsonl")
    assert len(tr_fq) == 600 and len(te_fq) == 60
    assert {t["task_id"] for t in tr_fq}.isdisjoint({t["task_id"] for t in te_fq})

    # 4. Pi Terminal
    tr_pi = load_pi_terminal_tasks(REPO_ROOT / "data/pi_agent/train_pi_terminal.jsonl")
    te_pi = load_pi_terminal_tasks(REPO_ROOT / "data/pi_agent/test_pi_terminal.jsonl")
    assert len(tr_pi) == 380 and len(te_pi) == 48
    assert {t["task_id"] for t in tr_pi}.isdisjoint({t["task_id"] for t in te_pi})

    # 5. Research Data
    tr_rd = load_research_data_tasks(REPO_ROOT / "data/research_data/train_research_data.jsonl")
    te_rd = load_research_data_tasks(REPO_ROOT / "data/research_data/test_research_data.jsonl")
    assert len(tr_rd) == 360 and len(te_rd) == 48
    assert {t["task_id"] for t in tr_rd}.isdisjoint({t["task_id"] for t in te_rd})


def test_long_context_and_fast_quant_grading() -> None:
    lc_env = LongContextEnv()
    te_lc = load_long_context_tasks(REPO_ROOT / "data/long_context/test_long_context.jsonl")
    t0 = te_lc[0]
    _, r_ok, done, info = lc_env.step(t0, json.dumps(t0["expected"]), 0)
    assert done and r_ok == 1.0 and info["is_correct"] is True
    _, r_bad, _, info_bad = lc_env.step(t0, "{}", 0)
    assert r_bad == 0.0 and info_bad["is_correct"] is False

    fq_env = FastQuantEnv()
    arith_task = next(t for t in load_fast_quant_tasks(REPO_ROOT / "data/fast_quant/test_fast_quant.jsonl") if t["kind"] == "arith_step")
    gold = arith_task["answer"]
    # Ultra-terse mental jump -> 0.65 reward
    _, r_terse, _, i_terse = fq_env.step(arith_task, f"\\boxed{{{gold}}}", 0)
    assert i_terse["is_correct"] is True and r_terse == pytest.approx(0.65)
    # Clear step-by-step arithmetic -> 1.0 reward
    step_sol = f"Step 1: 10 + 5 = 15.\nStep 2: 15 * 2 = 30.\nTherefore the final answer is \\boxed{{{gold}}}."
    _, r_step, _, i_step = fq_env.step(arith_task, step_sol, 0)
    assert i_step["is_correct"] is True and r_step == pytest.approx(1.0)


def test_pi_terminal_and_research_data_schemas_and_unified_dispatch() -> None:
    pi_names = [s["function"]["name"] for s in PI_TOOL_SCHEMAS]
    assert pi_names == ["read", "bash", "edit", "write", "grep", "find", "ls"]
    edit_props = next(s["function"]["parameters"]["properties"] for s in PI_TOOL_SCHEMAS if s["function"]["name"] == "edit")
    assert "edits" in edit_props and edit_props["edits"]["type"] == "array"

    rd_names = [s["function"]["name"] for s in RESEARCH_DATA_TOOL_SCHEMAS]
    assert set(rd_names) == {"list_files", "read_file", "run_python", "run_sql", "write_file", "run_shell"}

    uenv = UnifiedMultiDomainEnv()
    for dom in CANONICAL_DOMAINS:
        assert dom in uenv.envs

    # Smoke-test ResearchDataEnv tool execution inside bwrap
    rd_env = ResearchDataEnv()
    rd_task = load_research_data_tasks(REPO_ROOT / "data/research_data/test_research_data.jsonl")[0]
    msgs = rd_env.initial_messages(rd_task)
    assert len(msgs) >= 1
    call_turn = '<|message_model|>list_files<|content_invoke_tool_json|>{"name":"list_files","args":{"path":"."}}<|end_message|>'
    nxt, rew, done, _info = asyncio.run(rd_env.step_async(rd_task, call_turn, 0))
    assert not done and rew == 0.0 and nxt and nxt[0]["role"] == "tool"
    rd_env.cleanup(rd_task["task_id"])


def test_strata_lora_soup_and_sq11_hq_preset() -> None:
    specs = parse_lora_soup_spec("/tmp/a:train:0_state:0.75,/tmp/b:train:0_state:0.25")
    assert specs == [(Path("/tmp/a:train:0_state"), 0.75), (Path("/tmp/b:train:0_state"), 0.25)]

    d1 = torch.tensor([[1.0, -2.0], [0.5, 0.0]])
    d2 = torch.tensor([[3.0, 0.5], [-0.2, 0.0]])
    merged = _ties_merge([d1, d2], [0.75, 0.25])
    # (0,0): both positive -> (0.75*1 + 0.25*3) = 1.5
    assert merged[0, 0].item() == pytest.approx(1.5)
    # (0,1): w_sum = -1.5 + 0.125 < 0 -> only d1 agrees -> scaled to -2.0 * (1.0/0.75)*0.75 = -2.0
    assert merged[0, 1].item() == pytest.approx(-2.0)

    # Synthetic 3072-expert Section 3 directory with 15 SF4 + rest mixed S2_K/S3_K
    dir_entries = [
        (i // 128, i, i % 128, (15 if i < 15 else 2), (15 if i < 15 else 2), 0, 0, 0, 0, 0, 0, 0)
        for i in range(3072)
    ]
    vram_order = np.arange(3072, dtype=np.uint16)
    sq11 = _resolve_preset_codes(dir_entries, vram_order, "sq11_hq")
    assert sum(1 for v in sq11.values() if v == (15, 15)) == 15
    assert sum(1 for v in sq11.values() if v == (3, 3)) == 3057
