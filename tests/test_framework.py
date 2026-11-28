"""Unit test suite for tinker-math-rl core modules (runs completely offline & fast)."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from algorithms import ALL_ALGOS, AlgoConfig, compute_group_advantages, trajectory_to_datum
from async_trainer import build_optim_params, compute_scheduled_lr, parse_args
from coding_env import (
    CodingMultiTurnEnv,
    CodingSingleTurnEnv,
    check_python_syntax,
    extract_python_code,
    load_code_tasks,
)
from curriculum import OnlineTaskCurriculum
from env import Segment, Trajectory
from eval_code import unbiased_pass_at_k
from eval_math import compute_majority_answer
from math_grader import extract_answer, grade_answer
from rsc_losses import PRESET_RSC_SPECS, make_rsc_loss_fn
from sandbox import PythonSandbox
from sft_data import (
    MATH_BOXED_INSTRUCTION,
    DatasetSpec,
    example_to_sft_datum,
    has_boxed_answer,
    load_sft_datums,
    normalize_boxed_answer,
    parse_sft_row,
    resolve_dataset_specs,
    split_think_and_answer,
    strip_think_tags,
)
from sft_trainer import (
    attach_base_logprobs,
    extract_sft_loss_and_nll,
    make_kl_sft_loss_fn,
    parse_args as parse_sft_args,
)
from rft_generate import RFTCandidate, parse_inkling2_completion, select_shortest_correct


def test_math_grader_extraction_and_equivalence() -> None:
    txt = "<|content_thinking|>maybe \\boxed{99}<|end_message|><|content_text|>Therefore \\boxed{42}.<|end_message|>"
    assert extract_answer(txt) == "42"
    assert grade_answer("142", 142.0)
    assert grade_answer("\\frac{1}{2}", "0.5")
    assert grade_answer("(3, \\pi/2)", "\\left( 3, \\frac{\\pi}{2} \\right)")
    assert not grade_answer("143", 142.0)


def test_majority_voting() -> None:
    assert compute_majority_answer(["\\frac{1}{2}", "0.5", "3/4", None]) in ("\\frac{1}{2}", "0.5")
    assert compute_majority_answer([None, ""]) is None


def test_score_centering_eliminates_constant_reward_drift() -> None:
    """Exact Bernoulli test from the RSC blog: mu=[0.5,0.5], pi=[0.9,0.1], R=1 -> E_mu[grad]=0."""
    z = torch.tensor(2.1972246, requires_grad=True)  # sigmoid(z) = 0.9
    logits = torch.stack([z, torch.zeros_like(z)])
    log_pi = torch.log_softmax(logits, dim=0)
    mu_probs = torch.tensor([0.5, 0.5])
    mu_lps = torch.log(mu_probs)

    sc_fn = make_rsc_loss_fn(PRESET_RSC_SPECS["sc"])
    total_loss = torch.tensor(0.0)
    for a in (0, 1):
        lp_row = torch.stack([log_pi[a], log_pi[0], log_pi[1]]).unsqueeze(0)
        loss_a, _ = sc_fn(
            lp_row,
            mu_lps[a : a + 1],
            mu_lps.unsqueeze(0),
            mu_probs.unsqueeze(0),
            torch.tensor([1.0]),
            torch.tensor([1.0]),
        )
        total_loss = total_loss + 0.5 * loss_a
    total_loss.backward()
    assert abs(z.grad.item()) < 1e-6


def test_all_10_algorithms_datum_construction() -> None:
    traj = Trajectory(
        task_id="t0",
        policy_version=0,
        segments=[
            Segment(kind="prompt", tokens=[10, 11, 12], sequence_id="seq-1", offset=0),
            Segment(
                kind="sampled",
                tokens=[20, 21],
                logprobs=[-0.5, -1.2],
                aux_token_ids=[[20, 22, 23, 24], [21, 25, 26, 27]],
                aux_logprobs=[[-0.5, -1.0, -2.0, -3.0], [-1.2, -0.8, -1.5, -2.5]],
                sequence_id="seq-1",
                offset=0,
            ),
        ],
        reward=1.0,
        is_correct=True,
        num_turns=1,
        total_sampled_tokens=2,
        truncated=False,
    )
    for name in ALL_ALGOS:
        cfg = AlgoConfig(name=name)
        d = trajectory_to_datum(traj, 0.75, cfg)
        assert d is not None
        if cfg.is_custom_rsc:
            assert d.loss_fn_inputs["target_tokens"].shape == [4, 5]
            fn = make_rsc_loss_fn(cfg.rsc_spec)
            lp = torch.randn(4, 5, requires_grad=True)
            loss, metrics = fn(
                lp,
                d.loss_fn_inputs["mu_logprobs"].to_torch(),
                d.loss_fn_inputs["aux_mu_logprobs"].to_torch(),
                d.loss_fn_inputs["aux_weights"].to_torch(),
                d.loss_fn_inputs["advantages"].to_torch(),
                d.loss_fn_inputs["mask"].to_torch(),
            )
            loss.backward()
            assert torch.isfinite(loss) and torch.isfinite(lp.grad).all()
            assert "custom/mean_rho:mean" in metrics
        elif name == "stable_reinforce":
            assert d.model_input_spans is not None and d.loss_fn_input_spans is not None
        elif name == "gspo":
            assert "sequence_ratio_mask" in d.loss_fn_inputs


def test_group_advantages_zero_variance_filter() -> None:
    def _mk(r: float) -> Trajectory:
        return Trajectory("t", 0, [], r, r > 0.5, 1, 10, False)

    assert compute_group_advantages([_mk(1.0), _mk(1.0)]) is None
    assert compute_group_advantages([_mk(0.0), _mk(0.0)]) is None
    advs = compute_group_advantages([_mk(1.0), _mk(0.0)])
    assert advs is not None and advs[0] > 0 and advs[1] < 0


def test_cosine_lr_and_optimizers() -> None:
    assert compute_scheduled_lr(5, 100, 1e-4, "cosine", warmup_steps=10) == pytest.approx(5e-5)
    assert compute_scheduled_lr(10, 100, 1e-4, "cosine", warmup_steps=10) == pytest.approx(1e-4)
    assert compute_scheduled_lr(100, 100, 1e-4, "cosine", warmup_steps=10, min_lr_ratio=0.1) == pytest.approx(1e-5)
    assert compute_scheduled_lr(50, 100, 1e-4, "constant", warmup_steps=0) == pytest.approx(1e-4)
    p_adam = build_optim_params("adam", 5e-5, grad_clip_norm=1.0)
    p_dimuon = build_optim_params("dimuon", 5e-5, grad_clip_norm=1.0)
    assert p_adam.learning_rate == pytest.approx(5e-5)
    assert p_dimuon.learning_rate == pytest.approx(5e-5)


def test_yaml_config_loading_and_cli_override() -> None:
    cfg_path = ROOT / "configs" / "frontier_sr_8k_150steps.yaml"
    args = parse_args(["--config", str(cfg_path), "--steps", "20"])
    assert args.algo == "stable_reinforce"
    assert args.max_tokens == 8192
    assert args.online_curriculum is True
    assert args.steps == 20  # CLI override wins over YAML


def test_online_curriculum_retirement_and_priority() -> None:
    async def _run() -> None:
        tasks = [{"task_id": f"t{i}", "problem": f"p{i}", "answer": str(i)} for i in range(4)]
        cur = OnlineTaskCurriculum(tasks, enabled=True, seed=0, retire_easy_after=1, retire_hard_after=2)
        await cur.record_outcome(tasks[0], [1.0] * 8)  # trivial -> retired
        await cur.record_outcome(tasks[1], [0.0] * 8)  # hard attempt 1 -> not retired yet
        await cur.record_outcome(tasks[1], [0.0] * 8)  # hard attempt 2 -> retired
        await cur.record_outcome(tasks[2], [1.0, 0.0, 1.0, 0.0])  # goldilocks -> priority pool
        s = cur.summary()
        assert s["retired_tasks"] == 2
        assert s["priority_pool"] == 1
        sampled_ids = {(await cur.next_task())["task_id"] for _ in range(10)}
        assert "t0" not in sampled_ids and "t1" not in sampled_ids

    asyncio.run(_run())


def test_bwrap_python_sandbox() -> None:
    async def _run() -> None:
        sb = PythonSandbox(timeout_s=3.0, max_memory_mb=512)
        res = await sb.execute("import sympy; print(sympy.factorint(2026))")
        assert not res.timed_out and res.returncode == 0
        assert "1013" in res.stdout

    asyncio.run(_run())


def test_sft_think_splitting_and_jackrong_schemas() -> None:
    think, ans = split_think_and_answer("<think>\nStep 1: 2+2=4.\n</think>\n\nThe answer is \\boxed{4}.")
    assert think == "Step 1: 2+2=4."
    assert ans == "The answer is \\boxed{4}."

    # Missing opening <think> tag
    think2, ans2 = split_think_and_answer("Chain of thought</think>\n\\boxed{7}")
    assert think2 == "Chain of thought"
    assert ans2 == "\\boxed{7}"

    # Truncated unclosed <think> -> empty answer (filtered out downstream)
    think3, ans3 = split_think_and_answer("<think>Incomplete trace without closing tag")
    assert think3 == "Incomplete trace without closing tag"
    assert ans3 == ""

    # No think tags
    assert split_think_and_answer("Direct answer") == ("", "Direct answer")
    assert strip_think_tags("<think>\nreasoning\n</think>") == "reasoning"

    # 1. DeepSeek-V4-Pro-Distilled-200K / DeepSeek-V4-Distill-8000x schema
    row_ds = {
        "id": "ds-1",
        "input": "Compute 6*7.",
        "output": "<think>\n6 times 7 is 42.\n</think>\n\n\\boxed{42}",
        "domain": "math",
    }
    ex_ds = parse_sft_row(row_ds, source="ds")
    assert ex_ds is not None
    assert ex_ds.user_text == "Compute 6*7."
    assert ex_ds.thinking_text == "6 times 7 is 42."
    assert ex_ds.answer_text == "\\boxed{42}"

    # 2. Claude-opus-4.7-TraceInversion-5000x schema (`messages` with `thinking`)
    row_claude = {
        "id": "cl-1",
        "messages": [
            {"role": "user", "content": "What is 3^3?", "thinking": None},
            {"role": "assistant", "content": "27", "thinking": "3*3*3 = 27."},
        ],
        "inverted_reasoning": "<think>\n3*3*3 = 27.\n</think>",
        "output": "27",
        "domain": "general",
    }
    ex_cl = parse_sft_row(row_claude, source="claude")
    assert ex_cl is not None
    assert ex_cl.user_text == "What is 3^3?"
    assert ex_cl.thinking_text == "3*3*3 = 27."
    assert ex_cl.answer_text == "27"

    # 3. GPT-OSS-120B-Distilled-Reasoning-math schema (`Anwser` typo + `CoT_Native_Reasoning`)
    row_gpt = {
        "Generator": "gpt-oss-120b",
        "Category": "math",
        "Input": "Find 10 + 15.",
        "CoT_Native_Reasoning": "Adding 10 and 15 gives 25.",
        "Anwser": "\\boxed{25}",
    }
    ex_gpt = parse_sft_row(row_gpt, source="gpt_oss")
    assert ex_gpt is not None
    assert ex_gpt.user_text == "Find 10 + 15."
    assert ex_gpt.thinking_text == "Adding 10 and 15 gives 25."
    assert ex_gpt.answer_text == "\\boxed{25}"
    assert ex_gpt.domain == "math"

    # 4. ShareGPT conversations-only schema
    row_conv = {
        "conversations": [
            {"from": "human", "value": "Solve x+1=3."},
            {"from": "gpt", "value": "<think>x = 3 - 1 = 2</think>\n\\boxed{2}"},
        ]
    }
    ex_conv = parse_sft_row(row_conv)
    assert ex_conv is not None
    assert ex_conv.thinking_text == "x = 3 - 1 = 2"
    assert ex_conv.answer_text == "\\boxed{2}"


def test_inkling2_sft_datum_shift_and_weights() -> None:
    from tml_renderers.renderers import Inkling2

    renderer = Inkling2()
    datum = example_to_sft_datum(
        renderer=renderer,
        user_text="What is 2 + 2?",
        thinking_text="Two plus two equals four.",
        answer_text="The final answer is \\boxed{4}.",
        max_seq_tokens=512,
    )
    assert datum is not None
    input_toks = datum.model_input.to_ints()
    target_toks = datum.loss_fn_inputs["target_tokens"].to_numpy()
    weights = datum.loss_fn_inputs["weights"].to_numpy()

    assert len(input_toks) == len(target_toks) == len(weights)
    assert len(input_toks) > 10

    # Zero loss on ALL prompt tokens, non-zero (1.0) on assistant thinking + text + stop tokens
    zero_toks = [int(t) for t, w in zip(target_toks, weights) if w == 0.0]
    pos_toks = [int(t) for t, w in zip(target_toks, weights) if w > 0.0]
    assert len(zero_toks) > 0 and len(pos_toks) > 0
    assert all(w in (0.0, 1.0) for w in weights)

    zero_str = renderer.tokenizer.decode(zero_toks)
    pos_str = renderer.tokenizer.decode(pos_toks)

    assert "What is 2 + 2?" in zero_str
    assert "Two plus two equals four." not in zero_str
    assert "<|content_thinking|>" in pos_str
    assert "Two plus two equals four." in pos_str
    assert "<|content_text|>" in pos_str
    assert "\\boxed{4}" in pos_str
    assert "<|content_model_end_sampling|>" in pos_str
    assert "<think>" not in pos_str and "</think>" not in pos_str

    # Next-token shift check: target_toks[:-1] == input_toks[1:]
    assert list(target_toks[:-1]) == input_toks[1:]

    # Overlong sequences are filtered when truncate=False, kept when truncate=True
    too_short = example_to_sft_datum(
        renderer=renderer,
        user_text="What is 2 + 2?",
        thinking_text="Two plus two equals four.",
        answer_text="\\boxed{4}",
        max_seq_tokens=8,
        truncate=False,
    )
    assert too_short is None


def test_sft_mixture_loader_and_filtering() -> None:
    from tml_renderers.renderers import Inkling2

    renderer = Inkling2()
    specs = resolve_dataset_specs(
        datasets=["deepseek_v4_pro_math", "gpt_oss_120b_math"],
    )
    assert len(specs) == 2
    assert specs[0].config == "Math"
    assert specs[1].repo == "Jackrong/GPT-OSS-120B-Distilled-Reasoning-math"

    fake_rows = {
        0: [
            {"id": "a1", "input": "1+1?", "output": "<think>1+1=2</think>\n2", "domain": "math"},
            {"id": "a2", "input": "no think", "output": "just answer", "domain": "math"},
            {"id": "a3", "input": "unclosed", "output": "<think>cut off", "domain": "math"},
            {"id": "a4", "input": "2+2?", "output": "<think>2+2=4</think>\n4", "domain": "math"},
        ],
        1: [
            {"Input": "3+3?", "CoT_Native_Reasoning": "3+3=6", "Anwser": "6", "Category": "math"},
            {"Input": "4+4?", "CoT_Native_Reasoning": "4+4=8", "Anwser": "8", "Category": "math"},
        ],
    }

    items, stats = load_sft_datums(
        specs=specs,
        renderer=renderer,
        max_examples=4,
        max_seq_tokens=512,
        require_thinking=True,
        require_answer=True,
        min_thinking_chars=1,
        seed=123,
        row_iter_factory=lambda spec, idx: iter(fake_rows[idx]),
    )
    assert len(items) == 4
    assert stats.kept == 4
    assert stats.skipped_empty_thinking == 1
    assert stats.skipped_empty_answer == 1


def test_inkling2_sft_effort_prefix_matches_eval_token_for_token() -> None:
    from tml_renderers import chat
    from tml_renderers.renderers import Inkling2
    from tml_renderers.tinker import token_spans_to_tinker_model_input

    from eval_math import build_prompt

    renderer = Inkling2()
    problem = "Find the remainder when 2^100 is divided by 7."
    thinking = "By Fermat's little theorem, 2^3 = 8 == 1 (mod 7). Since 100 = 3*33 + 1, we have 2^100 == 2^1 = 2 (mod 7)."
    answer = "\\(2\\)"

    for effort in (0.0, 0.25, 0.5, 1.0):
        # Reference eval prompt built with Inkling2.render_for_completion_with_effort
        eval_mi = build_prompt(renderer, problem, effort=effort)
        eval_toks = eval_mi.to_ints()

        # SFT datum built with effort conditioning + eval-aligned boxed instruction
        datum = example_to_sft_datum(
            renderer=renderer,
            user_text=problem,
            thinking_text=thinking,
            answer_text=answer,
            max_seq_tokens=1024,
            effort=effort,
            normalize_boxed=True,
            append_boxed_instruction=True,
        )
        assert datum is not None
        input_toks = datum.model_input.to_ints()
        weights = datum.loss_fn_inputs["weights"].to_numpy()

        # Exact token-for-token match on the entire prompt prefix!
        assert input_toks[: len(eval_toks)] == eval_toks
        # All prompt tokens have weight 0.0; assistant tokens begin immediately after eval_toks
        # Note: target_tokens = full_tokens[1:], so token index len(eval_toks) is at target idx len(eval_toks)-1
        assert all(w == 0.0 for w in weights[: len(eval_toks) - 1])
        assert weights[len(eval_toks) - 1] == 1.0

    # Also verify custom system_text + effort matches render_for_completion_with_effort
    ml_sys = chat.MessageList.from_openai_chat_dicts(
        [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": f"{problem}\n\n{MATH_BOXED_INSTRUCTION}"},
        ]
    )
    sys_spans, _ = renderer.render_for_completion_with_effort(ml_sys, 0.25)
    sys_eval_toks = token_spans_to_tinker_model_input(sys_spans).to_ints()
    datum_sys = example_to_sft_datum(
        renderer=renderer,
        user_text=problem,
        thinking_text=thinking,
        answer_text="\\boxed{2}",
        max_seq_tokens=1024,
        system_text="Be concise.",
        effort=0.25,
        append_boxed_instruction=True,
    )
    assert datum_sys is not None
    assert datum_sys.model_input.to_ints()[: len(sys_eval_toks)] == sys_eval_toks


def test_normalize_boxed_and_length_filtering() -> None:
    from tml_renderers.renderers import Inkling2

    assert normalize_boxed_answer(r"\(81\)") == r"\boxed{81}"
    assert normalize_boxed_answer("$81$") == r"\boxed{81}"
    assert normalize_boxed_answer("$$81$$") == r"\boxed{81}"
    assert normalize_boxed_answer(r"\[\frac{3}{4}\]") == r"\boxed{\frac{3}{4}}"
    assert normalize_boxed_answer("81") == r"\boxed{81}"
    assert (
        normalize_boxed_answer(r"Therefore, the answer is \(81\).")
        == r"Therefore, the answer is \boxed{81}."
    )
    assert (
        normalize_boxed_answer("Step 1: 6*7=42.\n\nFinal Answer: 42")
        == "Step 1: 6*7=42.\n\nFinal Answer: \\boxed{42}"
    )
    # Already boxed stays unchanged
    assert normalize_boxed_answer(r"The result is \boxed{81}.") == r"The result is \boxed{81}."
    # Pure prose without an extractable final math answer stays unboxed
    prose = "The statement holds for every positive integer by strong induction on the degree."
    assert normalize_boxed_answer(prose) == prose
    assert not has_boxed_answer(prose)
    assert has_boxed_answer(normalize_boxed_answer(r"\(81\)"))

    # Verify min_thinking_chars, max_thinking_chars, and require_boxed filtering in load_sft_datums
    renderer = Inkling2()
    specs = [DatasetSpec(repo="synthetic")]
    good_think = "A" * 150
    rows = [
        {"id": "short_think", "input": "1+1?", "reasoning_content": "too short", "answer": r"\(2\)"},
        {"id": "long_think", "input": "2+2?", "reasoning_content": "B" * 500, "answer": r"\(4\)"},
        {"id": "prose_only", "input": "Prove X.", "reasoning_content": good_think, "answer": prose},
        {"id": "good", "input": "What is 9^2?", "reasoning_content": good_think, "answer": r"\(81\)"},
    ]
    items, stats = load_sft_datums(
        specs=specs,
        renderer=renderer,
        max_examples=10,
        max_seq_tokens=1024,
        min_thinking_chars=100,
        max_thinking_chars=300,
        normalize_boxed=True,
        require_boxed=True,
        append_boxed_instruction=True,
        effort=0.25,
        shuffle=False,
        row_iter_factory=lambda spec, idx: iter(rows),
    )
    assert len(items) == 1
    assert items[0].example_id == "good"
    assert stats.skipped_empty_thinking == 1
    assert stats.skipped_thinking_too_long == 1
    assert stats.skipped_no_boxed == 1
    decoded_target = renderer.tokenizer.decode(
        [int(t) for t, w in zip(
            items[0].datum.loss_fn_inputs["target_tokens"].to_numpy(),
            items[0].datum.loss_fn_inputs["weights"].to_numpy(),
        ) if w > 0.0]
    )
    assert r"\boxed{81}" in decoded_target


def test_kl_anchor_sft_loss_exactness_and_fx_traceable() -> None:
    import numpy as np
    import tinker
    import torch.fx

    beta = 0.05
    loss_fn = make_kl_sft_loss_fn(beta)

    # Verify torch.fx traceability (required by Tinker ServiceClient.create_custom_loss)
    traced = torch.fx.symbolic_trace(loss_fn)
    assert traced is not None

    weights = torch.tensor([0.0, 0.0, 1.0, 1.0, 1.0], dtype=torch.float32)
    base_lp = torch.tensor([-5.0, -4.0, -0.5, -1.0, -1.5], dtype=torch.float32)

    # 1. When lp == base_lp: loss == exact pure NLL, kl_anchor == 0, gradients finite & pure NLL
    lp_same = base_lp.clone().detach().requires_grad_(True)
    loss_same, metrics_same = loss_fn(lp_same, weights, base_lp)
    expected_nll = -(-0.5 - 1.0 - 1.5) / 3.0  # 1.0
    assert loss_same.item() == pytest.approx(expected_nll, abs=1e-6)
    assert metrics_same["custom/nll:mean"].item() == pytest.approx(expected_nll, abs=1e-6)
    assert metrics_same["custom/kl_anchor:mean"].item() == pytest.approx(0.0, abs=1e-7)
    loss_same.backward()
    assert lp_same.grad is not None and torch.isfinite(lp_same.grad).all()
    # Prompt positions have zero gradient; assistant positions have pure -1/3 NLL gradient
    assert torch.allclose(lp_same.grad[:2], torch.zeros(2))
    assert torch.allclose(lp_same.grad[2:], torch.full((3,), -1.0 / 3.0))

    # 2. When lp != base_lp: loss = NLL + beta * 0.5 * mean((lp - base_lp)^2) > NLL
    lp_shifted = (base_lp + torch.tensor([2.0, -2.0, 0.4, -0.6, 0.2])).detach().requires_grad_(True)
    loss_shifted, metrics_shifted = loss_fn(lp_shifted, weights, base_lp)
    expected_kl = 0.5 * (0.4**2 + (-0.6) ** 2 + 0.2**2) / 3.0
    expected_nll_shifted = -((-0.1) + (-1.6) + (-1.3)) / 3.0
    assert metrics_shifted["custom/kl_anchor:mean"].item() == pytest.approx(expected_kl, abs=1e-6)
    assert loss_shifted.item() == pytest.approx(expected_nll_shifted + beta * expected_kl, abs=1e-6)
    assert loss_shifted.item() > metrics_shifted["custom/nll:mean"].item()
    loss_shifted.backward()
    assert lp_shifted.grad is not None and torch.isfinite(lp_shifted.grad).all()
    assert torch.allclose(lp_shifted.grad[:2], torch.zeros(2))

    # 3. Verify attach_base_logprobs sanitizes non-finite prompt logprobs & preserves datum shape
    base_datum = tinker.Datum(
        model_input=tinker.ModelInput.from_ints([1, 2, 3, 4, 5]),
        loss_fn_inputs={
            "target_tokens": np.array([2, 3, 4, 5, 6], dtype=np.int64),
            "weights": np.array([0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float32),
        },
    )
    anchored = attach_base_logprobs(
        base_datum, np.array([float("nan"), float("-inf"), -0.5, -1.0, -1.5], dtype=np.float32)
    )
    blp = anchored.loss_fn_inputs["base_logprobs"].to_numpy()
    assert np.isfinite(blp).all()
    assert blp[0] == 0.0 and blp[2] == pytest.approx(-0.5)

    # 4. Verify extract_sft_loss_and_nll reads custom KL-SFT metrics cleanly
    fb_custom = tinker.ForwardBackwardOutput(
        loss_fn_output_type="custom",
        loss_fn_outputs=[],
        metrics={
            "custom/total_loss:mean": 1.05,
            "custom/nll:mean": 1.00,
            "custom/kl_anchor:mean": 1.00,
        },
    )
    l_val, n_val = extract_sft_loss_and_nll(fb_custom, [anchored])
    assert l_val == pytest.approx(1.05)
    assert n_val == pytest.approx(1.00)


def test_local_jsonl_sft_loading_and_rft_selection(tmp_path: Path) -> None:
    import json
    from tml_renderers.renderers import Inkling2

    # 1. Verify RFT Inkling2 completion parsing & shortest-correct selection
    raw_inkling = (
        "<|message_model|><|content_thinking|>Compute 9*9 = 81 carefully step by step. "
        + "Check digits and verify arithmetic thoroughly. " * 3
        + "<|end_message|><|message_model|><|content_text|>Therefore, \\boxed{81}.<|end_message|><|content_model_end_sampling|>"
    )
    think, ans = parse_inkling2_completion(raw_inkling)
    assert "Compute 9*9 = 81" in think
    assert ans == "Therefore, \\boxed{81}."
    assert "<|content_thinking|>" not in think and "<|end_message|>" not in ans

    best = select_shortest_correct(
        [
            RFTCandidate("wrong trace " * 15, "\\boxed{80}", "80", False, 50, False),
            RFTCandidate("trunc trace " * 15, "\\boxed{81}", "81", True, 60, True),
            RFTCandidate("long correct " * 15, "\\boxed{81}", "81", True, 400, False),
            RFTCandidate("short correct " * 15, "\\boxed{81}", "81", True, 180, False),
        ]
    )
    assert best is not None
    assert best.num_tokens == 180

    # 2. Write local JSONL in rft_generate.py format and load via `local:...`
    jsonl_path = tmp_path / "rft_sample.jsonl"
    records = [
        {
            "id": "aime_1",
            "input": "Compute 9^2.",
            "reasoning_content": think,
            "answer": r"\(81\)",
            "domain": "math",
        },
        {
            "id": "deepscaler_2",
            "input": "Solve x + 5 = 12.",
            "reasoning_content": "Subtract 5 from both sides of the equation x + 5 = 12 to isolate x, giving x = 12 - 5 = 7. Verify: 7 + 5 = 12.",
            "answer": "The final answer is \\boxed{7}.",
            "domain": "math",
        },
    ]
    jsonl_path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    specs = resolve_dataset_specs(datasets=[f"local:{jsonl_path}"])
    assert len(specs) == 1
    assert specs[0].repo == f"local:{jsonl_path}"

    renderer = Inkling2()
    items, stats = load_sft_datums(
        specs=specs,
        renderer=renderer,
        max_examples=10,
        max_seq_tokens=1024,
        min_thinking_chars=100,
        effort=0.25,
        normalize_boxed=True,
        require_boxed=True,
        append_boxed_instruction=True,
        shuffle=False,
    )
    assert len(items) == 2
    assert stats.kept == 2
    assert {it.example_id for it in items} == {"aime_1", "deepscaler_2"}
    # First record's \(81\) was normalized into \boxed{81}
    first_pos = renderer.tokenizer.decode(
        [
            int(t)
            for t, w in zip(
                items[0].datum.loss_fn_inputs["target_tokens"].to_numpy(),
                items[0].datum.loss_fn_inputs["weights"].to_numpy(),
            )
            if w > 0.0
        ]
    )
    assert r"\boxed{81}" in first_pos


def test_gentle_sft_and_stage2_rl_yaml_configs() -> None:
    cfg_gentle = ROOT / "configs" / "sft_deepseek_v4_pro_gentle.yaml"
    args_g = parse_sft_args(["--config", str(cfg_gentle), "--steps", "2"])
    assert args_g.dataset == "Jackrong/DeepSeek-V4-Pro-Distilled-200K"
    assert args_g.dataset_config == "Math"
    assert args_g.effort == pytest.approx(0.25)
    assert args_g.normalize_boxed is True
    assert args_g.append_boxed_instruction is True
    assert args_g.kl_anchor_beta == pytest.approx(0.05)
    assert args_g.lr == pytest.approx(1.5e-5)
    assert args_g.lr_schedule == "cosine"
    assert args_g.warmup_steps == 6
    assert args_g.batch_size == 16
    assert args_g.max_seq_tokens == 6144
    assert args_g.max_examples == 1000
    assert args_g.eval_every == 20
    assert args_g.eval_benchmarks == ["amc23", "aime24", "aime25", "aime26"]
    assert args_g.steps == 2  # CLI override wins

    cfg_rl = ROOT / "configs" / "sft_to_rl_sr_8k.yaml"
    args_rl = parse_args(["--config", str(cfg_rl), "--resume-from", "tinker://ckpt/best"])
    assert args_rl.algo == "stable_reinforce"
    assert args_rl.steps == 100
    assert args_rl.max_tokens == 8192
    assert args_rl.train_datasets == ["deepscaler", "aime"]
    assert args_rl.min_difficulty == pytest.approx(4.0)
    assert args_rl.online_curriculum is True
    assert args_rl.lr == pytest.approx(5e-5)
    assert args_rl.lr_schedule == "cosine"
    assert args_rl.eval_every == 25
    assert args_rl.resume_from == "tinker://ckpt/best"


def test_sft_trainer_yaml_configs_and_loss_extraction() -> None:
    import numpy as np
    import tinker

    cfg_ds = ROOT / "configs" / "sft_deepseek_v4_pro_math.yaml"
    args_ds = parse_sft_args(["--config", str(cfg_ds), "--steps", "10", "--batch-size", "4"])
    assert args_ds.dataset == "Jackrong/DeepSeek-V4-Pro-Distilled-200K"
    assert args_ds.dataset_config == "Math"
    assert args_ds.max_examples == 2000
    assert args_ds.max_seq_tokens == 8192
    assert args_ds.lr == pytest.approx(1e-4)
    assert args_ds.lr_schedule == "cosine"
    assert args_ds.eval_every == 20
    assert args_ds.steps == 10
    assert args_ds.batch_size == 4

    cfg_cl = ROOT / "configs" / "sft_claude47_traceinversion.yaml"
    args_cl = parse_sft_args(["--config", str(cfg_cl)])
    assert args_cl.dataset == "Jackrong/Claude-opus-4.7-TraceInversion-5000x"
    assert args_cl.steps == 80
    assert args_cl.batch_size == 16
    assert args_cl.max_seq_tokens == 8192
    assert args_cl.eval_every == 20

    # Verify exact weighted NLL ignores zero-weight prompt tokens
    datum = tinker.Datum(
        model_input=tinker.ModelInput.from_ints([1, 2, 3, 4]),
        loss_fn_inputs={
            "target_tokens": np.array([2, 3, 4, 5], dtype=np.int64),
            "weights": np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float32),
        },
    )
    fb_out = tinker.ForwardBackwardOutput(
        loss_fn_output_type="cross_entropy",
        loss_fn_outputs=[
            {"logprobs": tinker.TensorData.from_numpy(np.array([-9.0, -8.0, -0.5, -1.5], dtype=np.float32))}
        ],
        metrics={"loss:sum": 2.0},
    )
    loss_val, nll_val = extract_sft_loss_and_nll(fb_out, [datum])
    assert nll_val == pytest.approx(1.0)
    assert loss_val == pytest.approx(1.0)


def test_extract_python_code_and_syntax_checks() -> None:
    # 1. Strips Inkling2 thinking blocks and extracts the FINAL ```python block
    inkling_out = (
        "<|content_thinking|>Let me draft:\n```python\ndef add(a, b):\n    return a - b\n```\n"
        "Wait, that's subtraction.<|end_message|>"
        "<|message_model|><|content_text|>Here is a first draft:\n```python\ndef add(a, b):\n    return 0\n```\n"
        "And the final corrected version:\n```python\ndef add(a, b):\n    return a + b\n```<|end_message|>"
    )
    code = extract_python_code(inkling_out)
    assert code == "def add(a, b):\n    return a + b"
    ok, err, is_indent = check_python_syntax(code)
    assert ok and err is None and not is_indent

    # 2. Fallback to generic ``` ... ``` fence (ignoring non-python fences)
    generic_out = (
        "<think>reasoning</think>\n"
        "Output format:\n```text\nhello\n```\n"
        "Solution:\n```\ndef square(x):\n    return x * x\n```"
    )
    assert extract_python_code(generic_out) == "def square(x):\n    return x * x"

    # 3. Detects IndentationError separately from general SyntaxError
    bad_indent = "```python\ndef f(x):\nreturn x + 1\n```"
    extracted_bad_indent = extract_python_code(bad_indent)
    ok_i, err_i, is_indent_i = check_python_syntax(extracted_bad_indent)
    assert not ok_i and is_indent_i and err_i is not None and "IndentationError" in err_i

    bad_syntax = "```python\ndef f(x)\n    return x\n```"
    ok_s, err_s, is_indent_s = check_python_syntax(extract_python_code(bad_syntax))
    assert not ok_s and not is_indent_s and err_s is not None and "SyntaxError" in err_s

    # 4. No code block in pure prose -> None
    assert extract_python_code("The answer is simply forty-two.") is None


def test_coding_single_turn_env_unit_and_io_bwrap() -> None:
    async def _run() -> None:
        env = CodingSingleTurnEnv(timeout_s=5.0, max_memory_mb=512, max_concurrent=4)

        # A) Assert / HumanEval+-style unit test
        unit_task = {
            "task_id": "he_add",
            "problem": "def add(a: int, b: int) -> int:\n    '''Return a + b.'''\n",
            "entry_point": "add",
            "tests": "def check(candidate):\n    assert candidate(2, 3) == 5\n    assert candidate(-1, 1) == 0\n",
        }
        good_resp = (
            "<|content_thinking|>Easy addition.<|end_message|>"
            "<|content_text|>```python\nfrom __future__ import annotations\n"
            "def add(a: int, b: int) -> int:\n    return a + b\n```<|end_message|>"
        )
        bad_resp = "```python\ndef add(a: int, b: int) -> int:\n    return a - b\n```"

        nxt, r_ok, done_ok, info_ok = await env.step_async(unit_task, good_resp, 0)
        assert nxt is None and done_ok and r_ok == 1.0 and info_ok["is_correct"] is True
        assert not info_ok["syntax_error"] and not info_ok["indentation_error"]

        nxt2, r_bad, done_bad, info_bad = await env.step_async(unit_task, bad_resp, 0)
        assert nxt2 is None and done_bad and r_bad == 0.0 and info_bad["is_correct"] is False
        assert "AssertionError" in info_bad["feedback"]

        # B) LeetCode functional dict with ListNode helper
        lc_task = {
            "task_id": "lc_sum",
            "problem": "Complete class Solution: def sumList(self, head: Optional[ListNode]) -> int:",
            "tests": {
                "functional": (
                    "def check(candidate):\n"
                    "    assert candidate(head=list_node([1, 2, 3])) == 6\n"
                    "    assert candidate(head=list_node([])) == 0\n"
                    "check(Solution().sumList)\n"
                )
            },
        }
        lc_resp = (
            "```python\nclass Solution:\n    def sumList(self, head: Optional[ListNode]) -> int:\n"
            "        total = 0\n        while head:\n            total += head.val\n"
            "            head = head.next\n        return total\n```"
        )
        _, r_lc, _, info_lc = await env.step_async(lc_task, lc_resp, 0)
        assert r_lc == 1.0 and info_lc["is_correct"] is True

        # C) KodCode pytest-free `def test_*` suite
        kod_task = {
            "task_id": "kod_0",
            "problem": "Write double(x).",
            "tests": "def test_pos():\n    assert double(3) == 6\ndef test_neg():\n    assert double(-2) == -4\n",
        }
        _, r_kod_ok, _, _ = await env.step_async(kod_task, "```python\ndef double(x):\n    return 2 * x\n```", 0)
        _, r_kod_bad, _, info_kod_bad = await env.step_async(
            kod_task, "```python\ndef double(x):\n    return x + 1\n```", 0
        )
        assert r_kod_ok == 1.0
        assert r_kod_bad == 0.0 and "AssertionError" in info_kod_bad["feedback"]

        # D) Stdin/Stdout competitive programming tests (binary + partial credit)
        io_task = {
            "task_id": "cf_minmax",
            "problem": "Read two integers a b from stdin and print min(a, b) max(a, b).",
            "tests": [
                {"input": "5 2\n", "output": "2 5\n"},
                {"input": "3 9\n", "output": "3 9\n"},
            ],
        }
        io_good = "```python\na, b = map(int, input().split())\nprint(min(a, b), max(a, b))\n```"
        io_half = "```python\na, b = map(int, input().split())\nprint(a, b)\n```"

        _, r_io_ok, _, info_io_ok = await env.step_async(io_task, io_good, 0)
        assert r_io_ok == 1.0 and info_io_ok["is_correct"] is True and info_io_ok["test_kind"] == "stdin_stdout"

        _, r_io_bad, _, info_io_bad = await env.step_async(io_task, io_half, 0)
        assert r_io_bad == 0.0 and info_io_bad["is_correct"] is False
        assert "Expected output" in info_io_bad["feedback"] and "Actual output" in info_io_bad["feedback"]

        env_partial = CodingSingleTurnEnv(timeout_s=5.0, max_memory_mb=512, partial_credit=True)
        _, r_io_partial, _, info_io_partial = await env_partial.step_async(io_task, io_half, 0)
        assert r_io_partial == pytest.approx(0.5)
        assert info_io_partial["passed_tests"] == 1 and info_io_partial["total_tests"] == 2

    asyncio.run(_run())


def test_coding_multi_turn_env_traceback_then_fix() -> None:
    async def _run() -> None:
        env = CodingMultiTurnEnv(max_turns=3, timeout_s=5.0, max_memory_mb=512)
        task = {
            "task_id": "mt_fact",
            "problem": "def fact(n: int) -> int:\n    '''Return n! for n >= 0.'''\n",
            "entry_point": "fact",
            "tests": (
                "def check(candidate):\n"
                "    assert candidate(0) == 1\n"
                "    assert candidate(5) == 120\n"
            ),
        }

        # Turn 0: buggy base case (fact(0) returns 0) -> returns Traceback feedback, done=False
        buggy = "```python\ndef fact(n: int) -> int:\n    res = 0 if n == 0 else 1\n    for i in range(1, n + 1):\n        res *= i\n    return res\n```"
        next_msgs, r0, done0, info0 = await env.step_async(task, buggy, 0)
        assert not done0 and r0 == 0.0 and next_msgs is not None
        assert "AssertionError" in next_msgs[0]["content"]
        assert "Traceback" in next_msgs[0]["content"]
        assert info0["is_correct"] is False

        # Turn 1: fixed solution -> reward=1.0, done=True immediately
        fixed = "```python\ndef fact(n: int) -> int:\n    res = 1\n    for i in range(1, n + 1):\n        res *= i\n    return res\n```"
        next_msgs1, r1, done1, info1 = await env.step_async(task, fixed, 1)
        assert done1 and r1 == 1.0 and next_msgs1 is None and info1["is_correct"] is True

        # Turn 2 (final turn) still failing -> done=True, reward=0.0
        next_msgs_last, r_last, done_last, _ = await env.step_async(task, buggy, 2)
        assert done_last and r_last == 0.0 and next_msgs_last is None

    asyncio.run(_run())


def test_coding_yaml_configs_and_sft_coding_presets() -> None:
    from tml_renderers.renderers import Inkling2

    cfg_single = ROOT / "configs" / "coding_sr_bwrap.yaml"
    args_single = parse_args(["--config", str(cfg_single), "--steps", "10"])
    assert args_single.algo == "stable_reinforce"
    assert args_single.env == "coding"
    assert args_single.max_tokens == 4096
    assert args_single.lr == pytest.approx(5e-5)
    assert args_single.lr_schedule == "cosine"
    assert args_single.rank == 32
    assert args_single.online_curriculum is True
    assert args_single.eval_every == 15
    assert args_single.steps == 10  # CLI override wins

    cfg_agentic = ROOT / "configs" / "agentic_coding_sr_bwrap.yaml"
    args_agentic = parse_args(["--config", str(cfg_agentic)])
    assert args_agentic.algo == "stable_reinforce"
    assert args_agentic.env == "agentic_coding"
    assert args_agentic.max_turns == 3
    assert args_agentic.max_tokens == 2048
    assert args_agentic.steps == 60
    assert args_agentic.lr == pytest.approx(5e-5)
    assert args_agentic.lr_schedule == "cosine"
    assert args_agentic.rank == 32
    assert args_agentic.online_curriculum is True
    assert args_agentic.eval_every == 15

    # Verify Jackrong coding distillation presets in sft_data.py enforce normalize_boxed=False
    specs = resolve_dataset_specs(
        datasets=["jackrong-coding-deepseek-v41", "jackrong-coding-python-blend"]
    )
    assert len(specs) == 2
    assert specs[0].repo == "Jackrong/DeepSeek-V4.1-Flash-Nemotron-Competitive-Coding-Distill"
    assert specs[1].repo == "Jackrong/Competitive-Programming-python-blend"
    assert specs[0].normalize_boxed is False and specs[0].append_boxed_instruction is False
    assert specs[1].normalize_boxed is False and specs[1].append_boxed_instruction is False

    renderer = Inkling2()
    fake_coding_rows = {
        0: [
            {
                "id": "code-1",
                "input": "Write a Python function returning 42.",
                "output": "<think>\nSimply define f() returning 42.\n</think>\n\n```python\ndef f():\n    return 42\n```",
                "domain": "code",
            }
        ],
        1: [
            {
                "id": "code-2",
                "messages": [
                    {"role": "user", "content": "Print hello world in Python."},
                    {
                        "role": "assistant",
                        "content": "<think>\nUse print('hello world').\n</think>\n\n```python\nprint('hello world')\n```",
                    },
                ],
            }
        ],
    }
    items, stats = load_sft_datums(
        specs=specs,
        renderer=renderer,
        max_examples=4,
        max_seq_tokens=1024,
        min_thinking_chars=5,
        normalize_boxed=True,        # Even if caller leaves math defaults on,
        require_boxed=True,          # coding presets must NOT box code or drop unboxed code!
        append_boxed_instruction=True,
        shuffle=False,
        row_iter_factory=lambda spec, idx: iter(fake_coding_rows[idx]),
    )
    assert len(items) == 2 and stats.kept == 2
    for it in items:
        decoded_all = renderer.tokenizer.decode(it.datum.model_input.to_ints())
        assert "\\boxed{" not in decoded_all

    # Verify unbiased pass@k helper sanity
    assert unbiased_pass_at_k(4, 0, 1) == pytest.approx(0.0)
    assert unbiased_pass_at_k(4, 4, 1) == pytest.approx(1.0)
    assert unbiased_pass_at_k(4, 2, 1) == pytest.approx(0.5)

    # Verify load_code_tasks injects missing signature stubs for KodCode without leaking body
    kod_dir = ROOT / "data" / "code" / "train"
    if (kod_dir / "kodcode.json").exists():
        kod_tasks = load_code_tasks(kod_dir, ["kodcode"], dedup=False)
        assert len(kod_tasks) > 1000
        assert "def max_product(nums):" in kod_tasks[0]["problem"]
        assert "nums.sort()" not in kod_tasks[0]["problem"]
