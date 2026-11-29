"""Phase 4.1: Cross-Contender (P3-A + P3-B) Hard-Failure Mining & Verified RFT Synthesis.

Mines verified passing trajectories on hard training tasks (0% test overlap) using BOTH
Phase 3 Champion `P3-A` (`phase3_p3a_full_agentic_s100_best_s50`) and complementary Runner-Up
`P3-B` (`phase3_p3b_sft_to_rl_s120_best_s120`, +10pp on Codeforces 1t) across:
  1. BigCodeBench library-heavy multi-turn coding (`NativeToolCodingEnv`, 6 turns, eff=0.7)
  2. Codeforces hard competitive coding (`NativeToolCodingEnv`, 4 turns, eff=0.7, 8K/turn)
  3. Hard Competition Math (`deepscaler diff >= 6.5` & `aime`, eff=0.7, 16K cap, keeping non-truncated <=12K proofs!)
  4. Real-World Open-Source SWE (`data/swe/train_real_swe.jsonl`, `RealRepoSWEEnv`, 14 turns)
  5. Fast-Mode `effort=0.0` IFEval anchor rows from Phase 3 verified RFT mix

Writes `data/phase4_rft/v4b_synthesis_mix.jsonl` ready for ultra-gentle KL-anchored SFT (`src/sft_trainer.py`).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import tinker
from tml_renderers import chat
from tml_renderers.renderers import Inkling2
from tml_renderers.tinker import token_spans_to_tinker_model_input

REPO_ROOT = Path("/home/jimmy/Documents/Github/tinker-math-rl")
sys.path.insert(0, str(REPO_ROOT / "src"))

from agentic_tools import parse_inkling_turn
from coding_env import NativeToolCodingEnv, load_code_tasks
from curriculum import load_math_tasks
from env import MathSingleTurnEnv, _cleanup_env
from real_swe_env import RealRepoSWEEnv, load_real_swe_tasks
from swe_hint_distill import _parsed_turn_to_openai_assistant

P3A_SAMPLER = "tinker://30fd0b74-fa73-5f88-8166-8333db24da86:train:0/sampler_weights/phase3_p3a_full_agentic_s100_best_s50"
P3B_SAMPLER = "tinker://e8b03284-29e6-5c2e-ac2d-6df9ab29aed6:train:0/sampler_weights/phase3_p3b_sft_to_rl_s120_best_s120"


async def run_recorded_episode(
    sampler: tinker.SamplingClient,
    renderer: Inkling2,
    env: Any,
    task: dict[str, Any],
    *,
    effort: float,
    max_tokens: int,
    max_turns: int,
    max_total_tokens: int,
    temperature: float = 0.7,
) -> tuple[bool, bool, int, int, list[dict[str, Any]], list[dict[str, Any]] | None]:
    """Run one single- or multi-turn episode while recording clean OpenAI `messages`.

    Returns:
        (is_clean_correct, truncated, total_sampled_tokens, num_turns, messages, tools)
    """
    ep_id = f"{task.get('task_id', 'task')}_{uuid.uuid4().hex[:8]}"
    ep_task = {**task, "_episode_id": ep_id}
    tools_fn = getattr(env, "tool_schemas", None)
    tools = tools_fn(ep_task) if callable(tools_fn) else None
    if not tools:
        tools = None

    try:
        history: list[dict[str, Any]] = env.initial_messages(ep_task)
        recorded: list[dict[str, Any]] = [dict(m) for m in history]

        history_ml = chat.MessageList.from_openai_chat_dicts(history, tools=tools)
        prompt_spans, _ = renderer.render_for_completion_with_effort(history_ml, effort)
        prompt_mi = token_spans_to_tinker_model_input(prompt_spans)
        cur_prompt_len = sum(int(c.length) for c in prompt_mi.chunks)

        total_sampled = 0
        num_turns = 0
        truncated = False
        final_correct = False
        all_tools_valid = True

        for turn_idx in range(max(1, max_turns)):
            remaining = max_total_tokens - cur_prompt_len
            if remaining <= 128:
                truncated = True
                if hasattr(env, "finalize_async"):
                    _, fin_info = await env.finalize_async(ep_task)
                    final_correct = bool((fin_info or {}).get("is_correct", False))
                elif hasattr(env, "finalize"):
                    _, fin_info = env.finalize(ep_task)
                    final_correct = bool((fin_info or {}).get("is_correct", False))
                break

            params = tinker.SamplingParams(
                max_tokens=min(max_tokens, remaining),
                temperature=temperature,
                stop=renderer.stop(),
            )
            num_turns += 1
            res = await sampler.sample(prompt=prompt_mi, num_samples=1, sampling_params=params)
            seq = res.sequences[0]
            sampled_tokens = [int(t) for t in seq.tokens]
            total_sampled += len(sampled_tokens)
            if "length" in str(seq.stop_reason):
                truncated = True

            decoded = renderer.tokenizer.decode(sampled_tokens)
            parsed = parse_inkling_turn(decoded)
            if any(not tc.valid_json for tc in parsed.tool_calls):
                all_tools_valid = False

            asst_msg = _parsed_turn_to_openai_assistant(decoded, turn_idx)
            recorded.append(asst_msg)

            if hasattr(env, "step_async"):
                next_msgs, _, done, info = await env.step_async(ep_task, decoded, turn_idx)
            else:
                next_msgs, _, done, info = env.step(ep_task, decoded, turn_idx)
            final_correct = bool((info or {}).get("is_correct", False))

            if done or not next_msgs or turn_idx + 1 >= max(1, max_turns):
                break

            tcs = asst_msg.get("tool_calls") or []
            clean_next: list[dict[str, Any]] = []
            for m_idx, nm in enumerate(next_msgs):
                nmc = dict(nm)
                if nmc.get("role") == "tool" and m_idx < len(tcs) and "tool_call_id" not in nmc:
                    nmc["tool_call_id"] = tcs[m_idx]["id"]
                clean_next.append(nmc)
            recorded.extend(clean_next)

            next_ml = chat.MessageList.from_openai_chat_dicts(next_msgs)
            full_prefix = prompt_spans + [chat.TokenSpan(chat.EncodedTextTokenSpan(sampled_tokens))]
            bridged_full, _, _ = renderer.bridge_to_next_turn(full_prefix, history_ml, next_ml)
            new_mi = token_spans_to_tinker_model_input(bridged_full)
            new_len = sum(int(c.length) for c in new_mi.chunks)
            if new_len >= max_total_tokens:
                truncated = True
                if hasattr(env, "finalize_async"):
                    _, fin_info = await env.finalize_async(ep_task)
                    final_correct = bool((fin_info or {}).get("is_correct", False))
                elif hasattr(env, "finalize"):
                    _, fin_info = env.finalize(ep_task)
                    final_correct = bool((fin_info or {}).get("is_correct", False))
                break

            prompt_spans = bridged_full
            prompt_mi = new_mi
            cur_prompt_len = new_len
            history = history + [{"role": "assistant", "content": decoded}] + list(next_msgs)
            history_ml = chat.MessageList.from_openai_chat_dicts(history, tools=tools)

        is_clean = bool(final_correct and all_tools_valid and not truncated and len(recorded) >= 2)
        return is_clean, truncated, total_sampled, num_turns, recorded, tools
    finally:
        await _cleanup_env(env, ep_id)


async def _mine_domain(
    samplers: list[tuple[str, tinker.SamplingClient]],
    renderer: Inkling2,
    env: Any,
    tasks: list[dict[str, Any]],
    *,
    source: str,
    effort: float,
    max_tokens: int,
    max_turns: int,
    max_total_tokens: int,
    max_keep_tokens: int,
    concurrency: int = 12,
    samples_per_model: int = 1,
) -> list[dict[str, Any]]:
    sem = asyncio.Semaphore(concurrency)
    t0 = time.time()
    kept: list[dict[str, Any]] = []
    solved_by_p3a = 0
    rescued_by_p3b = 0

    async def _one_task(idx: int, task: dict[str, Any]) -> dict[str, Any] | None:
        nonlocal solved_by_p3a, rescued_by_p3b
        tid = str(task.get("task_id") or f"{source}_{idx}")

        # Try P3-A first; if P3-A fails or exceeds token budget, let P3-B rescue!
        best_row: dict[str, Any] | None = None
        p3a_ok = False
        for mtag, sampler in samplers:
            if mtag == "p3b" and p3a_ok:
                break
            for k in range(samples_per_model):
                async with sem:
                    is_clean, truncated, total_tok, n_turns, msgs, tools = await run_recorded_episode(
                        sampler=sampler,
                        renderer=renderer,
                        env=env,
                        task=task,
                        effort=effort,
                        max_tokens=max_tokens,
                        max_turns=max_turns,
                        max_total_tokens=max_total_tokens,
                        temperature=0.7,
                    )
                if is_clean and not truncated and total_tok <= max_keep_tokens:
                    row: dict[str, Any] = {
                        "task_id": f"{source}_{mtag}_{tid}",
                        "source": source,
                        "teacher": mtag,
                        "effort": float(effort),
                        "messages": msgs,
                        "tokens": int(total_tok),
                        "turns": int(n_turns),
                    }
                    if tools:
                        row["tools"] = tools
                    if best_row is None or row["tokens"] < best_row["tokens"]:
                        best_row = row
                    if mtag == "p3a":
                        p3a_ok = True
                    break
        if best_row is not None:
            if p3a_ok:
                solved_by_p3a += 1
            else:
                rescued_by_p3b += 1
        return best_row

    results = await asyncio.gather(*[_one_task(i, t) for i, t in enumerate(tasks)])
    kept = [r for r in results if r is not None]
    print(
        f"  [MINE] {source:22s} tasks={len(tasks):3d} kept={len(kept):3d} "
        f"(p3a={solved_by_p3a}, p3b_rescues={rescued_by_p3b}) "
        f"avg_tok={sum(r['tokens'] for r in kept)/max(1,len(kept)):.0f} ({time.time()-t0:.0f}s)",
        flush=True,
    )
    return kept


async def main_async(args: argparse.Namespace) -> None:
    rng = random.Random(args.seed)
    renderer = Inkling2()
    sc = tinker.ServiceClient()
    s_p3a = await sc.create_sampling_client(model_path=args.p3a_path)
    s_p3b = await sc.create_sampling_client(model_path=args.p3b_path)
    samplers = [("p3a", s_p3a), ("p3b", s_p3b)]

    all_rows: list[dict[str, Any]] = []

    # 1. BigCodeBench multi-turn library coding (eff=0.7, 6 turns)
    bcb_tasks = load_code_tasks(REPO_ROOT / "data/code", ["train_bigcodebench"])
    rng.shuffle(bcb_tasks)
    all_rows.extend(
        await _mine_domain(
            samplers, renderer, NativeToolCodingEnv(max_turns=6), bcb_tasks[: args.bcb_n],
            source="v4_bcb_native6t", effort=0.7, max_tokens=4096, max_turns=6,
            max_total_tokens=20480, max_keep_tokens=14000, concurrency=10, samples_per_model=2,
        )
    )

    # 2. Codeforces hard competitive coding (eff=0.7, 4 turns, 8K/turn)
    cf_tasks = load_code_tasks(REPO_ROOT / "data/code/train", ["codeforces"])
    rng.shuffle(cf_tasks)
    all_rows.extend(
        await _mine_domain(
            samplers, renderer, NativeToolCodingEnv(max_turns=4), cf_tasks[: args.cf_n],
            source="v4_cf_native4t", effort=0.7, max_tokens=8192, max_turns=4,
            max_total_tokens=28672, max_keep_tokens=18000, concurrency=10, samples_per_model=1,
        )
    )

    # 3. Hard Competition Math (diff >= 6.5, eff=0.7, 16K budget, keeping clean <=12K proofs!)
    math_tasks = load_math_tasks(REPO_ROOT / "data/train", ["deepscaler", "aime"], min_difficulty=6.5)
    rng.shuffle(math_tasks)
    all_rows.extend(
        await _mine_domain(
            samplers, renderer, MathSingleTurnEnv(max_tokens=16384), math_tasks[: args.math_n],
            source="v4_hard_math_eff07", effort=0.7, max_tokens=16384, max_turns=1,
            max_total_tokens=16384, max_keep_tokens=12000, concurrency=12, samples_per_model=1,
        )
    )

    # 4. Real-World Open-Source SWE (`data/swe/train_real_swe.jsonl`, 14 turns)
    rs_path = REPO_ROOT / "data/swe/train_real_swe.jsonl"
    if rs_path.is_file():
        rs_tasks = load_real_swe_tasks(rs_path)
        rng.shuffle(rs_tasks)
        all_rows.extend(
            await _mine_domain(
                samplers, renderer, RealRepoSWEEnv(max_turns=14), rs_tasks[: args.real_swe_n],
                source="v4_real_swe_14t", effort=0.2, max_tokens=2048, max_turns=14,
                max_total_tokens=28672, max_keep_tokens=22000, concurrency=8, samples_per_model=1,
            )
        )

    # 5. Fast-Mode `effort=0.0` anchor rows from Phase 3 verified mix (prevent any fast-mode drift!)
    p3_mix = REPO_ROOT / "data/phase3_distill/stage3a_unified_mix.jsonl"
    if p3_mix.is_file():
        fast_rows = []
        for line in p3_mix.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if float(r.get("effort", 0.2)) == 0.0:
                fast_rows.append(r)
        rng.shuffle(fast_rows)
        kept_fast = fast_rows[: args.fast_anchor_n]
        all_rows.extend(kept_fast)
        print(f"  [ANCHOR] fast_mode_eff00      added={len(kept_fast)} verified effort=0.0 traces", flush=True)

    rng.shuffle(all_rows)
    out_p = Path(args.out_jsonl)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\n[SAVED] {out_p}: {len(all_rows)} total verified synthesis traces", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Mine verified P3-A + P3-B hard-domain synthesis traces")
    p.add_argument("--p3a-path", default=P3A_SAMPLER)
    p.add_argument("--p3b-path", default=P3B_SAMPLER)
    p.add_argument("--bcb-n", type=int, default=90)
    p.add_argument("--cf-n", type=int, default=80)
    p.add_argument("--math-n", type=int, default=90)
    p.add_argument("--real-swe-n", type=int, default=60)
    p.add_argument("--fast-anchor-n", type=int, default=90)
    p.add_argument("--seed", type=int, default=44)
    p.add_argument("--out-jsonl", default="/home/jimmy/Documents/Github/tinker-math-rl/data/phase4_rft/v4b_synthesis_mix.jsonl")
    asyncio.run(main_async(p.parse_args()))


if __name__ == "__main__":
    main()
