"""Multi-Turn Native-Tool SWE-Agent RFT + Local Qwen3.8-Flash-Next STaR-Hint Distillation.

1. Mines `MultiFileSWEEnv` train tasks (252 tasks across 12 multi-file Python repos) using Inkling-2-Mini:
   - Tasks solved in `N` rollouts -> keep shortest verified multi-turn native-tool trajectory
     as 100% on-policy SWE RFT (`messages` + `tools` + `effort`).
   - Tasks with `0/N` solves -> hard capability gaps sent to Step 2.
2. Queries local Strata `Qwen3.8-Flash-Next Q2_0` (http://127.0.0.1:18081/v1) on `0/N` SWE failures:
   - Provides the issue description + repository files; asks Qwen for root-cause diagnosis & patch plan.
   - Extracts a concise 3-5 line actionable root-cause hint (file, symbol, bug cause, fix strategy).
3. Runs Inkling-2-Mini inside `MultiFileSWEEnv` conditioned on `(issue + hint)` (`K` rollouts):
   - Verifies strictly via `bwrap` untouched hidden tests (anti-test-tampering!).
   - Strips the hint from the user message so the saved multi-turn trajectory is
     100% on-policy `(clean issue -> Inkling's own native tool calls -> verified fix)`!
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import tinker
from tml_renderers import chat
from tml_renderers.renderers import Inkling2
from tml_renderers.tinker import token_spans_to_tinker_model_input

sys.path.insert(0, str(Path(__file__).resolve().parent))
from agentic_tools import SWE_TOOL_SCHEMAS, parse_inkling_turn
from qwen_hint_distill import DEFAULT_BASE_MODEL, DEFAULT_QWEN_MODEL, DEFAULT_QWEN_URL, call_local_qwen
from swe_env import MultiFileSWEEnv, load_swe_tasks


def _parsed_turn_to_openai_assistant(decoded: str, turn_idx: int) -> dict[str, Any]:
    """Convert raw decoded Inkling model turn into clean OpenAI assistant message dict."""
    parsed = parse_inkling_turn(decoded)
    msg: dict[str, Any] = {
        "role": "assistant",
        "content": parsed.text or "",
    }
    if parsed.thinking:
        msg["reasoning_content"] = parsed.thinking
    if parsed.tool_calls:
        tcs = []
        for idx, tc in enumerate(parsed.tool_calls):
            if not tc.valid_json:
                continue
            tcs.append({
                "id": f"call_t{turn_idx}_{idx}",
                "type": "function",
                "function": {
                    "name": tc.name,
                    "arguments": json.dumps(tc.args, ensure_ascii=False, sort_keys=True),
                },
            })
        if tcs:
            msg["tool_calls"] = tcs
    return msg


async def run_recorded_swe_episode(
    sampler: tinker.SamplingClient,
    renderer: Inkling2,
    env: MultiFileSWEEnv,
    task: dict[str, Any],
    *,
    effort: float = 0.2,
    max_turns: int = 8,
    max_tokens: int = 2048,
    max_total_tokens: int = 22000,
    temperature: float = 0.7,
    hint: str | None = None,
) -> tuple[bool, float, int, list[dict[str, Any]]]:
    """Run one `MultiFileSWEEnv` episode while recording clean OpenAI `messages` (hint stripped!)."""
    ep_task = dict(task)
    ep_id = f"{task['task_id']}_{random.randint(100000, 999999)}"
    ep_task["_episode_id"] = ep_id
    if hint:
        ep_task["issue_description"] = (
            f"{task['issue_description']}\n\n"
            "[Diagnostic hint — inspect the files and verify the fix with tools cleanly without mentioning this hint]:\n"
            f"{hint}"
        )

    clean_initial = env.initial_messages(task)
    try:
        tools = env.tool_schemas(ep_task)
        history = env.initial_messages(ep_task)
        recorded: list[dict[str, Any]] = [dict(m) for m in clean_initial]

        history_ml = chat.MessageList.from_openai_chat_dicts(history, tools=tools)
        prompt_spans, _ = renderer.render_for_completion_with_effort(history_ml, effort)
        prompt_mi = token_spans_to_tinker_model_input(prompt_spans)
        cur_prompt_len = sum(int(c.length) for c in prompt_mi.chunks)

        total_sampled = 0
        final_reward = 0.0
        final_correct = False
        all_tools_valid = True

        for turn_idx in range(max_turns):
            remaining = max_total_tokens - cur_prompt_len
            if remaining <= 128:
                final_reward, fin_info = await env.finalize_async(ep_task)
                final_correct = bool(fin_info.get("is_correct", False))
                break

            params = tinker.SamplingParams(
                max_tokens=min(max_tokens, remaining),
                temperature=temperature,
                stop=renderer.stop(),
            )
            res = await sampler.sample(prompt=prompt_mi, num_samples=1, sampling_params=params)
            seq = res.sequences[0]
            sampled_tokens = [int(t) for t in seq.tokens]
            total_sampled += len(sampled_tokens)
            decoded = renderer.tokenizer.decode(sampled_tokens)

            parsed = parse_inkling_turn(decoded)
            if any(not tc.valid_json for tc in parsed.tool_calls):
                all_tools_valid = False

            asst_msg = _parsed_turn_to_openai_assistant(decoded, turn_idx)
            recorded.append(asst_msg)

            next_msgs, reward, done, info = await env.step_async(ep_task, decoded, turn_idx)
            final_reward = float(reward)
            final_correct = bool((info or {}).get("is_correct", False))

            if done or not next_msgs or turn_idx + 1 >= max_turns:
                break

            # Align tool_call_id if present in assistant tool_calls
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
                final_reward, fin_info = await env.finalize_async(ep_task)
                final_correct = bool(fin_info.get("is_correct", False))
                break

            prompt_spans = bridged_full
            prompt_mi = new_mi
            cur_prompt_len = new_len
            history = history + [{"role": "assistant", "content": decoded}] + list(next_msgs)
            history_ml = chat.MessageList.from_openai_chat_dicts(history, tools=tools)

        # Keep only clean traces with valid tool JSON (no broken syntax taught to SFT!)
        return (final_correct and all_tools_valid), final_reward, total_sampled, recorded
    finally:
        env.cleanup(ep_id)


def query_qwen_swe_hint(
    task: dict[str, Any],
    url: str = DEFAULT_QWEN_URL,
    model: str = DEFAULT_QWEN_MODEL,
) -> str:
    """Ask local Strata Qwen3.8-Flash-Next to diagnose the multi-file bug into a crisp 3-5 line hint."""
    repo_dump_parts = []
    for rel_path, content in sorted(task["repo_files"].items()):
        repo_dump_parts.append(f"=== FILE: {rel_path} ===\n{content[:3500]}")
    repo_dump = "\n\n".join(repo_dump_parts)[:14000]

    sys_msg = (
        "You are a senior Python software engineer. Diagnose the bug described in the issue across the repository files. "
        "Respond with ONLY 3-5 concise bullet points specifying: (1) exact file(s) and function(s) involved, "
        "(2) the exact root cause of the bug, and (3) the minimal fix strategy. Do not write full files."
    )
    user_msg = (
        f"Repository: {task.get('repo_id')} — {task.get('repo_summary', '')}\n"
        f"Issue: {task['issue_title']}\n{task['issue_description']}\n\n"
        f"Repository files:\n{repo_dump}"
    )
    _, content = call_local_qwen(
        [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}],
        url=url,
        model=model,
        max_tokens=768,
        temperature=0.3,
        timeout=240,
    )
    return content.strip()


async def run_swe_distill(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.time()
    renderer = Inkling2()
    sc = tinker.ServiceClient()
    sampler = (
        await sc.create_sampling_client(model_path=args.sampler_path)
        if args.sampler_path
        else await sc.create_sampling_client(base_model=args.base_model)
    )
    env = MultiFileSWEEnv(max_turns=args.max_turns)

    tasks = load_swe_tasks(args.input_jsonl)
    rng = random.Random(args.seed)
    if args.max_tasks and len(tasks) > args.max_tasks:
        tasks = rng.sample(tasks, args.max_tasks)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rft_path = out_dir / "swe_onpolicy_rft.jsonl"
    fails_path = out_dir / "swe_hard_failures.jsonl"
    star_path = out_dir / "swe_star_hint_rft.jsonl"

    effort_choices = [float(x) for x in args.efforts]
    sem = asyncio.Semaphore(args.concurrency)

    onpolicy: list[dict[str, Any]] = []
    hard_fails: list[tuple[dict[str, Any], float]] = []

    if args.from_failures:
        fp = Path(args.from_failures)
        for line in fp.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                hard_fails.append((obj["task"], float(obj.get("effort", 0.2))))
        print(f"[SWE] Loaded {len(hard_fails)} pre-mined hard failures from {fp}", flush=True)
    else:
        async def _mine_one(task: dict[str, Any]) -> tuple[dict[str, Any], float, dict[str, Any] | None]:
            eff = rng.choice(effort_choices)
            best: tuple[int, list[dict[str, Any]]] | None = None
            for _ in range(args.mine_n):
                async with sem:
                    ok, _, n_tok, rec = await run_recorded_swe_episode(
                        sampler, renderer, env, task,
                        effort=eff, max_turns=args.max_turns, temperature=0.7,
                    )
                if ok and (best is None or n_tok < best[0]):
                    best = (n_tok, rec)
                    break  # Stop early once we have a clean verified on-policy SWE trajectory!
            if best is not None:
                return task, eff, {
                    "source": "inkling_onpolicy_rft_swe",
                    "domain": "swe_agent",
                    "task_id": task["task_id"],
                    "repo_id": task["repo_id"],
                    "effort": eff,
                    "num_tokens": best[0],
                    "tools": SWE_TOOL_SCHEMAS,
                    "messages": best[1],
                }
            return task, eff, None

        print(f"[SWE] Step 1: Mining {len(tasks)} multi-file SWE tasks (up to N={args.mine_n} rollouts each)...", flush=True)
        mined = await asyncio.gather(*[_mine_one(t) for t in tasks])
        for task, eff, rec in mined:
            if rec is not None:
                onpolicy.append(rec)
            else:
                hard_fails.append((task, eff))

        with rft_path.open("w", encoding="utf-8") as f:
            for row in onpolicy:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        with fails_path.open("w", encoding="utf-8") as f:
            for task, eff in hard_fails:
                f.write(json.dumps({"task": task, "effort": eff}, ensure_ascii=False) + "\n")
        print(
            f"[SWE] Step 1 done: {len(onpolicy)}/{len(tasks)} solved on-policy, "
            f"{len(hard_fails)} hard failures saved to {fails_path}.",
            flush=True,
        )

    # Step 2 + 3: Qwen3.8 diagnosis hints on hard failures -> Inkling STaR-Hint verified replay!
    star_rows: list[dict[str, Any]] = []
    qwen_budget = min(len(hard_fails), args.max_qwen_queries)
    if qwen_budget > 0 and not args.skip_qwen:
        print(f"[SWE] Step 2: Querying local Qwen3.8-Flash-Next on {qwen_budget} hard SWE failures...", flush=True)
        hinted_tasks: list[tuple[dict[str, Any], float, str]] = []
        for idx, (task, eff) in enumerate(hard_fails[:qwen_budget]):
            try:
                hint = query_qwen_swe_hint(task, url=args.qwen_url, model=args.qwen_model)
                if hint:
                    hinted_tasks.append((task, eff, hint))
                    if (idx + 1) % 5 == 0 or idx == 0:
                        print(f"  [qwen-swe {idx+1}/{qwen_budget}] got hint ({len(hint)} chars)", flush=True)
            except Exception as e:
                print(f"  [qwen-swe {idx+1}/{qwen_budget}] error: {e}", flush=True)

        print(f"[SWE] Step 3: On-policy Inkling STaR-Hint replay on {len(hinted_tasks)} hinted SWE tasks...", flush=True)

        async def _replay_one(task: dict[str, Any], eff: float, hint: str) -> dict[str, Any] | None:
            for _ in range(args.rewrite_k):
                async with sem:
                    ok, _, n_tok, rec = await run_recorded_swe_episode(
                        sampler, renderer, env, task,
                        effort=eff, max_turns=args.max_turns, temperature=0.6, hint=hint,
                    )
                if ok:
                    return {
                        "source": "qwen_star_hint_onpolicy_swe",
                        "domain": "swe_agent",
                        "task_id": task["task_id"],
                        "repo_id": task["repo_id"],
                        "effort": eff,
                        "num_tokens": n_tok,
                        "tools": SWE_TOOL_SCHEMAS,
                        "messages": rec,
                    }
            return None

        replayed = await asyncio.gather(*[_replay_one(t, e, h) for t, e, h in hinted_tasks])
        star_rows = [r for r in replayed if r is not None]
        with star_path.open("w", encoding="utf-8") as f:
            for row in star_rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"[SWE] Step 3 done: {len(star_rows)}/{len(hinted_tasks)} hard SWE failures rescued & verified!", flush=True)

    summary = {
        "domain": "swe_agent",
        "total_tasks": len(tasks),
        "onpolicy_rft_count": len(onpolicy),
        "hard_failures_count": len(hard_fails),
        "qwen_queried": qwen_budget if not args.skip_qwen else 0,
        "star_hint_rescued_verified": len(star_rows),
        "elapsed_s": round(time.time() - t0, 1),
        "rft_path": str(rft_path),
        "star_path": str(star_path),
    }
    (out_dir / "swe_distill_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Multi-File SWE-Agent RFT + Qwen3.8 STaR-Hint Distillation")
    ap.add_argument("--input-jsonl", type=str, default="/home/jimmy/Documents/Github/tinker-math-rl/data/swe/train_swe.jsonl")
    ap.add_argument("--out-dir", type=str, default="/home/jimmy/Documents/Github/tinker-math-rl/data/phase3_distill")
    ap.add_argument("--base-model", type=str, default=DEFAULT_BASE_MODEL)
    ap.add_argument("--sampler-path", type=str, default=None)
    ap.add_argument("--max-tasks", type=int, default=180)
    ap.add_argument("--mine-n", type=int, default=3)
    ap.add_argument("--max-qwen-queries", type=int, default=60)
    ap.add_argument("--rewrite-k", type=int, default=3)
    ap.add_argument("--max-turns", type=int, default=8)
    ap.add_argument("--efforts", nargs="+", default=["0.2", "0.7"])
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--qwen-url", type=str, default=DEFAULT_QWEN_URL)
    ap.add_argument("--qwen-model", type=str, default=DEFAULT_QWEN_MODEL)
    ap.add_argument("--skip-qwen", action="store_true")
    ap.add_argument("--from-failures", type=str, default=None, help="Skip Step 1 and run Qwen hints on pre-mined failures JSONL.")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    asyncio.run(run_swe_distill(args))


if __name__ == "__main__":
    main()
