"""Environment & Trajectory abstractions for Async Agentic RL on Tinker.

Supports both single-turn verifiable environments (e.g. competition math, IFEval, single-turn
coding) and multi-turn native tool-use agentic environments (MultiFileSWEEnv, NativeToolCodingEnv,
AgenticMathPythonEnv) with token-exact trajectory tracking so every sampled token retains its
exact rollout logprob and sequence_id (required for PPO/GSPO/CISPO/StableReinforce).
"""

from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass, field
from typing import Any, Protocol

import tinker
from tml_renderers import chat
from tml_renderers.renderers import Inkling2
from tml_renderers.tinker import token_spans_to_tinker_model_input

from math_grader import extract_answer, grade_answer


@dataclass
class Segment:
    """One contiguous span of tokens in a trajectory (either prompt/obs or model-sampled)."""

    kind: str  # "prompt" | "sampled"
    tokens: list[int]
    logprobs: list[float] | None = None
    aux_token_ids: list[list[int]] | None = None  # shape [len(tokens), K] for RSC/SC
    aux_logprobs: list[list[float]] | None = None  # shape [len(tokens), K] for RSC/SC
    sequence_id: str | None = None
    offset: int = 0  # offset within the underlying sequence's prompt or sampled tokens


@dataclass
class Trajectory:
    """A completed single- or multi-turn episode ready for advantage & Datum construction."""

    task_id: str
    policy_version: int
    segments: list[Segment]
    reward: float
    is_correct: bool
    num_turns: int
    total_sampled_tokens: int
    truncated: bool
    extracted_answer: str | None = None
    gold_answer: str | None = None
    info: dict[str, Any] = field(default_factory=dict)


class AgentEnv(Protocol):
    """Protocol for single-turn or multi-turn (including native tool-calling) environments."""

    def initial_messages(self, task: dict[str, Any]) -> list[dict[str, Any]]: ...

    def step(
        self, task: dict[str, Any], decoded_turn: str, turn_idx: int
    ) -> tuple[list[dict[str, Any]] | None, float, bool, dict[str, Any]]:
        """Process one model turn.

        Returns:
            (next_messages_or_None, reward, done, info)
        """
        ...

    def tool_schemas(self, task: dict[str, Any]) -> list[dict[str, Any]] | None:
        """Optional OpenAI-compatible tool definitions to declare via Inkling2 `tool_declare`."""
        return None

    def cleanup(self, task_id: str) -> None:
        """Optional hook to clean up per-episode temp workspaces after an episode ends."""
        return None


class MathSingleTurnEnv:
    """Single-turn competition math environment with verifiable binary reward."""

    def __init__(
        self,
        instruction: str = "Solve the following math problem step by step. Put your final answer inside \\boxed{}.",
        length_penalty_coef: float = 0.0,
        max_tokens: int = 2048,
    ) -> None:
        self.instruction = instruction
        self.length_penalty_coef = length_penalty_coef
        self.max_tokens = max_tokens

    def tool_schemas(self, task: dict[str, Any]) -> list[dict[str, Any]] | None:
        return None

    def cleanup(self, task_id: str) -> None:
        return None

    def initial_messages(self, task: dict[str, Any]) -> list[dict[str, str]]:
        return [{"role": "user", "content": f"{task['problem']}\n\n{self.instruction}"}]

    def step(
        self, task: dict[str, Any], decoded_turn: str, turn_idx: int
    ) -> tuple[list[dict[str, str]] | None, float, bool, dict[str, Any]]:
        pred = extract_answer(decoded_turn)
        gold = task["answer"]
        ok = grade_answer(pred, gold)
        reward = 1.0 if ok else 0.0
        return None, reward, True, {"pred": pred, "gold": str(gold), "is_correct": ok}


def _resolve_effort(task: dict[str, Any], effort: float | None) -> float | None:
    if "effort" in task and task["effort"] is not None:
        return float(task["effort"])
    return float(effort) if effort is not None else None


def _resolve_tools(env: AgentEnv, task: dict[str, Any]) -> list[dict[str, Any]] | None:
    fn = getattr(env, "tool_schemas", None)
    if callable(fn):
        tools = fn(task)
        return tools if tools else None
    return None


def _resolve_max_turns(env: AgentEnv, task: dict[str, Any], max_turns: int) -> int:
    fn = getattr(env, "max_turns_for", None)
    if callable(fn):
        env_turns = int(fn(task))
        return max(1, min(max_turns, env_turns)) if max_turns > 0 else max(1, env_turns)
    return max(1, max_turns)


def _flatten_model_input_tokens(mi: tinker.ModelInput) -> list[int]:
    out: list[int] = []
    for chunk in mi.chunks:
        out.extend(int(t) for t in chunk.tokens)
    return out


async def _cleanup_env(env: AgentEnv, cleanup_key: str) -> None:
    fn_async = getattr(env, "cleanup_async", None)
    if callable(fn_async):
        await fn_async(cleanup_key)
        return
    fn = getattr(env, "cleanup", None)
    if callable(fn):
        fn(cleanup_key)


async def run_episode(
    sampler: tinker.SamplingClient,
    policy_version: int,
    renderer: Inkling2,
    env: AgentEnv,
    task: dict[str, Any],
    task_id: str,
    max_tokens: int = 2048,
    temperature: float = 1.0,
    effort: float | None = 0.25,
    max_turns: int = 1,
    topk_sample_logprobs: int = 0,
    max_total_tokens: int = 24576,
) -> Trajectory:
    """Execute one single- or multi-turn episode against a Tinker SamplingClient.

    Supports:
      - Native Inkling tool declarations (`env.tool_schemas(task)`)
      - Native `role="tool"` turns bridged via `renderer.bridge_to_next_turn(...)` with
        exact `PromptProvenanceSpan` / `SampledProvenanceSpan` alignment for `StableReinforce`
      - Per-episode effort override via `task["effort"]` (Strata grid `{0.0, 0.2, 0.7}` + `0.25`)
      - Total context budget guard (`max_total_tokens`)
      - Guaranteed temp-workspace cleanup via `env.cleanup(...)`
    """
    episode_id = str(task.get("_episode_id") or f"{task_id}__{uuid.uuid4().hex[:10]}")
    ep_task = task if task.get("_episode_id") == episode_id else {**task, "_episode_id": episode_id}

    eff = _resolve_effort(ep_task, effort)
    tools = _resolve_tools(env, ep_task)
    eff_max_turns = _resolve_max_turns(env, ep_task, max_turns)

    try:
        history: list[dict[str, Any]] = env.initial_messages(ep_task)
        history_ml = chat.MessageList.from_openai_chat_dicts(history, tools=tools)
        if eff is not None:
            prompt_spans, _ = renderer.render_for_completion_with_effort(history_ml, eff)
        else:
            prompt_spans, _ = renderer.render_for_completion(history_ml)

        prompt_mi = token_spans_to_tinker_model_input(prompt_spans)
        prompt_tokens = _flatten_model_input_tokens(prompt_mi)
        cur_prompt_len = len(prompt_tokens)

        segments: list[Segment] = []
        pending_prompt_tokens: list[int] = list(prompt_tokens)
        pending_prompt_offset: int = 0
        total_sampled = 0
        truncated = False
        final_reward = 0.0
        final_info: dict[str, Any] = {}
        num_turns = 0

        for turn_idx in range(eff_max_turns):
            remaining_budget = max_total_tokens - cur_prompt_len
            if remaining_budget <= 0:
                truncated = True
                if hasattr(env, "finalize_async"):
                    final_reward, final_info = await env.finalize_async(ep_task)
                elif hasattr(env, "finalize"):
                    final_reward, final_info = env.finalize(ep_task)
                break

            turn_max_tokens = min(max_tokens, remaining_budget)
            params = tinker.SamplingParams(
                max_tokens=turn_max_tokens,
                temperature=temperature,
                stop=renderer.stop(),
            )

            num_turns += 1
            res = await sampler.sample(
                prompt=prompt_mi,
                num_samples=1,
                sampling_params=params,
                topk_sample_logprobs=topk_sample_logprobs,
            )
            seq = res.sequences[0]
            seq_id = getattr(seq, "sequence_id", None)
            sampled_tokens = [int(t) for t in seq.tokens]
            sampled_logprobs = [float(lp) for lp in (seq.logprobs or [0.0] * len(sampled_tokens))]
            tk = getattr(seq, "topk_logprobs_np", None)
            aux_ids = tk.token_ids.tolist() if tk is not None else None
            aux_lps = tk.logprobs.tolist() if tk is not None else None

            # Attach pending prompt/observation tokens to THIS turn's sequence_id & offset
            # (they form the trailing suffix [pending_prompt_offset, cur_prompt_len) of THIS
            # turn's exact request prompt, guaranteeing exact StableReinforce span tiling).
            if pending_prompt_tokens:
                segments.append(
                    Segment(
                        kind="prompt",
                        tokens=pending_prompt_tokens,
                        sequence_id=seq_id,
                        offset=pending_prompt_offset,
                    )
                )
                pending_prompt_tokens = []
            segments.append(
                Segment(
                    kind="sampled",
                    tokens=sampled_tokens,
                    logprobs=sampled_logprobs,
                    aux_token_ids=aux_ids,
                    aux_logprobs=aux_lps,
                    sequence_id=seq_id,
                    offset=0,
                )
            )
            total_sampled += len(sampled_tokens)
            if "length" in str(seq.stop_reason):
                truncated = True

            decoded = renderer.tokenizer.decode(sampled_tokens)
            if hasattr(env, "step_async"):
                next_msgs, reward, done, info = await env.step_async(ep_task, decoded, turn_idx)
            else:
                next_msgs, reward, done, info = env.step(ep_task, decoded, turn_idx)
            final_reward = float(reward)
            final_info = dict(info or {})

            if done or not next_msgs or turn_idx + 1 >= eff_max_turns:
                break

            # Multi-turn token-exact bridging via Inkling2 renderer (supports role="tool" and role="user")
            next_ml = chat.MessageList.from_openai_chat_dicts(next_msgs)
            full_prefix_spans = prompt_spans + [
                chat.TokenSpan(chat.EncodedTextTokenSpan(sampled_tokens))
            ]
            bridged_full, delta_spans, _ = renderer.bridge_to_next_turn(
                full_prefix_spans,
                history_ml,
                next_ml,
            )
            delta_mi = token_spans_to_tinker_model_input(delta_spans)
            delta_tokens = _flatten_model_input_tokens(delta_mi)

            new_prompt_mi = token_spans_to_tinker_model_input(bridged_full)
            new_prompt_len = sum(int(c.length) for c in new_prompt_mi.chunks)

            # Enforce total token budget before committing to another turn
            if new_prompt_len >= max_total_tokens:
                truncated = True
                if hasattr(env, "finalize_async"):
                    final_reward, fin_info = await env.finalize_async(ep_task)
                    final_info = {**final_info, **fin_info, "budget_exhausted": True}
                elif hasattr(env, "finalize"):
                    final_reward, fin_info = env.finalize(ep_task)
                    final_info = {**final_info, **fin_info, "budget_exhausted": True}
                else:
                    final_info["budget_exhausted"] = True
                break

            prompt_spans = bridged_full
            prompt_mi = new_prompt_mi
            cur_prompt_len = new_prompt_len
            # On the next turn, `delta_tokens` occupy [new_prompt_len - len(delta_tokens), new_prompt_len)
            # of the next turn's prompt.
            pending_prompt_tokens = delta_tokens
            pending_prompt_offset = max(0, new_prompt_len - len(delta_tokens))
            history = history + [{"role": "assistant", "content": decoded}] + list(next_msgs)
            history_ml = chat.MessageList.from_openai_chat_dicts(history, tools=tools)

        if eff is not None:
            final_info.setdefault("effort", eff)

        return Trajectory(
            task_id=task_id,
            policy_version=policy_version,
            segments=segments,
            reward=final_reward,
            is_correct=bool(final_info.get("is_correct", False)),
            num_turns=num_turns,
            total_sampled_tokens=total_sampled,
            truncated=truncated,
            extracted_answer=final_info.get("pred"),
            gold_answer=final_info.get("gold"),
            info=final_info,
        )
    finally:
        await _cleanup_env(env, episode_id)


async def sample_group(
    sampler: tinker.SamplingClient,
    policy_version: int,
    renderer: Inkling2,
    env: AgentEnv,
    task: dict[str, Any],
    task_id: str,
    group_size: int = 8,
    max_tokens: int = 2048,
    temperature: float = 1.0,
    effort: float | None = 0.25,
    max_turns: int = 1,
    topk_sample_logprobs: int = 0,
    max_total_tokens: int = 24576,
) -> list[Trajectory]:
    """Sample a group of G trajectories for one task.

    For single-turn tasks (effective `max_turns == 1`), uses a single batched
    `sample(num_samples=G)` call for optimal KV-cache sharing on the Tinker server!
    """
    eff_max_turns = _resolve_max_turns(env, task, max_turns)
    if eff_max_turns > 1:
        return list(
            await asyncio.gather(
                *[
                    run_episode(
                        sampler=sampler,
                        policy_version=policy_version,
                        renderer=renderer,
                        env=env,
                        task=task,
                        task_id=task_id,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        effort=effort,
                        max_turns=eff_max_turns,
                        topk_sample_logprobs=topk_sample_logprobs,
                        max_total_tokens=max_total_tokens,
                    )
                    for _ in range(group_size)
                ]
            )
        )

    eff = _resolve_effort(task, effort)
    tools = _resolve_tools(env, task)
    history = env.initial_messages(task)
    ml = chat.MessageList.from_openai_chat_dicts(history, tools=tools)
    if eff is not None:
        prompt_spans, _ = renderer.render_for_completion_with_effort(ml, eff)
    else:
        prompt_spans, _ = renderer.render_for_completion(ml)

    prompt_mi = token_spans_to_tinker_model_input(prompt_spans)
    prompt_tokens = _flatten_model_input_tokens(prompt_mi)
    capped_max_tokens = max(1, min(max_tokens, max(1, max_total_tokens - len(prompt_tokens))))

    res = await sampler.sample(
        prompt=prompt_mi,
        num_samples=group_size,
        sampling_params=tinker.SamplingParams(
            max_tokens=capped_max_tokens,
            temperature=temperature,
            stop=renderer.stop(),
        ),
        topk_sample_logprobs=topk_sample_logprobs,
    )

    valid_items: list[tuple[Any, list[int], list[float], list[list[int]] | None, list[list[float]] | None, str]] = []
    for seq in res.sequences:
        sampled_tokens = [int(t) for t in seq.tokens]
        if not sampled_tokens:
            continue
        sampled_logprobs = [float(lp) for lp in (seq.logprobs or [0.0] * len(sampled_tokens))]
        tk = getattr(seq, "topk_logprobs_np", None)
        aux_ids = tk.token_ids.tolist() if tk is not None else None
        aux_lps = tk.logprobs.tolist() if tk is not None else None
        decoded = renderer.tokenizer.decode(sampled_tokens)
        valid_items.append((seq, sampled_tokens, sampled_logprobs, aux_ids, aux_lps, decoded))

    if hasattr(env, "step_async"):
        step_results = await asyncio.gather(
            *[env.step_async(task, item[5], 0) for item in valid_items]
        )
    else:
        step_results = [env.step(task, item[5], 0) for item in valid_items]

    trajectories: list[Trajectory] = []
    for (seq, sampled_tokens, sampled_logprobs, aux_ids, aux_lps, _decoded), (_, reward, _, info) in zip(
        valid_items, step_results, strict=True
    ):
        seq_id = getattr(seq, "sequence_id", None)
        truncated = "length" in str(seq.stop_reason)
        info_out = dict(info or {})
        if eff is not None:
            info_out.setdefault("effort", eff)

        trajectories.append(
            Trajectory(
                task_id=task_id,
                policy_version=policy_version,
                segments=[
                    Segment(kind="prompt", tokens=prompt_tokens, sequence_id=seq_id, offset=0),
                    Segment(
                        kind="sampled",
                        tokens=sampled_tokens,
                        logprobs=sampled_logprobs,
                        aux_token_ids=aux_ids,
                        aux_logprobs=aux_lps,
                        sequence_id=seq_id,
                        offset=0,
                    ),
                ],
                reward=float(reward),
                is_correct=bool(info_out.get("is_correct", False)),
                num_turns=1,
                total_sampled_tokens=len(sampled_tokens),
                truncated=truncated,
                extracted_answer=info_out.get("pred"),
                gold_answer=info_out.get("gold"),
                info=info_out,
            )
        )
    return trajectories
