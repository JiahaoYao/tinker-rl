"""Async math & agentic-Python benchmark evaluator on Tinker.

Supports:
  - Single-turn math (`--env math`) and multi-turn `bwrap` Python sandbox (`--env agentic_python`)
  - Greedy `pass@1` AND multi-sample `pass@k` + majority-voting `maj@k` (self-consistency)
  - Evaluating either a base model or a saved Tinker LoRA checkpoint (`--model-path tinker://...`)
  - Evaluating with an already-instantiated `SamplingClient` (used inside `async_trainer.py`)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

import tinker
from tml_renderers import chat
from tml_renderers.renderers import Inkling2
from tml_renderers.tinker import token_spans_to_tinker_model_input

from agentic_math_env import AgenticMathPythonEnv
from env import run_episode
from math_grader import extract_answer, grade_answer, mathd_normalize_answer

DEFAULT_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
SYSTEM_INSTRUCTION = "Solve the following math problem step by step. Put your final answer inside \\boxed{}."


def build_prompt(renderer: Inkling2, problem: str, effort: float | None = None) -> tinker.ModelInput:
    messages = chat.MessageList.from_openai_chat_dicts(
        [{"role": "user", "content": f"{problem}\n\n{SYSTEM_INSTRUCTION}"}]
    )
    if effort is not None:
        spans, _ = renderer.render_for_completion_with_effort(messages, effort)
    else:
        spans, _ = renderer.render_for_completion(messages)
    return token_spans_to_tinker_model_input(spans)


def compute_majority_answer(preds: list[str | None]) -> str | None:
    """Self-consistency majority vote over normalized extracted answers."""
    norm_to_raw: dict[str, str] = {}
    counts: Counter[str] = Counter()
    for p in preds:
        if p is None or not str(p).strip():
            continue
        norm = mathd_normalize_answer(p) or str(p).strip()
        counts[norm] += 1
        norm_to_raw.setdefault(norm, p)
    if not counts:
        return None
    best_norm, _ = counts.most_common(1)[0]
    return norm_to_raw[best_norm]


async def eval_single(
    sampler: tinker.SamplingClient,
    renderer: Inkling2,
    item: dict[str, Any],
    idx: int,
    max_tokens: int,
    temperature: float,
    num_samples: int,
    effort: float | None,
    sem: asyncio.Semaphore,
    env_mode: str = "math",
    max_turns: int = 4,
    agentic_env: AgenticMathPythonEnv | None = None,
) -> dict[str, Any]:
    async with sem:
        gold = item["answer"]
        t0 = time.perf_counter()
        samples_out: list[dict[str, Any]] = []

        if env_mode == "agentic_python":
            env = agentic_env or AgenticMathPythonEnv(max_turns=max_turns)
            trajs = await asyncio.gather(
                *[
                    run_episode(
                        sampler=sampler,
                        policy_version=0,
                        renderer=renderer,
                        env=env,
                        task=item,
                        task_id=f"eval_{idx}_{k}",
                        max_tokens=max_tokens,
                        temperature=temperature,
                        effort=effort,
                        max_turns=max_turns,
                    )
                    for k in range(num_samples)
                ]
            )
            for traj in trajs:
                samples_out.append(
                    {
                        "tokens": traj.total_sampled_tokens,
                        "turns": traj.num_turns,
                        "used_python": bool(traj.info.get("used_python", traj.num_turns > 1)),
                        "stop_reason": "length" if traj.truncated else "stop",
                        "pred": traj.extracted_answer,
                        "correct": traj.is_correct,
                    }
                )
        else:
            prompt_mi = build_prompt(renderer, item["problem"], effort=effort)
            params = tinker.SamplingParams(
                max_tokens=max_tokens,
                temperature=temperature,
                stop=renderer.stop(),
            )
            res = await sampler.sample(
                prompt=prompt_mi,
                num_samples=num_samples,
                sampling_params=params,
            )
            for seq in res.sequences:
                text = renderer.tokenizer.decode(seq.tokens)
                pred = extract_answer(text)
                ok = grade_answer(pred, gold)
                samples_out.append(
                    {
                        "tokens": len(seq.tokens),
                        "turns": 1,
                        "used_python": False,
                        "stop_reason": str(seq.stop_reason),
                        "pred": pred,
                        "correct": ok,
                        "text": text,
                    }
                )

        elapsed = time.perf_counter() - t0
        correct_count = sum(1 for s in samples_out if s["correct"])
        maj_pred = compute_majority_answer([s["pred"] for s in samples_out])
        maj_ok = grade_answer(maj_pred, gold)

        return {
            "idx": idx,
            "gold": str(gold),
            "difficulty": item.get("difficulty"),
            "pass_at_1": correct_count / max(1, num_samples),
            "any_correct": correct_count > 0,
            "maj_correct": maj_ok,
            "maj_pred": maj_pred,
            "correct_count": correct_count,
            "num_samples": num_samples,
            "avg_tokens": sum(s["tokens"] for s in samples_out) / max(1, num_samples),
            "avg_turns": sum(s["turns"] for s in samples_out) / max(1, num_samples),
            "tool_use_rate": sum(1 for s in samples_out if s["used_python"]) / max(1, num_samples),
            "truncated_count": sum(1 for s in samples_out if "length" in s["stop_reason"]),
            "elapsed_s": round(elapsed, 2),
            "samples": samples_out,
        }


async def evaluate_benchmark(
    sampler: tinker.SamplingClient,
    renderer: Inkling2,
    dataset_path: Path,
    limit: int | None = None,
    max_tokens: int = 2048,
    temperature: float = 0.0,
    num_samples: int = 1,
    effort: float | None = None,
    concurrency: int = 16,
    out_path: Path | None = None,
    env_mode: str = "math",
    max_turns: int = 4,
) -> dict[str, Any]:
    with open(dataset_path) as f:
        data = json.load(f)
    if limit is not None:
        data = data[:limit]

    sem = asyncio.Semaphore(concurrency)
    agentic_env = AgenticMathPythonEnv(max_turns=max_turns) if env_mode == "agentic_python" else None
    t0 = time.perf_counter()
    tasks = [
        eval_single(
            sampler=sampler,
            renderer=renderer,
            item=item,
            idx=i,
            max_tokens=max_tokens,
            temperature=temperature,
            num_samples=num_samples,
            effort=effort,
            sem=sem,
            env_mode=env_mode,
            max_turns=max_turns,
            agentic_env=agentic_env,
        )
        for i, item in enumerate(data)
    ]
    results = await asyncio.gather(*tasks)
    total_time = time.perf_counter() - t0

    n = len(results)
    mean_acc = sum(r["pass_at_1"] for r in results) / max(1, n)
    pass_at_k = sum(1 for r in results if r["any_correct"]) / max(1, n)
    maj_at_k = sum(1 for r in results if r["maj_correct"]) / max(1, n)
    avg_tok = sum(r["avg_tokens"] for r in results) / max(1, n)
    avg_turns = sum(r["avg_turns"] for r in results) / max(1, n)
    tool_rate = sum(r["tool_use_rate"] for r in results) / max(1, n)
    trunc_rate = sum(r["truncated_count"] for r in results) / max(1, n * num_samples)

    summary = {
        "benchmark": dataset_path.stem,
        "env": env_mode,
        "n": n,
        "num_samples": num_samples,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "effort": effort,
        "mean_acc": round(mean_acc, 4),
        "pass_at_k": round(pass_at_k, 4),
        "maj_at_k": round(maj_at_k, 4),
        "avg_tokens": round(avg_tok, 1),
        "avg_turns": round(avg_turns, 2),
        "tool_use_rate": round(tool_rate, 4),
        "truncated_rate": round(trunc_rate, 4),
        "wall_time_s": round(total_time, 1),
    }

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            json.dump({"summary": summary, "results": results}, f, indent=2)

    return summary


async def _create_eval_sampler(
    service: tinker.ServiceClient,
    base_model: str,
    model_path: str | None,
) -> tinker.SamplingClient:
    """Create a SamplingClient from either a base model or a saved tinker:// checkpoint."""
    if not model_path:
        return await service.create_sampling_client(base_model=base_model)
    try:
        return await service.create_sampling_client(model_path=model_path)
    except Exception:
        # Checkpoints created by save_state() (training weights) can be loaded into a
        # TrainingClient and snapshotted for sampling seamlessly.
        tc = await service.create_training_client_from_state(model_path)
        return await tc.save_weights_and_get_sampling_client()


async def main_async(args: argparse.Namespace) -> None:
    renderer = Inkling2()
    service = tinker.ServiceClient()
    sampler = await _create_eval_sampler(service, args.base_model, args.model_path)

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summaries = []
    for bench in args.benchmarks:
        ds_path = data_dir / f"{bench}.json"
        if not ds_path.exists():
            print(f"[SKIP] {ds_path} not found")
            continue
        out_file = out_dir / f"{args.tag}_{bench}.json"
        print(
            f"Evaluating {bench} (env={args.env}, limit={args.limit}, max_tokens={args.max_tokens}, "
            f"effort={args.effort}, k={args.num_samples}, temp={args.temperature})..."
        )
        summary = await evaluate_benchmark(
            sampler=sampler,
            renderer=renderer,
            dataset_path=ds_path,
            limit=args.limit,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            num_samples=args.num_samples,
            effort=args.effort,
            concurrency=args.concurrency,
            out_path=out_file,
            env_mode=args.env,
            max_turns=args.max_turns,
        )
        summaries.append(summary)
        extra = f", maj@{args.num_samples}={summary['maj_at_k']*100:.1f}%" if args.num_samples > 1 else ""
        if args.env == "agentic_python":
            extra += f", turns={summary['avg_turns']:.2f}, py={summary['tool_use_rate']*100:.0f}%"
        print(
            f"  -> {bench}: acc={summary['mean_acc']*100:.1f}% "
            f"(pass@{args.num_samples}={summary['pass_at_k']*100:.1f}%{extra}), "
            f"avg_tok={summary['avg_tokens']:.0f}, trunc={summary['truncated_rate']*100:.1f}%, "
            f"time={summary['wall_time_s']:.1f}s"
        )

    summary_file = out_dir / f"{args.tag}_summary.json"
    with open(summary_file, "w") as f:
        json.dump(
            {
                "tag": args.tag,
                "env": args.env,
                "base_model": args.base_model,
                "model_path": args.model_path,
                "summaries": summaries,
            },
            f,
            indent=2,
        )
    print(f"\nSaved summary to {summary_file}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate math & agentic benchmarks on Tinker.")
    parser.add_argument("--base-model", default=DEFAULT_MODEL)
    parser.add_argument("--model-path", default=None, help="Optional tinker:// checkpoint path to evaluate.")
    parser.add_argument("--env", choices=["math", "agentic_python"], default="math")
    parser.add_argument("--max-turns", type=int, default=4)
    parser.add_argument("--data-dir", default="/home/jimmy/Documents/Github/tinker-math-rl/data/test")
    parser.add_argument("--out-dir", default="/home/jimmy/Documents/Github/tinker-math-rl/results")
    parser.add_argument("--benchmarks", nargs="+", default=["aime24", "aime25", "aime26", "amc23"])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--num-samples", type=int, default=1)
    parser.add_argument("--effort", type=float, default=0.25, help="Optional Inkling2 thinking effort (0.0 to 1.0).")
    parser.add_argument("--concurrency", type=int, default=15)
    parser.add_argument("--tag", default="eval")
    args = parser.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
