"""Async math benchmark evaluator using Tinker SamplingClient + Inkling2 renderer."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from pathlib import Path
from typing import Any

import tinker
from tml_renderers import chat
from tml_renderers.renderers import Inkling2
from tml_renderers.tinker import token_spans_to_tinker_model_input

from math_grader import extract_answer, grade_answer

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
) -> dict[str, Any]:
    async with sem:
        prompt_mi = build_prompt(renderer, item["problem"], effort=effort)
        params = tinker.SamplingParams(
            max_tokens=max_tokens,
            temperature=temperature,
            stop=renderer.stop(),
        )
        t0 = time.perf_counter()
        res = await sampler.sample_async(
            prompt=prompt_mi,
            num_samples=num_samples,
            sampling_params=params,
        )
        elapsed = time.perf_counter() - t0

        gold = item["answer"]
        samples_out = []
        correct_count = 0
        for seq in res.sequences:
            text = renderer.tokenizer.decode(seq.tokens)
            pred = extract_answer(text)
            ok = grade_answer(pred, gold)
            if ok:
                correct_count += 1
            samples_out.append(
                {
                    "tokens": len(seq.tokens),
                    "stop_reason": str(seq.stop_reason),
                    "pred": pred,
                    "correct": ok,
                    "text": text,
                }
            )

        return {
            "idx": idx,
            "gold": str(gold),
            "difficulty": item.get("difficulty"),
            "pass_at_1": correct_count / max(1, num_samples),
            "any_correct": correct_count > 0,
            "correct_count": correct_count,
            "num_samples": num_samples,
            "avg_tokens": sum(s["tokens"] for s in samples_out) / max(1, num_samples),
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
) -> dict[str, Any]:
    with open(dataset_path) as f:
        data = json.load(f)
    if limit is not None:
        data = data[:limit]

    sem = asyncio.Semaphore(concurrency)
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
        )
        for i, item in enumerate(data)
    ]
    results = await asyncio.gather(*tasks)
    total_time = time.perf_counter() - t0

    n = len(results)
    mean_acc = sum(r["pass_at_1"] for r in results) / max(1, n)
    pass_at_k = sum(1 for r in results if r["any_correct"]) / max(1, n)
    avg_tok = sum(r["avg_tokens"] for r in results) / max(1, n)
    trunc_rate = sum(r["truncated_count"] for r in results) / max(1, n * num_samples)

    summary = {
        "benchmark": dataset_path.stem,
        "n": n,
        "num_samples": num_samples,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "effort": effort,
        "mean_acc": round(mean_acc, 4),
        "pass_at_k": round(pass_at_k, 4),
        "avg_tokens": round(avg_tok, 1),
        "truncated_rate": round(trunc_rate, 4),
        "wall_time_s": round(total_time, 1),
    }

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            json.dump({"summary": summary, "results": results}, f, indent=2)

    return summary


async def main_async(args: argparse.Namespace) -> None:
    renderer = Inkling2()
    service = tinker.ServiceClient()
    if args.model_path:
        sampler = await service.create_sampling_client_async(model_path=args.model_path)
    else:
        sampler = await service.create_sampling_client_async(base_model=args.base_model)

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
            f"Evaluating {bench} (limit={args.limit}, max_tokens={args.max_tokens}, "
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
        )
        summaries.append(summary)
        print(
            f"  -> {bench}: acc={summary['mean_acc']*100:.1f}% "
            f"(pass@{args.num_samples}={summary['pass_at_k']*100:.1f}%), "
            f"avg_tok={summary['avg_tokens']:.0f}, trunc={summary['truncated_rate']*100:.1f}%, "
            f"time={summary['wall_time_s']:.1f}s"
        )

    summary_file = out_dir / f"{args.tag}_summary.json"
    with open(summary_file, "w") as f:
        json.dump(
            {
                "tag": args.tag,
                "base_model": args.base_model,
                "model_path": args.model_path,
                "summaries": summaries,
            },
            f,
            indent=2,
        )
    print(f"\nSaved summary to {summary_file}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate math benchmarks on Tinker.")
    parser.add_argument("--base-model", default=DEFAULT_MODEL)
    parser.add_argument("--model-path", default=None, help="Optional Tinker checkpoint path to evaluate.")
    parser.add_argument("--data-dir", default="/home/jimmy/Documents/Github/tinker-math-rl/data/test")
    parser.add_argument("--out-dir", default="/home/jimmy/Documents/Github/tinker-math-rl/results")
    parser.add_argument("--benchmarks", nargs="+", default=["aime24", "aime25", "amc23", "math"])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--num-samples", type=int, default=1)
    parser.add_argument("--effort", type=float, default=None, help="Optional Inkling2 thinking effort (0.0 to 1.0).")
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--tag", default="baseline")
    args = parser.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
