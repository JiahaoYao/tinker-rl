"""Async Coding & Agentic-Coding Benchmark Evaluator on Tinker.

Evaluates a base model or saved `tinker://` checkpoint on coding benchmarks
(`humanevalplus`, `leetcode`, `codeforces`, `livecodebench`, etc.) inside our
bubblewrap (`bwrap`) sandbox, reporting:
  - `pass@1` (`mean_acc`), `pass@k` (empirical & unbiased)
  - `avg_tokens`, `avg_turns`, `truncated_rate`
  - `syntax_error_rate`, `indentation_error_rate`, `no_code_rate`, `timeout_rate`
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import time
from pathlib import Path
from typing import Any

import tinker
from tml_renderers.renderers import Inkling2

from coding_env import (
    CodingMultiTurnEnv,
    CodingSingleTurnEnv,
    load_code_tasks,
)
from env import run_episode, sample_group
from eval_math import DEFAULT_MODEL, _create_eval_sampler
from sandbox import PythonSandbox


def unbiased_pass_at_k(n: int, c: int, k: int) -> float:
    """Standard Codex unbiased pass@k estimator."""
    if n < k or k <= 0:
        return 1.0 if c > 0 else 0.0
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


async def eval_single_code(
    sampler: tinker.SamplingClient,
    renderer: Inkling2,
    item: dict[str, Any],
    idx: int,
    *,
    env: CodingSingleTurnEnv | CodingMultiTurnEnv,
    env_mode: str,
    max_tokens: int,
    temperature: float,
    num_samples: int,
    effort: float | None,
    max_turns: int,
    sem: asyncio.Semaphore,
) -> dict[str, Any]:
    async with sem:
        t0 = time.perf_counter()
        if env_mode == "agentic_coding":
            trajs = list(
                await asyncio.gather(
                    *[
                        run_episode(
                            sampler=sampler,
                            policy_version=0,
                            renderer=renderer,
                            env=env,
                            task=item,
                            task_id=f"code_eval_{idx}_{k}",
                            max_tokens=max_tokens,
                            temperature=temperature,
                            effort=effort,
                            max_turns=max_turns,
                        )
                        for k in range(num_samples)
                    ]
                )
            )
        else:
            trajs = await sample_group(
                sampler=sampler,
                policy_version=0,
                renderer=renderer,
                env=env,
                task=item,
                task_id=f"code_eval_{idx}",
                group_size=num_samples,
                max_tokens=max_tokens,
                temperature=temperature,
                effort=effort,
                max_turns=1,
            )

        elapsed = time.perf_counter() - t0
        samples_out: list[dict[str, Any]] = []
        for traj in trajs:
            info = traj.info or {}
            samples_out.append(
                {
                    "tokens": traj.total_sampled_tokens,
                    "turns": traj.num_turns,
                    "truncated": traj.truncated,
                    "correct": traj.is_correct,
                    "reward": traj.reward,
                    "syntax_error": bool(info.get("syntax_error", False)),
                    "indentation_error": bool(info.get("indentation_error", False)),
                    "no_code": bool(info.get("no_code", False)),
                    "timed_out": bool(info.get("timed_out", False)),
                    "test_kind": info.get("test_kind", ""),
                    "feedback": str(info.get("feedback", ""))[:400],
                }
            )

        n_s = max(1, len(samples_out))
        correct_count = sum(1 for s in samples_out if s["correct"])
        return {
            "idx": idx,
            "task_id": item.get("task_id", f"task_{idx}"),
            "pass_at_1": correct_count / n_s,
            "pass_at_k_unbiased": unbiased_pass_at_k(len(samples_out), correct_count, num_samples),
            "any_correct": correct_count > 0,
            "correct_count": correct_count,
            "num_samples": len(samples_out),
            "avg_tokens": sum(s["tokens"] for s in samples_out) / n_s,
            "avg_turns": sum(s["turns"] for s in samples_out) / n_s,
            "truncated_count": sum(1 for s in samples_out if s["truncated"]),
            "syntax_error_count": sum(1 for s in samples_out if s["syntax_error"]),
            "indentation_error_count": sum(1 for s in samples_out if s["indentation_error"]),
            "no_code_count": sum(1 for s in samples_out if s["no_code"]),
            "timeout_count": sum(1 for s in samples_out if s["timed_out"]),
            "elapsed_s": round(elapsed, 2),
            "samples": samples_out,
        }


async def evaluate_code_benchmark(
    sampler: tinker.SamplingClient,
    renderer: Inkling2,
    dataset_path: Path,
    limit: int | None = None,
    max_tokens: int = 4096,
    temperature: float = 0.0,
    num_samples: int = 1,
    effort: float | None = 0.25,
    concurrency: int = 12,
    out_path: Path | None = None,
    env_mode: str = "coding",
    max_turns: int = 3,
    sandbox_timeout_s: float = 10.0,
    sandbox_max_memory_mb: int = 512,
    sandbox_max_concurrent: int = 12,
) -> dict[str, Any]:
    """Evaluate a coding benchmark JSON file using bubblewrap test execution."""
    tasks_data = load_code_tasks(
        dataset_path.parent,
        [dataset_path.stem],
        dedup=False,
    )
    if limit is not None:
        tasks_data = tasks_data[:limit]

    sandbox = PythonSandbox(
        timeout_s=sandbox_timeout_s,
        max_memory_mb=sandbox_max_memory_mb,
        max_concurrent=sandbox_max_concurrent,
    )
    if env_mode == "agentic_coding":
        env: CodingSingleTurnEnv | CodingMultiTurnEnv = CodingMultiTurnEnv(
            sandbox=sandbox,
            max_turns=max_turns,
        )
    else:
        env = CodingSingleTurnEnv(sandbox=sandbox)

    sem = asyncio.Semaphore(concurrency)
    t0 = time.perf_counter()
    results = await asyncio.gather(
        *[
            eval_single_code(
                sampler=sampler,
                renderer=renderer,
                item=item,
                idx=i,
                env=env,
                env_mode=env_mode,
                max_tokens=max_tokens,
                temperature=temperature,
                num_samples=num_samples,
                effort=effort,
                max_turns=max_turns,
                sem=sem,
            )
            for i, item in enumerate(tasks_data)
        ]
    )
    total_time = time.perf_counter() - t0

    n = len(results)
    total_samples = max(1, sum(r["num_samples"] for r in results))
    pass_at_1 = sum(r["pass_at_1"] for r in results) / max(1, n)
    pass_at_k = sum(1 for r in results if r["any_correct"]) / max(1, n)
    pass_at_k_unb = sum(r["pass_at_k_unbiased"] for r in results) / max(1, n)
    avg_tok = sum(r["avg_tokens"] for r in results) / max(1, n)
    avg_turns = sum(r["avg_turns"] for r in results) / max(1, n)
    trunc_rate = sum(r["truncated_count"] for r in results) / total_samples
    syntax_err_rate = sum(r["syntax_error_count"] for r in results) / total_samples
    indent_err_rate = sum(r["indentation_error_count"] for r in results) / total_samples
    no_code_rate = sum(r["no_code_count"] for r in results) / total_samples
    timeout_rate = sum(r["timeout_count"] for r in results) / total_samples

    summary = {
        "benchmark": dataset_path.stem,
        "env": env_mode,
        "n": n,
        "num_samples": num_samples,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "effort": effort,
        "mean_acc": round(pass_at_1, 4),
        "pass_at_1": round(pass_at_1, 4),
        "pass_at_k": round(pass_at_k, 4),
        "pass_at_k_unbiased": round(pass_at_k_unb, 4),
        "avg_tokens": round(avg_tok, 1),
        "avg_turns": round(avg_turns, 2),
        "truncated_rate": round(trunc_rate, 4),
        "syntax_error_rate": round(syntax_err_rate, 4),
        "indentation_error_rate": round(indent_err_rate, 4),
        "no_code_rate": round(no_code_rate, 4),
        "timeout_rate": round(timeout_rate, 4),
        "wall_time_s": round(total_time, 1),
    }

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({"summary": summary, "results": results}, f, indent=2)

    return summary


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
        summary = await evaluate_code_benchmark(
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
            sandbox_timeout_s=args.sandbox_timeout,
            sandbox_max_memory_mb=args.sandbox_memory_mb,
            sandbox_max_concurrent=args.sandbox_concurrency,
        )
        summaries.append(summary)
        turns_str = f", turns={summary['avg_turns']:.2f}" if args.env == "agentic_coding" else ""
        print(
            f"  -> {bench}: pass@1={summary['pass_at_1']*100:.1f}% "
            f"(pass@{args.num_samples}={summary['pass_at_k']*100:.1f}%), "
            f"avg_tok={summary['avg_tokens']:.0f}{turns_str}, "
            f"trunc={summary['truncated_rate']*100:.1f}%, "
            f"syntax_err={summary['syntax_error_rate']*100:.1f}%, "
            f"indent_err={summary['indentation_error_rate']*100:.1f}%, "
            f"no_code={summary['no_code_rate']*100:.1f}%, "
            f"time={summary['wall_time_s']:.1f}s"
        )

    summary_file = out_dir / f"{args.tag}_summary.json"
    with open(summary_file, "w", encoding="utf-8") as f:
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
    parser = argparse.ArgumentParser(description="Evaluate coding benchmarks on Tinker using bwrap.")
    parser.add_argument("--base-model", default=DEFAULT_MODEL)
    parser.add_argument("--model-path", default=None, help="Optional tinker:// checkpoint path to evaluate.")
    parser.add_argument("--env", choices=["coding", "agentic_coding"], default="coding")
    parser.add_argument("--max-turns", type=int, default=3)
    parser.add_argument("--data-dir", default="/home/jimmy/Documents/Github/tinker-math-rl/data/code/test")
    parser.add_argument("--out-dir", default="/home/jimmy/Documents/Github/tinker-math-rl/results")
    parser.add_argument("--benchmarks", nargs="+", default=["humanevalplus", "leetcode"])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--num-samples", type=int, default=1)
    parser.add_argument("--effort", type=float, default=0.25, help="Optional Inkling2 thinking effort (0.0 to 1.0).")
    parser.add_argument("--concurrency", type=int, default=12)
    parser.add_argument("--sandbox-timeout", type=float, default=10.0)
    parser.add_argument("--sandbox-memory-mb", type=int, default=512)
    parser.add_argument("--sandbox-concurrency", type=int, default=12)
    parser.add_argument("--tag", default="eval_code")
    args = parser.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
