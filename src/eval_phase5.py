"""Phase 5 Unified Cloud Evaluation Harness (`src/eval_phase5.py`).

Evaluates any Tinker model (Base, v4-Frontier, v5-Apex, v5-Pi-Terminal, v5-Research-Data,
v5-FastQuant) across all 5 NEW held-out Phase 5 benchmark suites (0% train/test overlap):
  1. `long_context`     (`data/long_context/test_long_context.jsonl`, n=48, 11.6K-25.9K tok, 4 families)
  2. `real_swe_v5_hard` (`data/swe/test_real_swe_v5_hard.jsonl`, n=30, 3 NEW unseen OSS repos, 16 turns)
  3. `pi_terminal`      (`data/pi_agent/test_pi_terminal.jsonl`, n=48, exact `pi` CLI tools, 14 turns)
  4. `research_data`    (`data/research_data/test_research_data.jsonl`, n=48, 5 analytics/research families, 10 turns)
  5. `fast_quant`       (`data/fast_quant/test_fast_quant.jsonl`, n=60, 100% effort=0.0 step-by-step arith + IFEval + code)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import tinker
from tml_renderers.renderers import Inkling2

REPO_ROOT = Path("/home/jimmy/Documents/Github/tinker-math-rl")
sys.path.insert(0, str(REPO_ROOT / "src"))

from env import run_episode  # noqa: E402
from fast_quant_env import FastQuantEnv, load_fast_quant_tasks  # noqa: E402
from long_context_env import LongContextEnv, load_long_context_tasks  # noqa: E402
from pi_terminal_env import PiTerminalEnv, load_pi_terminal_tasks  # noqa: E402
from real_swe_env import RealRepoSWEEnv, load_real_swe_tasks  # noqa: E402
from research_data_env import ResearchDataEnv, load_research_data_tasks  # noqa: E402

DEFAULT_BASE_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"


async def _eval_suite(
    sampler: tinker.SamplingClient,
    renderer: Inkling2,
    env: Any,
    tasks: list[dict[str, Any]],
    *,
    name: str,
    effort: float,
    max_tokens: int,
    max_turns: int,
    max_total_tokens: int,
    concurrency: int = 8,
    group_key: str | None = None,
) -> dict[str, Any]:
    sem = asyncio.Semaphore(concurrency)
    t0 = time.time()

    async def _one(idx: int, task: dict[str, Any]) -> dict[str, Any]:
        tid = str(task.get("task_id") or f"{name}_{idx}")
        async with sem:
            traj = await run_episode(
                sampler=sampler,
                policy_version=0,
                renderer=renderer,
                env=env,
                task=task,
                task_id=tid,
                max_tokens=max_tokens,
                temperature=0.0,
                effort=effort,
                max_turns=max_turns,
                max_total_tokens=max_total_tokens,
            )
        grp = str(task.get(group_key) or task.get("kind") or task.get("family") or "all") if group_key else "all"
        return {
            "task_id": tid,
            "group": grp,
            "is_correct": bool(traj.is_correct),
            "reward": float(traj.reward),
            "num_turns": int(traj.num_turns),
            "total_sampled_tokens": int(traj.total_sampled_tokens),
            "truncated": bool(traj.truncated),
            "info": {
                k: v
                for k, v in (traj.info or {}).items()
                if isinstance(v, (int, float, bool, str, type(None)))
            },
        }

    rows = await asyncio.gather(*[_one(i, t) for i, t in enumerate(tasks)])
    n = max(1, len(rows))
    acc = sum(1 for r in rows if r["is_correct"]) / n
    mean_reward = sum(r["reward"] for r in rows) / n
    avg_tok = sum(r["total_sampled_tokens"] for r in rows) / n
    avg_turns = sum(r["num_turns"] for r in rows) / n
    trunc_rate = sum(1 for r in rows if r["truncated"]) / n
    tool_valid_vals = [
        float(r["info"]["tool_valid_rate"])
        for r in rows
        if "tool_valid_rate" in r["info"] and isinstance(r["info"]["tool_valid_rate"], (int, float))
    ]

    by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_group[r["group"]].append(r)
    breakdown = {
        g: {
            "n": len(gr),
            "mean_acc": round(sum(1 for x in gr if x["is_correct"]) / max(1, len(gr)), 4),
            "mean_reward": round(sum(x["reward"] for x in gr) / max(1, len(gr)), 4),
            "avg_tokens": round(sum(x["total_sampled_tokens"] for x in gr) / max(1, len(gr)), 1),
        }
        for g, gr in sorted(by_group.items())
    }

    summary: dict[str, Any] = {
        "benchmark": name,
        "n": len(rows),
        "effort": effort,
        "max_turns": max_turns,
        "mean_acc": round(acc, 4),
        "mean_reward": round(mean_reward, 4),
        "avg_tokens": round(avg_tok, 1),
        "avg_turns": round(avg_turns, 2),
        "truncated_rate": round(trunc_rate, 4),
        "elapsed_s": round(time.time() - t0, 1),
        "breakdown": breakdown,
    }
    if tool_valid_vals:
        summary["tool_valid_rate"] = round(sum(tool_valid_vals) / len(tool_valid_vals), 4)
    print(
        f"  [P5-EVAL] {name:22s} n={len(rows):2d} eff={effort:g} acc={acc*100:5.1f}% "
        f"rew={mean_reward:.3f} tok={avg_tok:5.0f} turns={avg_turns:.2f} trunc={trunc_rate*100:4.1f}% "
        f"({summary['elapsed_s']:.0f}s)",
        flush=True,
    )
    for g, gs in breakdown.items():
        if len(breakdown) > 1:
            print(f"            └─ {g:22s} n={gs['n']:2d} acc={gs['mean_acc']*100:5.1f}% rew={gs['mean_reward']:.3f} tok={gs['avg_tokens']:.0f}", flush=True)
    return summary


async def run_all(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.time()
    renderer = Inkling2()
    sc = tinker.ServiceClient()
    sampler = (
        await sc.create_sampling_client(model_path=args.model_path)
        if args.model_path
        else await sc.create_sampling_client(base_model=args.base_model)
    )
    suites = set(args.suites)
    results: dict[str, Any] = {
        "label": args.label,
        "model_path": args.model_path or args.base_model,
        "benchmarks": {},
    }

    if "long_context" in suites:
        tasks = load_long_context_tasks(REPO_ROOT / "data/long_context/test_long_context.jsonl")[: args.limit]
        results["benchmarks"]["long_context"] = await _eval_suite(
            sampler, renderer, LongContextEnv(), tasks,
            name="long_context", effort=args.effort, max_tokens=2048, max_turns=1,
            max_total_tokens=40960, concurrency=args.concurrency, group_key="family",
        )

    if "real_swe_v5_hard" in suites:
        tasks = load_real_swe_tasks(REPO_ROOT / "data/swe/test_real_swe_v5_hard.jsonl")[: args.limit]
        results["benchmarks"]["real_swe_v5_hard"] = await _eval_suite(
            sampler, renderer, RealRepoSWEEnv(max_turns=16), tasks,
            name="real_swe_v5_hard", effort=args.effort, max_tokens=2048, max_turns=16,
            max_total_tokens=36864, concurrency=min(args.concurrency, 8), group_key="repo_slug",
        )

    if "pi_terminal" in suites:
        tasks = load_pi_terminal_tasks(REPO_ROOT / "data/pi_agent/test_pi_terminal.jsonl")[: args.limit]
        results["benchmarks"]["pi_terminal"] = await _eval_suite(
            sampler, renderer, PiTerminalEnv(real_swe_max_turns=14, terminal_max_turns=10), tasks,
            name="pi_terminal", effort=args.effort, max_tokens=2048, max_turns=14,
            max_total_tokens=32768, concurrency=min(args.concurrency, 8), group_key="archetype",
        )

    if "research_data" in suites:
        tasks = load_research_data_tasks(REPO_ROOT / "data/research_data/test_research_data.jsonl")[: args.limit]
        results["benchmarks"]["research_data"] = await _eval_suite(
            sampler, renderer, ResearchDataEnv(max_turns=10), tasks,
            name="research_data", effort=args.effort, max_tokens=2048, max_turns=10,
            max_total_tokens=32768, concurrency=min(args.concurrency, 8), group_key="family",
        )

    if "fast_quant" in suites:
        tasks = load_fast_quant_tasks(REPO_ROOT / "data/fast_quant/test_fast_quant.jsonl")[: args.limit]
        results["benchmarks"]["fast_quant"] = await _eval_suite(
            sampler, renderer, FastQuantEnv(), tasks,
            name="fast_quant", effort=0.0, max_tokens=1024, max_turns=1,
            max_total_tokens=4096, concurrency=min(args.concurrency, 12), group_key="kind",
        )

    bm = results["benchmarks"]
    if bm:
        results["phase5_macro_avg"] = round(sum(v["mean_acc"] for v in bm.values()) / len(bm), 4)
    results["total_elapsed_s"] = round(time.time() - t0, 1)

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {out_p} | macro_avg={results.get('phase5_macro_avg', 0)*100:.2f}% ({results['total_elapsed_s']:.0f}s)", flush=True)
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 5 Unified Cloud Evaluation Suite")
    ap.add_argument("--label", required=True)
    ap.add_argument("--model-path", default=None)
    ap.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    ap.add_argument(
        "--suites",
        nargs="+",
        default=["long_context", "real_swe_v5_hard", "pi_terminal", "research_data", "fast_quant"],
    )
    ap.add_argument("--effort", type=float, default=0.2)
    ap.add_argument("--limit", type=int, default=60)
    ap.add_argument("--concurrency", type=int, default=10)
    ap.add_argument("--out-json", required=True)
    asyncio.run(run_all(ap.parse_args()))


if __name__ == "__main__":
    main()
