"""Unified 5-Axis Evaluation Harness for Phase 3 (Math + Single/Multi-Turn Coding + Multi-File SWE + Fast-Mode/IFEval).

Evaluates any Tinker model (base or fine-tuned sampler checkpoint) across all 5 axes with 0% train/test overlap:
  Axis 1: Multi-File Repo SWE-Agent (`data/swe/test_swe.jsonl`, 40 held-out tasks, native Inkling tools, 8 turns)
  Axis 2: Multi-Turn Native-Tool Coding (`leetcode`, `codeforces`, `bigcodebench_hard`, native tools, 4 turns)
  Axis 3: Single-Turn Coding (`humanevalplus` at effort=0.2 & 0.0, `leetcode`, `codeforces`, `bigcodebench_hard`)
  Axis 4: Competition Math (`amc23`, `aime24`, `aime25`, `aime26`, `minerva`, `olympiad_bench` at effort=0.2; optional maj@4)
  Axis 5: Everyday / Fast Mode (`effort=0.0` `gsm8k` + `ifeval` `data/ifeval/test_ifeval.jsonl`)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any

import tinker
from tml_renderers.renderers import Inkling2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from coding_env import CodingSingleTurnEnv, NativeToolCodingEnv, load_code_tasks
from env import MathSingleTurnEnv, run_episode
from eval_math import evaluate_benchmark
from ifeval_env import IFEvalEnv, load_ifeval_tasks
from real_swe_env import RealRepoSWEEnv, load_real_swe_tasks
from swe_env import MultiFileSWEEnv, load_swe_tasks

DEFAULT_BASE_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
REPO_ROOT = Path("/home/jimmy/Documents/Github/tinker-math-rl")


async def _eval_env_tasks(
    sampler: tinker.SamplingClient,
    renderer: Inkling2,
    env: Any,
    tasks: list[dict[str, Any]],
    *,
    name: str,
    effort: float,
    max_tokens: int,
    max_turns: int,
    max_total_tokens: int = 24576,
    temperature: float = 0.0,
    concurrency: int = 12,
) -> dict[str, Any]:
    sem = asyncio.Semaphore(concurrency)
    t0 = time.time()

    async def _one(idx: int, task: dict[str, Any]) -> dict[str, Any]:
        tid = str(task.get("task_id") or task.get("id") or f"{name}_{idx}")
        async with sem:
            traj = await run_episode(
                sampler=sampler,
                policy_version=0,
                renderer=renderer,
                env=env,
                task=task,
                task_id=tid,
                max_tokens=max_tokens,
                temperature=temperature,
                effort=effort,
                max_turns=max_turns,
                max_total_tokens=max_total_tokens,
            )
        return {
            "task_id": tid,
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
    avg_tok = sum(r["total_sampled_tokens"] for r in rows) / n
    avg_turns = sum(r["num_turns"] for r in rows) / n
    trunc_rate = sum(1 for r in rows if r["truncated"]) / n
    tool_valid_vals = [
        float(r["info"]["tool_valid_rate"])
        for r in rows
        if "tool_valid_rate" in r["info"] and isinstance(r["info"]["tool_valid_rate"], (int, float))
    ]
    summary: dict[str, Any] = {
        "benchmark": name,
        "n": len(rows),
        "effort": effort,
        "max_turns": max_turns,
        "mean_acc": round(acc, 4),
        "avg_tokens": round(avg_tok, 1),
        "avg_turns": round(avg_turns, 2),
        "truncated_rate": round(trunc_rate, 4),
        "elapsed_s": round(time.time() - t0, 1),
    }
    if tool_valid_vals:
        summary["tool_valid_rate"] = round(sum(tool_valid_vals) / len(tool_valid_vals), 4)
    print(
        f"  [EVAL] {name:30s} n={len(rows):3d} eff={effort:g} turns={max_turns} "
        f"acc={acc*100:5.1f}% avg_tok={avg_tok:6.0f} avg_turns={avg_turns:.2f} "
        f"trunc={trunc_rate*100:4.1f}% ({summary['elapsed_s']:.0f}s)",
        flush=True,
    )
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
    axes = set(args.axes)
    results: dict[str, Any] = {
        "label": args.label,
        "model_path": args.model_path or args.base_model,
        "benchmarks": {},
    }

    # Axis 0 (Phase 4): Real-World Open-Source Repo SWE-Agent (held-out GitHub repos, 14 turns, 32K)
    if "real_swe" in axes:
        rs_path = Path(args.real_swe_path) if getattr(args, "real_swe_path", None) else (REPO_ROOT / "data/swe/test_real_swe.jsonl")
        if rs_path.is_file():
            rs_tasks = load_real_swe_tasks(rs_path)[: args.real_swe_limit]
            rs_env = RealRepoSWEEnv(max_turns=args.real_swe_max_turns)
            results["benchmarks"]["real_swe_heldout"] = await _eval_env_tasks(
                sampler, renderer, rs_env, rs_tasks,
                name="real_swe_heldout",
                effort=args.swe_effort,
                max_tokens=2048,
                max_turns=args.real_swe_max_turns,
                max_total_tokens=32768,
                concurrency=args.swe_concurrency,
            )

    # Axis 1: Multi-File Repo SWE-Agent (held-out repos, native tools, 8 turns)
    if "swe" in axes:
        swe_path = Path(args.swe_path) if args.swe_path else (REPO_ROOT / "data/swe/test_swe.jsonl")
        swe_tasks = load_swe_tasks(swe_path)[: args.swe_limit]
        swe_env = MultiFileSWEEnv(max_turns=args.swe_max_turns)
        swe_bench_name = "swe_agent_hard_heldout" if "hard" in swe_path.name else "swe_agent_heldout"
        results["benchmarks"][swe_bench_name] = await _eval_env_tasks(
            sampler, renderer, swe_env, swe_tasks,
            name=swe_bench_name,
            effort=args.swe_effort,
            max_tokens=2048,
            max_turns=args.swe_max_turns,
            max_total_tokens=24576,
            concurrency=args.swe_concurrency,
        )

    # Axis 2: Multi-Turn Native-Tool Algorithm & Library Coding (4 turns)
    if "code_agentic" in axes:
        nc_env = NativeToolCodingEnv(max_turns=4)
        for bname, rel, lim in [
            ("leetcode_native4t", "data/code/test/leetcode.json", args.code_limit),
            ("codeforces_native4t", "data/code/test/codeforces.json", args.code_limit),
            ("bigcodebench_hard_native4t", "data/code/test_bigcodebench_hard.jsonl", args.bcb_limit),
        ]:
            p = REPO_ROOT / rel
            if p.is_file():
                tasks = load_code_tasks(p.parent, [p.stem])[:lim]
                results["benchmarks"][bname] = await _eval_env_tasks(
                    sampler, renderer, nc_env, tasks,
                    name=bname,
                    effort=0.2,
                    max_tokens=4096,
                    max_turns=4,
                    max_total_tokens=20480,
                    concurrency=args.code_concurrency,
                )

    # Axis 3: Single-Turn Coding (effort=0.2 & effort=0.0)
    if "code_single" in axes:
        sc_env = CodingSingleTurnEnv()
        for bname, rel, lim, eff in [
            ("humanevalplus_eff02", "data/code/test/humanevalplus.json", args.he_limit, 0.2),
            ("humanevalplus_eff00", "data/code/test/humanevalplus.json", args.he_limit, 0.0),
            ("leetcode_1t", "data/code/test/leetcode.json", args.code_limit, 0.2),
            ("codeforces_1t", "data/code/test/codeforces.json", args.code_limit, 0.2),
            ("bigcodebench_hard_1t", "data/code/test_bigcodebench_hard.jsonl", args.bcb_limit, 0.2),
        ]:
            p = REPO_ROOT / rel
            if p.is_file():
                tasks = load_code_tasks(p.parent, [p.stem])[:lim]
                results["benchmarks"][bname] = await _eval_env_tasks(
                    sampler, renderer, sc_env, tasks,
                    name=bname,
                    effort=eff,
                    max_tokens=4096 if eff > 0 else 1536,
                    max_turns=1,
                    concurrency=args.code_concurrency,
                )

    # Axis 4: Competition Math (6 benchmarks at effort=0.2, 8K ctx)
    if "math" in axes:
        for bench, lim in [
            ("amc23", 50),
            ("aime24", 30),
            ("aime25", 30),
            ("aime26", 30),
            ("minerva", 50),
            ("olympiad_bench", 50),
        ]:
            p = REPO_ROOT / f"data/test/{bench}.json"
            if p.is_file():
                s = await evaluate_benchmark(
                    sampler=sampler,
                    renderer=renderer,
                    dataset_path=p,
                    limit=min(lim, args.math_limit) if args.math_limit else lim,
                    max_tokens=8192,
                    temperature=0.0,
                    num_samples=1,
                    effort=0.2,
                    concurrency=args.math_concurrency,
                    env_mode="math",
                )
                n_probs = int(s.get("n", s.get("num_problems", 0)))
                results["benchmarks"][f"math_{bench}"] = {
                    "benchmark": f"math_{bench}",
                    "n": n_probs,
                    "effort": 0.2,
                    "mean_acc": round(s["mean_acc"], 4),
                    "avg_tokens": round(s["avg_tokens"], 1),
                    "truncated_rate": round(s["truncated_rate"], 4),
                }
                print(
                    f"  [EVAL] {'math_' + bench:30s} n={n_probs:3d} eff=0.2 "
                    f"acc={s['mean_acc']*100:5.1f}% avg_tok={s['avg_tokens']:6.0f} "
                    f"trunc={s['truncated_rate']*100:4.1f}%",
                    flush=True,
                )

    # Axis 5: Everyday / Fast Mode (effort=0.0 GSM8K + IFEval at 0.0 & 0.2)
    if "fast" in axes:
        if_env = IFEvalEnv()
        if_tasks = load_ifeval_tasks(REPO_ROOT / "data/ifeval/test_ifeval.jsonl")[: args.ifeval_limit]
        results["benchmarks"]["ifeval_eff00"] = await _eval_env_tasks(
            sampler, renderer, if_env, if_tasks,
            name="ifeval_eff00", effort=0.0, max_tokens=1024, max_turns=1, concurrency=16,
        )
        results["benchmarks"]["ifeval_eff02"] = await _eval_env_tasks(
            sampler, renderer, if_env, if_tasks,
            name="ifeval_eff02", effort=0.2, max_tokens=2048, max_turns=1, concurrency=16,
        )
        gsm_p = REPO_ROOT / "data/test/gsm8k.json"
        if gsm_p.is_file():
            s = await evaluate_benchmark(
                sampler=sampler, renderer=renderer, dataset_path=gsm_p,
                limit=60, max_tokens=1024, temperature=0.0, num_samples=1,
                effort=0.0, concurrency=16, env_mode="math",
            )
            n_gsm = int(s.get("n", s.get("num_problems", 0)))
            results["benchmarks"]["gsm8k_eff00"] = {
                "benchmark": "gsm8k_eff00",
                "n": n_gsm,
                "effort": 0.0,
                "mean_acc": round(s["mean_acc"], 4),
                "avg_tokens": round(s["avg_tokens"], 1),
                "truncated_rate": round(s["truncated_rate"], 4),
            }
            print(
                f"  [EVAL] {'gsm8k_eff00':30s} n={n_gsm:3d} eff=0 "
                f"acc={s['mean_acc']*100:5.1f}% avg_tok={s['avg_tokens']:6.0f}",
                flush=True,
            )

    # Aggregate summary scores
    bm = results["benchmarks"]
    math_keys = [k for k in bm if k.startswith("math_")]
    if math_keys:
        results["math_6bench_avg"] = round(sum(bm[k]["mean_acc"] for k in math_keys) / len(math_keys), 4)
    if "leetcode_1t" in bm and "codeforces_1t" in bm:
        results["code_hard_1t_avg"] = round((bm["leetcode_1t"]["mean_acc"] + bm["codeforces_1t"]["mean_acc"]) / 2, 4)
    if "leetcode_native4t" in bm and "codeforces_native4t" in bm:
        results["code_hard_native4t_avg"] = round(
            (bm["leetcode_native4t"]["mean_acc"] + bm["codeforces_native4t"]["mean_acc"]) / 2, 4
        )
    if "swe_agent_heldout" in bm:
        results["swe_agent_acc"] = bm["swe_agent_heldout"]["mean_acc"]
    if "swe_agent_hard_heldout" in bm:
        results["swe_agent_hard_acc"] = bm["swe_agent_hard_heldout"]["mean_acc"]
    if "real_swe_heldout" in bm:
        results["real_swe_acc"] = bm["real_swe_heldout"]["mean_acc"]
    results["total_elapsed_s"] = round(time.time() - t0, 1)

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\n=== 5-AXIS SUMMARY ===")
    print(json.dumps({k: v for k, v in results.items() if k != "benchmarks"}, indent=2), flush=True)
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 3 Unified 5-Axis Evaluation Suite")
    ap.add_argument("--label", type=str, required=True)
    ap.add_argument("--model-path", type=str, default=None, help="Tinker sampler checkpoint path (None = base)")
    ap.add_argument("--base-model", type=str, default=DEFAULT_BASE_MODEL)
    ap.add_argument("--axes", nargs="+", default=["swe", "code_agentic", "code_single", "math", "fast"])
    ap.add_argument("--swe-path", type=str, default=None, help="Path to SWE test JSONL (default: data/swe/test_swe.jsonl)")
    ap.add_argument("--real-swe-path", type=str, default=None, help="Path to Real-World OSS SWE test JSONL")
    ap.add_argument("--real-swe-limit", type=int, default=44)
    ap.add_argument("--real-swe-max-turns", type=int, default=14)
    ap.add_argument("--swe-effort", type=float, default=0.2)
    ap.add_argument("--swe-limit", type=int, default=40)
    ap.add_argument("--swe-max-turns", type=int, default=8)
    ap.add_argument("--swe-concurrency", type=int, default=8)
    ap.add_argument("--code-limit", type=int, default=30)
    ap.add_argument("--bcb-limit", type=int, default=40)
    ap.add_argument("--he-limit", type=int, default=50)
    ap.add_argument("--code-concurrency", type=int, default=10)
    ap.add_argument("--math-limit", type=int, default=0)
    ap.add_argument("--math-concurrency", type=int, default=16)
    ap.add_argument("--ifeval-limit", type=int, default=60)
    ap.add_argument("--out-json", type=str, required=True)
    args = ap.parse_args()
    asyncio.run(run_all(args))


if __name__ == "__main__":
    main()
