"""Phase 4.0: 16K Context / High-Effort (effort=0.7) Inference Scaling Ceiling Audit.

Evaluates a Tinker model (default: Phase 3 Unified Champion `phase3_p3a_best_s50`) at
`max_tokens=16384`, `effort=0.7` on the high-truncation reasoning benchmarks:
  - OlympiadBench (n=50, greedy pass@1 + optional maj@4)
  - AIME 2025 (n=30, greedy pass@1 + optional maj@4)
  - Minerva Math (n=50, greedy pass@1)
  - Codeforces 1-Turn (n=30, max_tokens=16384)
  - Codeforces Native 4-Turn (n=30, max_tokens=8192/turn, max_total_tokens=32768)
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

REPO_ROOT = Path("/home/jimmy/Documents/Github/tinker-math-rl")
sys.path.insert(0, str(REPO_ROOT / "src"))

from coding_env import CodingSingleTurnEnv, NativeToolCodingEnv, load_code_tasks
from eval_math import evaluate_benchmark
from eval_phase3 import _eval_env_tasks

DEFAULT_BASE_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"


async def run_ceiling_audit(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.time()
    renderer = Inkling2()
    sc = tinker.ServiceClient()
    sampler = (
        await sc.create_sampling_client(model_path=args.model_path)
        if args.model_path
        else await sc.create_sampling_client(base_model=args.base_model)
    )

    out: dict[str, Any] = {
        "label": args.label,
        "model_path": args.model_path or args.base_model,
        "effort": args.effort,
        "max_tokens": args.max_tokens,
        "benchmarks": {},
    }

    # 1. High-effort 16K greedy competition math
    for bench in ("olympiad_bench", "aime25", "minerva"):
        ds_path = REPO_ROOT / "data/test" / f"{bench}.json"
        if not ds_path.is_file():
            continue
        s = await evaluate_benchmark(
            sampler=sampler,
            renderer=renderer,
            dataset_path=ds_path,
            limit=args.math_limit,
            max_tokens=args.max_tokens,
            temperature=0.0,
            num_samples=1,
            effort=args.effort,
            concurrency=args.concurrency,
            out_path=None,
            env_mode="math",
        )
        key = f"math_{bench}_eff{int(round(args.effort*10)):02d}_16k"
        out["benchmarks"][key] = s
        print(
            f"  [CEILING] {key:34s} n={s['n']:3d} acc={s['mean_acc']*100:5.1f}% "
            f"avg_tok={s['avg_tokens']:6.0f} trunc={s['truncated_rate']*100:4.1f}% ({s['wall_time_s']:.0f}s)",
            flush=True,
        )

    # 2. High-effort 16K maj@4 on AIME25 & OlympiadBench
    if args.maj_k > 1:
        for bench in ("aime25", "olympiad_bench"):
            ds_path = REPO_ROOT / "data/test" / f"{bench}.json"
            if not ds_path.is_file():
                continue
            s = await evaluate_benchmark(
                sampler=sampler,
                renderer=renderer,
                dataset_path=ds_path,
                limit=args.math_limit,
                max_tokens=args.max_tokens,
                temperature=0.6,
                num_samples=args.maj_k,
                effort=args.effort,
                concurrency=args.concurrency,
                out_path=None,
                env_mode="math",
            )
            key = f"math_{bench}_eff{int(round(args.effort*10)):02d}_16k_maj{args.maj_k}"
            out["benchmarks"][key] = s
            print(
                f"  [CEILING] {key:34s} n={s['n']:3d} mean={s['mean_acc']*100:5.1f}% "
                f"pass@{args.maj_k}={s['pass_at_k']*100:5.1f}% maj@{args.maj_k}={s['maj_at_k']*100:5.1f}% "
                f"avg_tok={s['avg_tokens']:6.0f} trunc={s['truncated_rate']*100:4.1f}% ({s['wall_time_s']:.0f}s)",
                flush=True,
            )

    # 3. High-effort 16K Codeforces 1t & 4t (8K/turn, 32K total)
    cf_path = REPO_ROOT / "data/code/test/codeforces.json"
    if cf_path.is_file():
        cf_tasks = load_code_tasks(cf_path.parent, [cf_path.stem])[: args.code_limit]
        out["benchmarks"]["codeforces_1t_eff07_16k"] = await _eval_env_tasks(
            sampler,
            renderer,
            CodingSingleTurnEnv(),
            cf_tasks,
            name="codeforces_1t_eff07_16k",
            effort=args.effort,
            max_tokens=args.max_tokens,
            max_turns=1,
            max_total_tokens=args.max_tokens + 4096,
            concurrency=args.concurrency,
        )
        out["benchmarks"]["codeforces_native4t_eff07_32k"] = await _eval_env_tasks(
            sampler,
            renderer,
            NativeToolCodingEnv(max_turns=4),
            cf_tasks,
            name="codeforces_native4t_eff07_32k",
            effort=args.effort,
            max_tokens=8192,
            max_turns=4,
            max_total_tokens=32768,
            concurrency=min(10, args.concurrency),
        )

    out["total_elapsed_s"] = round(time.time() - t0, 1)
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {out_p} (elapsed={out['total_elapsed_s']:.0f}s)", flush=True)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Phase 4.0: 16K / effort=0.7 Ceiling Audit")
    p.add_argument("--label", required=True)
    p.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    p.add_argument("--model-path", default=None)
    p.add_argument("--effort", type=float, default=0.7)
    p.add_argument("--max-tokens", type=int, default=16384)
    p.add_argument("--maj-k", type=int, default=4)
    p.add_argument("--math-limit", type=int, default=50)
    p.add_argument("--code-limit", type=int, default=30)
    p.add_argument("--concurrency", type=int, default=15)
    p.add_argument("--out-json", required=True)
    asyncio.run(run_ceiling_audit(p.parse_args()))


if __name__ == "__main__":
    main()
