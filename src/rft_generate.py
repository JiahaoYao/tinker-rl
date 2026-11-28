"""On-policy Rejection-Sampling Fine-Tuning (RFT) Trajectory Generator on Tinker.

Samples G completions per hard competition math problem (`deepscaler >= 4.0 + aime`)
from `thinkingmachines/Inkling-2-Mini:peft:65536:free` (or any Tinker checkpoint),
grades every completion with `math_grader`, keeps ONLY the **shortest correct**
non-truncated trajectory per problem, and writes a clean JSONL dataset directly
loadable by `sft_data.py` via `--datasets local:/path/to/rft.jsonl`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import tinker
from tml_renderers.renderers import Inkling2

from curriculum import load_math_tasks
from eval_math import DEFAULT_MODEL, _create_eval_sampler, build_prompt
from math_grader import extract_answer, grade_answer
from sft_data import split_think_and_answer


@dataclass
class RFTCandidate:
    """One decoded candidate completion for rejection-sampling selection."""

    thinking_text: str
    answer_text: str
    pred: str | None
    is_correct: bool
    num_tokens: int
    truncated: bool


def parse_inkling2_completion(decoded: str) -> tuple[str, str]:
    """Extract clean `(thinking_text, answer_text)` from a decoded Inkling2 completion."""
    thinking, answer = split_think_and_answer(decoded)
    for tok in (
        "<|message_model|>",
        "<|content_thinking|>",
        "<|content_text|>",
        "<|end_message|>",
        "<|content_model_end_sampling|>",
    ):
        thinking = thinking.replace(tok, "")
        answer = answer.replace(tok, "")
    return thinking.strip(), answer.strip()


def select_shortest_correct(
    candidates: list[RFTCandidate],
    *,
    require_thinking: bool = True,
    allow_truncated: bool = False,
) -> RFTCandidate | None:
    """Return the shortest valid correct candidate trajectory, or `None` if none qualify."""
    valid = [
        c
        for c in candidates
        if c.is_correct
        and c.answer_text
        and (allow_truncated or not c.truncated)
        and (not require_thinking or bool(c.thinking_text))
    ]
    if not valid:
        return None
    return min(valid, key=lambda c: c.num_tokens)


async def _sample_task_rft(
    sampler: tinker.SamplingClient,
    renderer: Inkling2,
    task: dict[str, Any],
    *,
    group_size: int,
    max_tokens: int,
    temperature: float,
    effort: float | None,
    require_thinking: bool,
    sem: asyncio.Semaphore,
) -> dict[str, Any] | None:
    async with sem:
        prompt_mi = build_prompt(renderer, task["problem"], effort=effort)
        params = tinker.SamplingParams(
            max_tokens=max_tokens,
            temperature=temperature,
            stop=renderer.stop(),
        )
        res = await sampler.sample(
            prompt=prompt_mi,
            num_samples=group_size,
            sampling_params=params,
        )

        gold = task["answer"]
        candidates: list[RFTCandidate] = []
        for seq in res.sequences:
            toks = list(seq.tokens)
            if not toks:
                continue
            decoded = renderer.tokenizer.decode(toks)
            pred = extract_answer(decoded)
            ok = grade_answer(pred, gold)
            thinking, answer = parse_inkling2_completion(decoded)
            truncated = "length" in str(seq.stop_reason)
            candidates.append(
                RFTCandidate(
                    thinking_text=thinking,
                    answer_text=answer,
                    pred=pred,
                    is_correct=ok,
                    num_tokens=len(toks),
                    truncated=truncated,
                )
            )

        best = select_shortest_correct(candidates, require_thinking=require_thinking)
        if best is None:
            return None

        correct_in_group = sum(1 for c in candidates if c.is_correct)
        return {
            "id": str(task["task_id"]),
            "input": str(task["problem"]),
            "reasoning_content": best.thinking_text,
            "answer": best.answer_text,
            "domain": "math",
            "source": str(task.get("source") or "rft"),
            "difficulty": task.get("difficulty"),
            "gold": str(gold),
            "pred": best.pred,
            "num_tokens": best.num_tokens,
            "correct_in_group": correct_in_group,
            "group_size": group_size,
            "effort": effort,
        }


async def generate_rft_dataset(args: argparse.Namespace) -> dict[str, Any]:
    tasks = load_math_tasks(
        Path(args.train_dir),
        args.train_datasets,
        min_difficulty=args.min_difficulty,
        max_difficulty=args.max_difficulty,
        dedup=True,
    )
    rng = random.Random(args.seed)
    rng.shuffle(tasks)

    out_path = Path(args.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    existing_ids: set[str] = set()
    if args.resume and out_path.exists():
        with open(out_path, encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                try:
                    rec = json.loads(s)
                    if "id" in rec:
                        existing_ids.add(str(rec["id"]))
                except Exception:
                    continue
        tasks = [t for t in tasks if str(t["task_id"]) not in existing_ids]
        print(f"  Resuming RFT generation: {len(existing_ids)} existing records skipped")

    if args.max_problems is not None and args.max_problems > 0:
        tasks = tasks[: args.max_problems]

    print(
        f"=== Generating On-Policy RFT Trajectories on Tinker ===\n"
        f"  base_model={args.base_model} model_path={args.model_path}\n"
        f"  datasets={args.train_datasets} (min_diff={args.min_difficulty}, max_diff={args.max_difficulty})\n"
        f"  problems={len(tasks)}, G={args.group_size}, max_tokens={args.max_tokens}, "
        f"effort={args.effort}, temp={args.temperature}, concurrency={args.concurrency}\n"
        f"  out_path={out_path}"
    )

    renderer = Inkling2()
    service = tinker.ServiceClient()
    sampler = await _create_eval_sampler(service, args.base_model, args.model_path)

    sem = asyncio.Semaphore(max(1, args.concurrency))
    mode = "a" if args.resume and out_path.exists() else "w"
    t0 = time.perf_counter()

    processed = 0
    kept = 0
    total_kept_tokens = 0
    errors = 0

    chunk_size = max(args.concurrency * 2, 16)
    with open(out_path, mode, encoding="utf-8") as fout:
        for start in range(0, len(tasks), chunk_size):
            if args.target_examples and kept >= args.target_examples:
                break
            batch = tasks[start : start + chunk_size]
            coros = [
                _sample_task_rft(
                    sampler=sampler,
                    renderer=renderer,
                    task=task,
                    group_size=args.group_size,
                    max_tokens=args.max_tokens,
                    temperature=args.temperature,
                    effort=args.effort,
                    require_thinking=not args.allow_no_thinking,
                    sem=sem,
                )
                for task in batch
            ]
            results = await asyncio.gather(*coros, return_exceptions=True)
            for res in results:
                processed += 1
                if isinstance(res, Exception):
                    errors += 1
                    print(f"  [WARN] RFT sampling error: {res}")
                    continue
                if res is not None:
                    fout.write(json.dumps(res, ensure_ascii=False) + "\n")
                    kept += 1
                    total_kept_tokens += int(res["num_tokens"])
                    if args.target_examples and kept >= args.target_examples:
                        break
            fout.flush()
            dt = time.perf_counter() - t0
            avg_tok = total_kept_tokens / max(1, kept)
            print(
                f"  [RFT {processed}/{len(tasks)}] kept={kept} "
                f"(solve@G={kept/max(1, processed)*100:.1f}%, avg_tok={avg_tok:.0f}, "
                f"err={errors}, elapsed={dt:.1f}s)"
            )

    elapsed = time.perf_counter() - t0
    summary = {
        "out_path": str(out_path),
        "base_model": args.base_model,
        "model_path": args.model_path,
        "train_datasets": args.train_datasets,
        "min_difficulty": args.min_difficulty,
        "group_size": args.group_size,
        "max_tokens": args.max_tokens,
        "effort": args.effort,
        "temperature": args.temperature,
        "processed": processed,
        "kept": kept,
        "existing_skipped": len(existing_ids),
        "solve_at_g": round(kept / max(1, processed), 4),
        "avg_kept_tokens": round(total_kept_tokens / max(1, kept), 1),
        "errors": errors,
        "elapsed_s": round(elapsed, 1),
    }
    summary_path = out_path.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved RFT dataset ({kept} new trajectories) to {out_path}")
    print(f"Load directly in SFT via: --datasets local:{out_path}")
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Generate shortest-correct on-policy RFT trajectories for Inkling2 SFT."
    )
    p.add_argument("--base-model", default=DEFAULT_MODEL)
    p.add_argument("--model-path", default=None, help="Optional tinker:// checkpoint to sample from.")
    p.add_argument("--train-dir", default="/home/jimmy/Documents/Github/tinker-math-rl/data/train")
    p.add_argument("--train-datasets", nargs="+", default=["deepscaler", "aime"])
    p.add_argument("--min-difficulty", type=float, default=4.0)
    p.add_argument("--max-difficulty", type=float, default=None)
    p.add_argument("--max-problems", type=int, default=None, help="Optional cap on problems attempted.")
    p.add_argument("--target-examples", type=int, default=None, help="Optional early stop after N kept trajectories.")
    p.add_argument("-G", "--group-size", type=int, default=4, help="Samples per problem (default 4).")
    p.add_argument("--max-tokens", type=int, default=8192)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--effort", type=float, default=0.5, help="Inkling2 thinking effort level (default 0.5).")
    p.add_argument("--concurrency", type=int, default=16)
    p.add_argument("--allow-no-thinking", action="store_true", default=False)
    p.add_argument("--resume", action="store_true", default=False, help="Append & skip already-saved task IDs.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--out-path",
        default="/home/jimmy/Documents/Github/tinker-math-rl/data/rft/inkling2_hard_rft.jsonl",
    )
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    asyncio.run(generate_rft_dataset(args))


if __name__ == "__main__":
    main()
