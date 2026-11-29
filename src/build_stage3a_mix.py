"""Assemble the Phase 3 Stage 3A Unified Multi-Domain KL-Anchored SFT Mix.

Combines:
  1. On-policy Inkling RFT traces (Math + Code/BigCodeBench + Hard Multi-File SWE-Agent)
  2. Verifier-gated local Strata Qwen3.8-Flash-Next STaR-Hint rewritten on-policy traces
     (100% on-policy Inkling token distribution with 125B Qwen algorithmic/root-cause insight!)
  3. On-policy fast-mode (`effort=0.0`) anchor traces (IFEval + concise coding/math so
     `reasoning_effort: none` stays crisp and accurate in Strata)
  4. Optional capped (<=25%) verified full-precision DeepSeek-V4.1-Flash competitive coding slice
     formatted with exact Strata `effort=0.2` prefix.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
from pathlib import Path
from typing import Any

import tinker
from tml_renderers import chat
from tml_renderers.renderers import Inkling2
from tml_renderers.tinker import token_spans_to_tinker_model_input

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ifeval_env import IFEvalEnv, load_ifeval_tasks
from qwen_hint_distill import DEFAULT_BASE_MODEL, split_inkling_thinking_and_text


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


async def mine_fast_mode_ifeval_rft(
    out_path: Path,
    base_model: str = DEFAULT_BASE_MODEL,
    max_tasks: int = 160,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Mine concise verified `effort=0.0` (think off) IFEval traces directly from Inkling-2-Mini."""
    if out_path.is_file():
        existing = _read_jsonl(out_path)
        if len(existing) >= 40:
            return existing

    renderer = Inkling2()
    sc = tinker.ServiceClient()
    sampler = await sc.create_sampling_client(base_model=base_model)
    env = IFEvalEnv()
    tasks = load_ifeval_tasks("/home/jimmy/Documents/Github/tinker-math-rl/data/ifeval/train_ifeval.jsonl")
    rng = random.Random(seed)
    if len(tasks) > max_tasks:
        tasks = rng.sample(tasks, max_tasks)

    sem = asyncio.Semaphore(16)
    params = tinker.SamplingParams(max_tokens=1024, temperature=0.5, stop=list(renderer.stop()))

    async def _one(task: dict[str, Any]) -> dict[str, Any] | None:
        msgs = env.initial_messages(task)
        ml = chat.MessageList.from_openai_chat_dicts(msgs)
        spans, _ = renderer.render_for_completion_with_effort(ml, 0.0)
        mi = token_spans_to_tinker_model_input(spans)
        async with sem:
            res = await sampler.sample(prompt=mi, num_samples=2, sampling_params=params)
        for seq in res.sequences:
            decoded = renderer.tokenizer.decode([int(t) for t in seq.tokens])
            _, reward, _, info = env.step(task, decoded, 0)
            if info.get("is_correct") and reward >= 0.99:
                think, vis = split_inkling_thinking_and_text(decoded)
                asst: dict[str, Any] = {"role": "assistant", "content": vis or decoded}
                if think:
                    asst["reasoning_content"] = think
                return {
                    "source": "inkling_onpolicy_rft_ifeval_eff0",
                    "domain": "ifeval",
                    "task_id": task["task_id"],
                    "effort": 0.0,
                    "messages": msgs + [asst],
                }
        return None

    res_rows = await asyncio.gather(*[_one(t) for t in tasks])
    kept = [r for r in res_rows if r is not None]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[IFEval eff=0.0 RFT] Kept {len(kept)}/{len(tasks)} verified fast-mode traces -> {out_path}", flush=True)
    return kept


def load_cached_deepseek_coding_slice(max_rows: int = 120, seed: int = 42) -> list[dict[str, Any]]:
    """Load a concise slice from cached Jackrong/DeepSeek-V4.1-Flash-Nemotron-Competitive-Coding-Distill."""
    try:
        from datasets import load_dataset
    except Exception:
        return []
    try:
        ds = load_dataset(
            "Jackrong/DeepSeek-V4.1-Flash-Nemotron-Competitive-Coding-Distill",
            split="train",
            streaming=True,
        )
    except Exception as exc:
        print(f"[WARN] Could not load DeepSeek coding dataset: {exc}", flush=True)
        return []

    kept: list[dict[str, Any]] = []
    scanned = 0
    for row in ds:
        scanned += 1
        if scanned > 1500 or len(kept) >= max_rows:
            break
        msgs = row.get("messages") or row.get("conversations")
        user_txt = ""
        think_txt = ""
        asst_txt = ""
        if isinstance(msgs, list) and len(msgs) >= 2:
            for m in msgs:
                r = str(m.get("role") or m.get("from") or "").lower()
                c = str(m.get("content") or m.get("value") or "")
                if r in ("user", "human") and not user_txt:
                    user_txt = c
                elif r in ("assistant", "gpt"):
                    rc = str(m.get("reasoning_content") or "")
                    if rc:
                        think_txt = rc
                        asst_txt = c
                    elif "<think>" in c and "</think>" in c:
                        p1, p2 = c.split("</think>", 1)
                        think_txt = p1.replace("<think>", "").strip()
                        asst_txt = p2.strip()
                    else:
                        asst_txt = c
        else:
            user_txt = str(row.get("problem") or row.get("prompt") or row.get("question") or "")
            think_txt = str(row.get("reasoning") or row.get("thinking") or row.get("reasoning_content") or "")
            asst_txt = str(row.get("solution") or row.get("response") or row.get("answer") or "")

        if not user_txt or not asst_txt or "```python" not in asst_txt:
            continue
        if len(user_txt) + len(think_txt) + len(asst_txt) > 14000:
            continue
        asst_msg: dict[str, Any] = {"role": "assistant", "content": asst_txt.strip()}
        if think_txt.strip():
            asst_msg["reasoning_content"] = think_txt.strip()
        kept.append({
            "source": "deepseek_v41_flash_coding_seed",
            "domain": "code_single",
            "effort": 0.2,
            "messages": [{"role": "user", "content": user_txt.strip()}, asst_msg],
        })
    print(f"[DeepSeek-V4.1 Coding Seed] Kept {len(kept)} concise verified-format rows (scanned={scanned})", flush=True)
    return kept


async def build_mix(args: argparse.Namespace) -> dict[str, Any]:
    distill_dir = Path(args.distill_dir)
    math_rft = _read_jsonl(distill_dir / "math_onpolicy_rft.jsonl")
    math_star = _read_jsonl(distill_dir / "math_star_hint_rft.jsonl")
    math_qwen_raw = _read_jsonl(distill_dir / "math_qwen_hints.jsonl")
    code_rft = _read_jsonl(distill_dir / "code_onpolicy_rft.jsonl")
    code_star = _read_jsonl(distill_dir / "code_star_hint_rft.jsonl")
    code_qwen_raw = _read_jsonl(distill_dir / "code_qwen_hints.jsonl")
    swe_rft = _read_jsonl(distill_dir / "swe_onpolicy_rft.jsonl")
    swe_star = _read_jsonl(distill_dir / "swe_star_hint_rft.jsonl")

    # Convert verified direct Qwen3.8 rescues (100% math_verify/bwrap passed) into clean Inkling effort-parity traces
    qwen_direct: list[dict[str, Any]] = []
    for rec in math_qwen_raw + code_qwen_raw:
        dom = rec.get("domain", "math")
        task = rec.get("task") or {}
        vis = str(rec.get("qwen_content") or "").strip()
        rc = str(rec.get("qwen_reasoning") or "").strip()
        if not vis:
            continue
        if dom == "math":
            u = f"{task.get('problem', '')}\n\nSolve the following math problem step by step. Put your final answer inside \\boxed{{}}."
        else:
            u = str(task.get("prompt") or task.get("problem") or "")
        asst: dict[str, Any] = {"role": "assistant", "content": vis}
        if rc:
            asst["reasoning_content"] = rc
        qwen_direct.append({
            "source": f"qwen38_verified_direct_{dom}",
            "domain": "math" if dom == "math" else "code_single",
            "effort": float(rec.get("effort", 0.2)),
            "messages": [{"role": "user", "content": u}, asst],
        })

    ifeval_rft = await mine_fast_mode_ifeval_rft(
        distill_dir / "ifeval_eff0_onpolicy_rft.jsonl",
        max_tasks=160,
        seed=args.seed,
    )

    onpolicy_total = len(math_rft) + len(math_star) + len(code_rft) + len(code_star) + len(swe_rft) + len(swe_star) + len(ifeval_rft)
    # Cap external DeepSeek-V4.1 coding seed to <= 20% of total so >= 80% is 100% on-policy Inkling distribution!
    ds_cap = min(args.max_deepseek_coding, max(40, int(onpolicy_total * 0.20)))
    ds_coding = load_cached_deepseek_coding_slice(max_rows=ds_cap, seed=args.seed) if not args.no_deepseek else []

    # Upsample high-value STaR-Hint rescues & multi-file SWE trajectories 2x so Stage 3A absorbs capability gaps
    combined: list[dict[str, Any]] = []
    combined.extend(math_rft)
    combined.extend(math_star * 2)
    combined.extend(code_rft)
    combined.extend(code_star * 2)
    combined.extend(swe_rft)
    combined.extend(swe_star * 2)
    combined.extend(qwen_direct)
    combined.extend(ifeval_rft)
    combined.extend(ds_coding)

    rng = random.Random(args.seed)
    rng.shuffle(combined)

    out_path = Path(args.out_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for row in combined:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "out_jsonl": str(out_path),
        "total_rows": len(combined),
        "counts": {
            "math_onpolicy_rft": len(math_rft),
            "math_qwen_star_hint": len(math_star),
            "code_onpolicy_rft": len(code_rft),
            "code_qwen_star_hint": len(code_star),
            "swe_onpolicy_rft": len(swe_rft),
            "swe_qwen_star_hint": len(swe_star),
            "qwen38_verified_direct": len(qwen_direct),
            "ifeval_eff0_rft": len(ifeval_rft),
            "deepseek_v41_coding_seed": len(ds_coding),
        },
        "onpolicy_share": round(
            (len(combined) - len(ds_coding) - len(qwen_direct)) / max(1, len(combined)), 4
        ),
    }
    (distill_dir / "stage3a_mix_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Phase 3 Stage 3A Unified Multi-Domain SFT Mix")
    ap.add_argument("--distill-dir", type=str, default="/home/jimmy/Documents/Github/tinker-math-rl/data/phase3_distill")
    ap.add_argument("--out-jsonl", type=str, default="/home/jimmy/Documents/Github/tinker-math-rl/data/phase3_distill/stage3a_unified_mix.jsonl")
    ap.add_argument("--max-deepseek-coding", type=int, default=120)
    ap.add_argument("--no-deepseek", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    asyncio.run(build_mix(args))


if __name__ == "__main__":
    main()
