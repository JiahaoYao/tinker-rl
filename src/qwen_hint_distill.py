"""Phase 2 Verifier-Gated Hint-Guided Self-Distillation (STaR-Hint) via Local Strata Qwen3.8-Flash-Next.

Pipeline:
1. Mine `0/N` hard failure problems from Inkling-2-Mini on Tinker across:
   - Competition Math (DeepMath-hard / Olympiad)
   - Hard Coding (Codeforces / LeetCode / BigCodeBench-Hard)
   - Multi-File Repo SWE-Agent tasks
   All `>= 1/N` solved traces are saved directly as 100% on-policy Inkling RFT traces.
2. Send ONLY `0/N` failures to local Strata `Qwen3.8-Flash-Next Q2_0` (http://127.0.0.1:18081/v1):
   - Every candidate solution is strictly verifier-gated (`math_verify` or `bwrap` hidden tests).
   - Unverified Q2_0 outputs are discarded (prevents quantization noise contamination).
   - Verified solutions are distilled into a concise 3-5 line algorithmic / mathematical / root-cause hint.
3. On-Policy Hint-Guided Rewrite on Tinker:
   - Inkling-2-Mini solves the problem conditioned on the concise hint (in its own native
     reasoning style + exact Strata effort prefix + native tool-calling dialect).
   - Verified traces have the hint stripped from the prompt and are saved as clean
     `(problem -> Inkling on-policy verified trace)` SFT/RFT examples!
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import re
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import tinker
from tml_renderers import chat
from tml_renderers.renderers import Inkling2
from tml_renderers.tinker import token_spans_to_tinker_model_input

sys.path.insert(0, str(Path(__file__).resolve().parent))
from math_grader import extract_answer, grade_answer
from coding_env import grade_code_solution, extract_python_code
from sandbox import PythonSandbox

DEFAULT_QWEN_URL = "http://127.0.0.1:18081/v1/chat/completions"
DEFAULT_QWEN_MODEL = "qwen3.8-flash-next-q2_0"
DEFAULT_BASE_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"


def call_local_qwen(
    messages: list[dict[str, str]],
    url: str = DEFAULT_QWEN_URL,
    model: str = DEFAULT_QWEN_MODEL,
    max_tokens: int = 3072,
    temperature: float = 0.6,
    timeout: int = 240,
) -> tuple[str, str]:
    """Call local Strata Qwen3.8-Flash-Next server and return (reasoning, content)."""
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    msg = data["choices"][0]["message"]
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    content = msg.get("content") or ""
    return reasoning, content


def extract_concise_hint_via_qwen(
    domain: str,
    problem: str,
    verified_solution: str,
    url: str = DEFAULT_QWEN_URL,
    model: str = DEFAULT_QWEN_MODEL,
) -> str:
    """Compress a verified Qwen solution into a crisp 3-5 line hint (without full boilerplate)."""
    if domain == "math":
        sys_msg = (
            "Summarize the key mathematical strategy of the verified solution below into 3-5 short bullet points "
            "(key substitution, invariant, lemma, or case split). Do NOT write out the full derivation or final numeric answer."
        )
    elif domain == "swe":
        sys_msg = (
            "Summarize the root cause and fix strategy in 3-5 short bullet points "
            "(exact file, function, bug cause, and conceptual fix). Keep it concise and actionable."
        )
    else:
        sys_msg = (
            "Summarize the core algorithm, data structures, complexity, and key edge cases of the verified Python solution "
            "in 3-5 short bullet points. Do NOT output code."
        )
    _, hint = call_local_qwen(
        [
            {"role": "system", "content": sys_msg},
            {
                "role": "user",
                "content": f"Problem:\n{problem[:3000]}\n\nVerified solution:\n{verified_solution[:4000]}",
            },
        ],
        url=url,
        model=model,
        max_tokens=512,
        temperature=0.2,
        timeout=120,
    )
    return hint.strip()


def split_inkling_thinking_and_text(decoded: str) -> tuple[str, str]:
    """Extract (reasoning_content, visible_content) from decoded Inkling2 model output."""
    think_parts = re.findall(r"<\|content_thinking\|>(.*?)<\|end_message\|>", decoded, re.S)
    text_parts = re.findall(r"<\|content_text\|>(.*?)<\|end_message\|>", decoded, re.S)
    thinking = "\n".join(p.strip() for p in think_parts if p.strip())
    visible = "\n".join(p.strip() for p in text_parts if p.strip())
    if not visible and not thinking:
        # Fallback if tags were stripped
        visible = decoded.strip()
    return thinking, visible


async def sample_inkling_batch(
    sampler: tinker.SamplingClient,
    renderer: Inkling2,
    prompts: list[list[dict[str, Any]]],
    efforts: list[float],
    num_samples: int = 4,
    max_tokens: int = 4096,
    temperature: float = 0.8,
    tools: list[dict[str, Any]] | None = None,
    concurrency: int = 16,
) -> list[list[tuple[str, int]]]:
    """Sample `num_samples` completions per prompt concurrently from Tinker."""
    sem = asyncio.Semaphore(concurrency)
    stop_seqs = list(renderer.stop())
    params = tinker.SamplingParams(
        max_tokens=max_tokens,
        temperature=temperature,
        stop=stop_seqs,
    )

    async def _one(msgs: list[dict[str, Any]], eff: float) -> list[tuple[str, int]]:
        ml = chat.MessageList.from_openai_chat_dicts(msgs, tools=tools) if tools else chat.MessageList.from_openai_chat_dicts(msgs)
        spans, _ = renderer.render_for_completion_with_effort(ml, eff)
        mi = token_spans_to_tinker_model_input(spans)
        async with sem:
            res = await sampler.sample(prompt=mi, num_samples=num_samples, sampling_params=params)
        out: list[tuple[str, int]] = []
        for seq in res.sequences:
            toks = list(seq.tokens)
            out.append((renderer.tokenizer.decode(toks), len(toks)))
        return out

    return await asyncio.gather(*[_one(m, e) for m, e in zip(prompts, efforts)])


def _load_jsonl(path: Path, limit: int | None = None, seed: int = 42) -> list[dict[str, Any]]:
    txt = path.read_text(encoding="utf-8").strip()
    if txt.startswith("["):
        rows = json.loads(txt)
    else:
        rows = [json.loads(line) for line in txt.splitlines() if line.strip()]
    if limit is not None and len(rows) > limit:
        rng = random.Random(seed)
        rows = rng.sample(rows, limit)
    return rows


async def _verify_task(
    domain: str,
    task: dict[str, Any],
    response_text: str,
    sandbox: PythonSandbox,
) -> tuple[bool, dict[str, Any]]:
    if domain == "math":
        pred = extract_answer(response_text)
        ok = grade_answer(pred, task["answer"])
        return ok, {"pred": pred, "gold": str(task["answer"])}
    code = extract_python_code(response_text)
    if not code:
        return False, {"reason": "no_code"}
    res = await grade_code_solution(code, task, sandbox)
    return bool(res.passed), {
        "passed_tests": res.passed_tests,
        "total_tests": res.total_tests,
        "test_kind": res.test_kind,
    }


def _build_clean_prompt(domain: str, task: dict[str, Any], hint: str | None = None) -> list[dict[str, str]]:
    if domain == "math":
        user = (
            f"{task['problem']}\n\n"
            "Solve the following math problem step by step. Put your final answer inside \\boxed{}."
        )
    else:
        user = task.get("prompt") or task.get("problem") or ""
        if "```python" not in user and "python" not in user.lower():
            user += "\n\nWrite a complete, efficient Python 3 solution inside a ```python ... ``` code block."
    if hint:
        user += (
            "\n\n[Helpful strategy hint — derive and verify the full solution cleanly in your own words "
            "without referring to this hint]:\n" + hint
        )
    return [{"role": "user", "content": user}]


async def run_pipeline(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.time()
    renderer = Inkling2()
    sandbox = PythonSandbox(timeout_s=10.0, max_concurrent=12)
    sc = tinker.ServiceClient()
    sampler = (
        await sc.create_sampling_client(model_path=args.sampler_path)
        if args.sampler_path
        else await sc.create_sampling_client(base_model=args.base_model)
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rft_path = out_dir / f"{args.domain}_onpolicy_rft.jsonl"
    hint_path = out_dir / f"{args.domain}_qwen_hints.jsonl"
    star_path = out_dir / f"{args.domain}_star_hint_rft.jsonl"

    tasks = _load_jsonl(Path(args.input_jsonl), limit=args.max_tasks, seed=args.seed)
    print(f"[{args.domain}] Loaded {len(tasks)} candidate tasks from {args.input_jsonl}", flush=True)

    # Step 1: Mine Inkling-2-Mini pass/fail + collect 100% on-policy RFT traces
    rng = random.Random(args.seed)
    effort_choices = [float(x) for x in args.efforts]
    prompts = [_build_clean_prompt(args.domain, t) for t in tasks]
    efforts = [rng.choice(effort_choices) for _ in tasks]

    print(
        f"[{args.domain}] Step 1: Sampling Inkling N={args.mine_n} across {len(tasks)} tasks...",
        flush=True,
    )
    batches = await sample_inkling_batch(
        sampler=sampler,
        renderer=renderer,
        prompts=prompts,
        efforts=efforts,
        num_samples=args.mine_n,
        max_tokens=args.max_tokens,
        temperature=0.8,
        concurrency=args.concurrency,
    )

    onpolicy_rft: list[dict[str, Any]] = []
    hard_failures: list[tuple[dict[str, Any], float]] = []

    for task, eff, samples in zip(tasks, efforts, batches):
        solved_traces: list[tuple[int, str, str]] = []
        for decoded, n_tok in samples:
            think, vis = split_inkling_thinking_and_text(decoded)
            ok, _ = await _verify_task(args.domain, task, vis or decoded, sandbox)
            if ok:
                solved_traces.append((n_tok, think, vis or decoded))
        if solved_traces:
            # Prefer concise verified trace (shortest correct solution -> anti-bloat!)
            solved_traces.sort(key=lambda x: x[0])
            n_tok, think, vis = solved_traces[0]
            clean_msgs = _build_clean_prompt(args.domain, task)
            onpolicy_rft.append({
                "source": f"inkling_onpolicy_rft_{args.domain}",
                "domain": args.domain,
                "task_id": task.get("task_id") or task.get("id") or "",
                "effort": eff,
                "num_tokens": n_tok,
                "messages": clean_msgs + [{
                    "role": "assistant",
                    "reasoning_content": think,
                    "content": vis,
                }],
            })
        else:
            hard_failures.append((task, eff))

    with rft_path.open("w", encoding="utf-8") as f:
        for row in onpolicy_rft:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(
        f"[{args.domain}] Step 1 done: {len(onpolicy_rft)}/{len(tasks)} solved (on-policy RFT), "
        f"{len(hard_failures)} hard 0/{args.mine_n} failures.",
        flush=True,
    )

    # Step 2: Query local Strata Qwen3.8-Flash-Next ONLY on hard 0/N failures (strictly verifier-gated!)
    qwen_budget = min(len(hard_failures), args.max_qwen_queries)
    verified_hints: list[dict[str, Any]] = []
    qwen_attempted = 0
    qwen_verified = 0

    if qwen_budget > 0 and not args.skip_qwen:
        print(
            f"[{args.domain}] Step 2: Querying local Qwen3.8-Flash-Next ({args.qwen_url}) on {qwen_budget} hard failures...",
            flush=True,
        )
        for idx, (task, eff) in enumerate(hard_failures[:qwen_budget]):
            qwen_attempted += 1
            q_msgs = _build_clean_prompt(args.domain, task)
            try:
                q_think, q_vis = call_local_qwen(
                    q_msgs,
                    url=args.qwen_url,
                    model=args.qwen_model,
                    max_tokens=args.qwen_max_tokens,
                    temperature=0.6,
                    timeout=240,
                )
            except Exception as e:
                print(f"  [qwen {idx+1}/{qwen_budget}] HTTP error: {e}", flush=True)
                continue

            ok, info = await _verify_task(args.domain, task, q_vis, sandbox)
            if not ok:
                if (idx + 1) % 10 == 0 or idx < 3:
                    print(
                        f"  [qwen {idx+1}/{qwen_budget}] failed verification (verified so far: {qwen_verified})",
                        flush=True,
                    )
                continue

            qwen_verified += 1
            prob_txt = q_msgs[0]["content"]
            try:
                hint = extract_concise_hint_via_qwen(
                    args.domain, prob_txt, q_vis, url=args.qwen_url, model=args.qwen_model
                )
            except Exception:
                hint = q_vis[:1200]

            rec = {
                "domain": args.domain,
                "task": task,
                "effort": eff,
                "hint": hint,
                "qwen_reasoning": q_think[:4000],
                "qwen_content": q_vis[:6000],
                "verify_info": info,
            }
            verified_hints.append(rec)
            with hint_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(
                f"  [qwen {idx+1}/{qwen_budget}] VERIFIED rescue #{qwen_verified}!",
                flush=True,
            )

    # Step 3: Inkling-2-Mini Hint-Guided On-Policy Rewrite (STaR-Hint)
    star_rft: list[dict[str, Any]] = []
    if verified_hints:
        print(
            f"[{args.domain}] Step 3: On-policy Inkling STaR-Hint rewrite on {len(verified_hints)} Qwen-verified rescues...",
            flush=True,
        )
        hinted_prompts = [
            _build_clean_prompt(args.domain, h["task"], hint=h["hint"]) for h in verified_hints
        ]
        hint_efforts = [h["effort"] for h in verified_hints]
        rewrite_batches = await sample_inkling_batch(
            sampler=sampler,
            renderer=renderer,
            prompts=hinted_prompts,
            efforts=hint_efforts,
            num_samples=args.rewrite_k,
            max_tokens=args.max_tokens,
            temperature=0.7,
            concurrency=args.concurrency,
        )
        for hrec, samples in zip(verified_hints, rewrite_batches):
            task = hrec["task"]
            eff = hrec["effort"]
            solved: list[tuple[int, str, str]] = []
            for decoded, n_tok in samples:
                think, vis = split_inkling_thinking_and_text(decoded)
                ok, _ = await _verify_task(args.domain, task, vis or decoded, sandbox)
                if ok:
                    solved.append((n_tok, think, vis or decoded))
            if solved:
                solved.sort(key=lambda x: x[0])
                n_tok, think, vis = solved[0]
                # CRITICAL: strip the hint so training sees ONLY the clean problem -> Inkling's own trace!
                clean_msgs = _build_clean_prompt(args.domain, task)
                star_rft.append({
                    "source": f"qwen_star_hint_onpolicy_{args.domain}",
                    "domain": args.domain,
                    "task_id": task.get("task_id") or task.get("id") or "",
                    "effort": eff,
                    "num_tokens": n_tok,
                    "messages": clean_msgs + [{
                        "role": "assistant",
                        "reasoning_content": think,
                        "content": vis,
                    }],
                })

        with star_path.open("w", encoding="utf-8") as f:
            for row in star_rft:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "domain": args.domain,
        "input_jsonl": str(args.input_jsonl),
        "total_tasks": len(tasks),
        "onpolicy_rft_count": len(onpolicy_rft),
        "hard_failures_count": len(hard_failures),
        "qwen_attempted": qwen_attempted,
        "qwen_verified": qwen_verified,
        "star_hint_rewritten_verified": len(star_rft),
        "elapsed_s": round(time.time() - t0, 1),
        "rft_path": str(rft_path),
        "hint_path": str(hint_path),
        "star_path": str(star_path),
    }
    (out_dir / f"{args.domain}_distill_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Local Strata Qwen3.8-Flash-Next Hint-Guided Self-Distillation")
    ap.add_argument("--domain", choices=["math", "code"], required=True)
    ap.add_argument("--input-jsonl", type=str, required=True)
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--base-model", type=str, default=DEFAULT_BASE_MODEL)
    ap.add_argument("--sampler-path", type=str, default=None)
    ap.add_argument("--max-tasks", type=int, default=200)
    ap.add_argument("--mine-n", type=int, default=4)
    ap.add_argument("--max-qwen-queries", type=int, default=80)
    ap.add_argument("--rewrite-k", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--qwen-max-tokens", type=int, default=3072)
    ap.add_argument("--efforts", nargs="+", default=["0.2", "0.7"])
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--qwen-url", type=str, default=DEFAULT_QWEN_URL)
    ap.add_argument("--qwen-model", type=str, default=DEFAULT_QWEN_MODEL)
    ap.add_argument("--skip-qwen", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    asyncio.run(run_pipeline(args))


if __name__ == "__main__":
    main()
