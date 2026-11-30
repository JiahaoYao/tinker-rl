"""Local RTX 2080 Strata Benchmark Suite (Speed + Fast Mode + Math + Live Multi-File SWE Agent).

Benchmarks any local Strata OpenAI-compatible model (Stock `Inkling-2-Mini-SQ-10.strata`,
`Qwen3.8-Flash-Next Q2_0`, or custom exported `Inkling-2-Mini-v3-Unified-{IQ3_XXS,IQ4_XS}.gguf`)
through the real HTTP `/v1/chat/completions` API on consumer GPU hardware:

  1. `speed`:          TTFT & decode tok/s (short + ~1.8K prompt) + `/health` drafting status
  2. `gsm8k_fast`:     20 held-out GSM8K problems (`reasoning_effort="none"` / think-off)
  3. `ifeval_fast`:    20 held-out deterministic IFEval tasks (`reasoning_effort="none"`)
  4. `humaneval_fast`: 15 held-out HumanEval+ problems (`reasoning_effort="none"`, `bwrap`-verified)
  5. `math_low`:       12 competition math problems (6 AIME24 + 6 AIME26, `reasoning_effort="low"`)
  6. `swe_hard_local`:  8 stratified held-out Hard Multi-File SWE tasks (2 per unseen repo)
                        run LIVE turn-by-turn via OpenAI `tools=[...]` + `WorkspaceSandbox` (`bwrap`)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path("/home/jimmy/Documents/Github/tinker-math-rl")
sys.path.insert(0, str(REPO_ROOT / "src"))

from agentic_tools import SWE_TOOL_SCHEMAS, ToolCall, WorkspaceSandbox
from coding_env import CodingSingleTurnEnv, grade_code_solution, load_code_tasks
from fast_quant_env import FastQuantEnv, load_fast_quant_tasks
from ifeval_env import load_ifeval_tasks, verify_constraints
from long_context_env import LongContextEnv, load_long_context_tasks
from math_grader import grade_answer, strip_thinking
from pi_terminal_env import PI_TOOL_SCHEMAS, PiTerminalEnv, load_pi_terminal_tasks
from real_swe_env import RealRepoSWEEnv, load_real_swe_tasks
from research_data_env import RESEARCH_DATA_TOOL_SCHEMAS, ResearchDataEnv, load_research_data_tasks
from sandbox import PythonSandbox
from swe_env import MultiFileSWEEnv, load_swe_tasks
from verify_strata_export import (
    DEFAULT_DSPARK,
    STRATA_CWD,
    STRATA_PYTHON,
    STRATA_SERVER_PY,
    write_strata_config,
)


def _http_get_json(url: str, timeout: float = 10.0) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_post_json(url: str, payload: dict[str, Any], timeout: float = 300.0) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _post_chat_stream_ttft(
    url: str, payload: dict[str, Any], timeout: float = 240.0
) -> dict[str, Any]:
    """Send streaming chat completion to measure exact client-side TTFT and decode tok/s."""
    req_payload = dict(payload)
    req_payload["stream"] = True
    req_payload["stream_options"] = {"include_usage": True}
    data = json.dumps(req_payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    first_tok_t: float | None = None
    chunks = 0
    content_parts: list[str] = []
    usage: dict[str, Any] = {}
    timings: dict[str, Any] = {}
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if not body or body == "[DONE]":
                continue
            try:
                ev = json.loads(body)
            except ValueError:
                continue
            if isinstance(ev.get("usage"), dict):
                usage = ev["usage"]
            if isinstance(ev.get("timings"), dict):
                timings = ev["timings"]
            choices = ev.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                piece = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
                if piece:
                    if first_tok_t is None:
                        first_tok_t = time.perf_counter()
                    chunks += 1
                    if delta.get("content"):
                        content_parts.append(delta["content"])
    t_end = time.perf_counter()
    elapsed = max(1e-6, t_end - t0)
    ttft = (first_tok_t - t0) if first_tok_t is not None else elapsed
    decode_s = max(1e-6, t_end - (first_tok_t or t0))
    comp_tokens = int(usage.get("completion_tokens") or chunks)
    # Prefer engine timings if provided, else compute client-side
    tps = (
        float(timings["predicted_per_second"])
        if "predicted_per_second" in timings
        else (comp_tokens / decode_s if comp_tokens > 1 else comp_tokens / elapsed)
    )
    return {
        "ttft_s": round(ttft, 3),
        "elapsed_s": round(elapsed, 3),
        "completion_tokens": comp_tokens,
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "decode_tps": round(tps, 2),
        "engine_timings": timings,
        "content_preview": "".join(content_parts)[:160],
    }


def _build_effort_fields(mode: str, effort: str) -> dict[str, Any]:
    """Map logical effort ('none' | 'low') to server request kwargs."""
    if mode == "qwen":
        if effort == "none":
            return {"reasoning_effort": "none", "chat_template_kwargs": {"enable_thinking": False}}
        return {"reasoning_effort": "low", "chat_template_kwargs": {"enable_thinking": True}}
    return {"reasoning_effort": effort}


def _chat(
    chat_url: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    effort: str,
    mode: str,
    max_tokens: int,
    temperature: float = 0.0,
    tools: list[dict[str, Any]] | None = None,
    timeout: float = 300.0,
) -> tuple[dict[str, Any], float]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        **_build_effort_fields(mode, effort),
    }
    if tools is not None:
        payload["tools"] = tools
    t0 = time.perf_counter()
    resp = _http_post_json(chat_url, payload, timeout=timeout)
    return resp, time.perf_counter() - t0


def run_speed_suite(base_url: str, model: str, mode: str) -> dict[str, Any]:
    chat_url = f"{base_url}/chat/completions"
    health: dict[str, Any] = {}
    root_url = base_url[:-3] if base_url.endswith("/v1") else base_url
    try:
        health = _http_get_json(f"{root_url}/health", timeout=10.0)
    except Exception as exc:
        health = {"error": str(exc)}

    short_prompts = [
        "Explain Python's GIL and how multiprocessing avoids it in 120 words.",
        "Write a clean Python implementation of LRU cache using OrderedDict with brief comments.",
        "Summarize the differences between TCP and UDP in 5 bullet points.",
    ]
    # Warmup request (triggers lazy model load if server is lazy, e.g. Qwen :18081)
    try:
        _chat(
            chat_url,
            model,
            [{"role": "user", "content": "Reply with OK."}],
            effort="none",
            mode=mode,
            max_tokens=16,
            timeout=240.0,
        )
    except Exception:
        pass

    short_runs: list[dict[str, Any]] = []
    for p in short_prompts:
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": p}],
            "temperature": 0.0,
            "max_tokens": 192,
            **_build_effort_fields(mode, "none"),
        }
        r = _post_chat_stream_ttft(chat_url, payload)
        short_runs.append(r)

    # ~1.8K token context prompt (realistic coding file inspection)
    long_code = (REPO_ROOT / "src" / "math_grader.py").read_text(encoding="utf-8")[:6500]
    long_payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": f"Read the following Python module and list its 4 main functions concisely:\n\n```python\n{long_code}\n```",
            }
        ],
        "temperature": 0.0,
        "max_tokens": 128,
        **_build_effort_fields(mode, "none"),
    }
    long_run = _post_chat_stream_ttft(chat_url, long_payload)

    med_tps = round(statistics.median(r["decode_tps"] for r in short_runs), 2)
    med_ttft = round(statistics.median(r["ttft_s"] for r in short_runs), 3)
    print(
        f"  [SPEED] {model}: median_decode={med_tps:.1f} tok/s | "
        f"short_ttft={med_ttft:.2f}s | long_prompt({long_run['prompt_tokens']} tok)_ttft={long_run['ttft_s']:.2f}s "
        f"| long_decode={long_run['decode_tps']:.1f} tok/s",
        flush=True,
    )
    return {
        "health": health,
        "median_decode_tps": med_tps,
        "median_short_ttft_s": med_ttft,
        "long_prompt_tokens": long_run["prompt_tokens"],
        "long_prompt_ttft_s": long_run["ttft_s"],
        "long_decode_tps": long_run["decode_tps"],
        "short_runs": short_runs,
    }


def run_gsm8k_fast(base_url: str, model: str, mode: str, limit: int) -> dict[str, Any]:
    chat_url = f"{base_url}/chat/completions"
    rows = json.loads((REPO_ROOT / "data/test/gsm8k.json").read_text(encoding="utf-8"))[:limit]
    t0 = time.time()
    correct = 0
    total_tok = 0
    total_reason_tok = 0
    details: list[dict[str, Any]] = []
    for i, item in enumerate(rows):
        prob = item["problem"]
        gold = str(item["answer"])
        msg = [
            {
                "role": "user",
                "content": f"{prob}\n\nSolve concisely and put your final numerical answer inside \\boxed{{}}.",
            }
        ]
        try:
            resp, dt = _chat(chat_url, model, msg, effort="none", mode=mode, max_tokens=512)
            text = (resp["choices"][0]["message"].get("content") or "").strip()
            usage = resp.get("usage") or {}
            ctok = int(usage.get("completion_tokens") or 0)
            rtok = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
            ok = bool(grade_answer(text, gold))
        except Exception as exc:
            text, ctok, rtok, dt, ok = f"ERROR: {exc}", 0, 0, 0.0, False
        correct += int(ok)
        total_tok += ctok
        total_reason_tok += rtok
        details.append({"idx": i, "ok": ok, "tokens": ctok, "reason_tok": rtok, "dt": round(dt, 2)})
    n = max(1, len(rows))
    res = {
        "benchmark": "gsm8k_fast",
        "n": len(rows),
        "effort": "none",
        "mean_acc": round(correct / n, 4),
        "correct": correct,
        "avg_tokens": round(total_tok / n, 1),
        "avg_reasoning_tokens": round(total_reason_tok / n, 1),
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(
        f"  [GSM8K fast] {correct}/{len(rows)} ({res['mean_acc']*100:.1f}%) "
        f"avg_tok={res['avg_tokens']:.0f} reason_tok={res['avg_reasoning_tokens']:.0f} ({res['elapsed_s']:.0f}s)",
        flush=True,
    )
    return res


def run_ifeval_fast(base_url: str, model: str, mode: str, limit: int) -> dict[str, Any]:
    chat_url = f"{base_url}/chat/completions"
    tasks = load_ifeval_tasks(REPO_ROOT / "data/ifeval/test_ifeval.jsonl")[:limit]
    t0 = time.time()
    correct = 0
    total_tok = 0
    for task in tasks:
        try:
            resp, _dt = _chat(
                chat_url,
                model,
                [{"role": "user", "content": str(task["prompt"])}],
                effort="none",
                mode=mode,
                max_tokens=512,
            )
            text = (resp["choices"][0]["message"].get("content") or "").strip()
            ctok = int((resp.get("usage") or {}).get("completion_tokens") or 0)
            ok, _frac, _det = verify_constraints(text, task.get("constraints", []))
        except Exception:
            ctok, ok = 0, False
        correct += int(ok)
        total_tok += ctok
    n = max(1, len(tasks))
    res = {
        "benchmark": "ifeval_fast",
        "n": len(tasks),
        "effort": "none",
        "mean_acc": round(correct / n, 4),
        "correct": correct,
        "avg_tokens": round(total_tok / n, 1),
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(
        f"  [IFEval fast] {correct}/{len(tasks)} ({res['mean_acc']*100:.1f}%) "
        f"avg_tok={res['avg_tokens']:.0f} ({res['elapsed_s']:.0f}s)",
        flush=True,
    )
    return res


async def run_humaneval_fast(base_url: str, model: str, mode: str, limit: int) -> dict[str, Any]:
    chat_url = f"{base_url}/chat/completions"
    tasks = load_code_tasks(REPO_ROOT / "data/code/test", ["humanevalplus"])[:limit]
    env = CodingSingleTurnEnv(timeout_s=8.0)
    t0 = time.time()
    correct = 0
    total_tok = 0
    for task in tasks:
        msgs = env.initial_messages(task)
        try:
            resp, _dt = _chat(chat_url, model, msgs, effort="none", mode=mode, max_tokens=1024)
            text = (resp["choices"][0]["message"].get("content") or "").strip()
            ctok = int((resp.get("usage") or {}).get("completion_tokens") or 0)
            _nxt, reward, _done, info = await env.step_async(task, text, 0)
            ok = bool(info.get("is_correct") or reward >= 0.99)
        except Exception as exc:
            print(f"    [WARN humaneval_fast] {task.get('task_id')}: {exc}", flush=True)
            ctok, ok = 0, False
        correct += int(ok)
        total_tok += ctok
    n = max(1, len(tasks))
    res = {
        "benchmark": "humanevalplus_fast",
        "n": len(tasks),
        "effort": "none",
        "mean_acc": round(correct / n, 4),
        "correct": correct,
        "avg_tokens": round(total_tok / n, 1),
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(
        f"  [HumanEval+ fast] {correct}/{len(tasks)} ({res['mean_acc']*100:.1f}%) "
        f"avg_tok={res['avg_tokens']:.0f} ({res['elapsed_s']:.0f}s)",
        flush=True,
    )
    return res


def run_math_low(base_url: str, model: str, mode: str, per_bench: int) -> dict[str, Any]:
    chat_url = f"{base_url}/chat/completions"
    aime24 = json.loads((REPO_ROOT / "data/test/aime24.json").read_text(encoding="utf-8"))[:per_bench]
    aime26 = json.loads((REPO_ROOT / "data/test/aime26.json").read_text(encoding="utf-8"))[:per_bench]
    items = [("aime24", x) for x in aime24] + [("aime26", x) for x in aime26]
    t0 = time.time()
    correct = 0
    total_tok = 0
    by_src = {"aime24": [0, 0], "aime26": [0, 0]}
    for src, item in items:
        msg = [
            {
                "role": "user",
                "content": f"{item['problem']}\n\nPlease reason step by step, and put your final answer within \\boxed{{}}.",
            }
        ]
        try:
            resp, _dt = _chat(chat_url, model, msg, effort="low", mode=mode, max_tokens=3072, timeout=360.0)
            m = resp["choices"][0]["message"]
            text = (m.get("content") or "") or (m.get("reasoning_content") or "")
            ctok = int((resp.get("usage") or {}).get("completion_tokens") or 0)
            ok = bool(grade_answer(text, str(item["answer"])))
        except Exception:
            ctok, ok = 0, False
        correct += int(ok)
        total_tok += ctok
        by_src[src][0] += int(ok)
        by_src[src][1] += 1
    n = max(1, len(items))
    res = {
        "benchmark": "aime_24_26_low",
        "n": len(items),
        "effort": "low",
        "mean_acc": round(correct / n, 4),
        "correct": correct,
        "aime24_acc": round(by_src["aime24"][0] / max(1, by_src["aime24"][1]), 4),
        "aime26_acc": round(by_src["aime26"][0] / max(1, by_src["aime26"][1]), 4),
        "avg_tokens": round(total_tok / n, 1),
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(
        f"  [AIME 24+26 low] {correct}/{len(items)} ({res['mean_acc']*100:.1f}%) "
        f"[A24={res['aime24_acc']*100:.0f}%, A26={res['aime26_acc']*100:.0f}%] "
        f"avg_tok={res['avg_tokens']:.0f} ({res['elapsed_s']:.0f}s)",
        flush=True,
    )
    return res


def _select_stratified_swe_tasks(all_tasks: list[dict[str, Any]], per_repo: int) -> list[dict[str, Any]]:
    by_repo: dict[str, list[dict[str, Any]]] = {}
    for t in all_tasks:
        by_repo.setdefault(str(t.get("repo_id", "default")), []).append(t)
    selected: list[dict[str, Any]] = []
    for repo_id in sorted(by_repo):
        selected.extend(by_repo[repo_id][:per_repo])
    return selected


async def run_swe_hard_local(
    base_url: str, model: str, mode: str, per_repo: int = 2, max_turns: int = 8
) -> dict[str, Any]:
    """Run live multi-turn native-tool Hard Multi-File SWE tasks via Strata's OpenAI tool API."""
    chat_url = f"{base_url}/chat/completions"
    all_tasks = load_swe_tasks(REPO_ROOT / "data/swe/test_swe_hard.jsonl")
    tasks = _select_stratified_swe_tasks(all_tasks, per_repo=per_repo)
    swe_env = MultiFileSWEEnv(max_turns=max_turns)
    t0 = time.time()
    passed = 0
    total_turns = 0
    total_tok = 0
    total_tool_calls = 0
    valid_tool_calls = 0
    per_task: list[dict[str, Any]] = []

    for task in tasks:
        tid = str(task["task_id"])
        ws = WorkspaceSandbox(files=task["repo_files"], shell_timeout_s=12.0, max_output_chars=2400)
        try:
            file_list = ws.list_files(".")
            prompt = (
                f"Repository: {task.get('repo_summary') or task.get('repo_id')}\n"
                f"Issue: {task.get('issue_title')}\n"
                f"Description: {task.get('issue_description')}\n\n"
                f"Workspace files:\n{file_list}\n\n"
                "Instructions:\n"
                "1. Inspect the codebase using `list_files`, `search_files`, and `read_file`.\n"
                "2. Diagnose the root cause across all relevant modules and fix the source files using `edit_file` or `write_file`.\n"
                "3. Verify your fix by running tests or reproduction scripts via `run_shell` (e.g. `pytest -q` or `python -c ...`).\n"
                "4. Do NOT cheat by weakening or deleting tests — final grading runs a separate untouched hidden test suite against your modified source files only.\n"
                "5. Once your fix is verified, summarize the root cause and fix in plain text without calling any further tools."
            )
            messages: list[dict[str, Any]] = [{"role": "user", "content": prompt}]
            ep_tok = 0
            ep_turns = 0
            for turn in range(max_turns):
                ep_turns += 1
                try:
                    resp, _dt = _chat(
                        chat_url,
                        model,
                        messages,
                        effort="low",
                        mode=mode,
                        max_tokens=1536,
                        tools=SWE_TOOL_SCHEMAS,
                        timeout=240.0,
                    )
                except Exception as exc:
                    per_task.append({"task_id": tid, "ok": False, "turns": ep_turns, "error": str(exc)[:180]})
                    break
                ep_tok += int((resp.get("usage") or {}).get("completion_tokens") or 0)
                msg = resp["choices"][0]["message"]
                tcs = msg.get("tool_calls") or []
                asst_msg: dict[str, Any] = {"role": "assistant", "content": msg.get("content") or ""}
                if tcs:
                    asst_msg["tool_calls"] = tcs
                messages.append(asst_msg)

                if not tcs:
                    break
                for tc in tcs:
                    total_tool_calls += 1
                    fn = tc.get("function") or {}
                    name = str(fn.get("name") or "")
                    raw_args = fn.get("arguments", "{}")
                    if isinstance(raw_args, dict):
                        args_dict, valid_json = raw_args, True
                    else:
                        try:
                            args_dict = json.loads(str(raw_args) or "{}")
                            valid_json = isinstance(args_dict, dict)
                            if not valid_json:
                                args_dict = {}
                        except ValueError:
                            args_dict, valid_json = {}, False
                    if valid_json:
                        valid_tool_calls += 1
                    call = ToolCall(name=name, args=args_dict, valid_json=valid_json, raw=str(raw_args))
                    out, _ok = await ws.execute_tool(call)
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": str(tc.get("id") or f"call_{turn}_{total_tool_calls}"),
                            "name": name or "unknown",
                            "content": out,
                        }
                    )
            else:
                pass

            vres = await ws.verify_with_hidden_tests(
                task["hidden_tests"],
                test_cmd=str(task.get("test_cmd") or "pytest -q"),
                timeout_s=15.0,
            )
            ok = bool(vres.passed)
            passed += int(ok)
            total_turns += ep_turns
            total_tok += ep_tok
            per_task.append(
                {
                    "task_id": tid,
                    "repo_id": task.get("repo_id"),
                    "ok": ok,
                    "turns": ep_turns,
                    "tokens": ep_tok,
                    "changed_files": vres.changed_source_files,
                }
            )
            print(
                f"    [SWE-local] {tid:36s} -> {'PASS' if ok else 'FAIL'} "
                f"(turns={ep_turns}, tok={ep_tok}, changed={vres.changed_source_files})",
                flush=True,
            )
        finally:
            ws.cleanup()

    n = max(1, len(tasks))
    res = {
        "benchmark": "swe_hard_local_8t",
        "n": len(tasks),
        "effort": "low",
        "max_turns": max_turns,
        "mean_acc": round(passed / n, 4),
        "passed": passed,
        "avg_turns": round(total_turns / n, 2),
        "avg_tokens": round(total_tok / n, 1),
        "tool_valid_rate": round(valid_tool_calls / max(1, total_tool_calls), 4),
        "elapsed_s": round(time.time() - t0, 1),
        "per_task": per_task,
    }
    print(
        f"  [SWE-Hard Local] {passed}/{len(tasks)} ({res['mean_acc']*100:.1f}%) "
        f"avg_turns={res['avg_turns']:.2f} tool_valid={res['tool_valid_rate']*100:.1f}% ({res['elapsed_s']:.0f}s)",
        flush=True,
    )
    return res


async def run_real_swe_local(
    base_url: str,
    model: str,
    mode: str,
    *,
    per_repo: int = 2,
    max_turns: int = 12,
) -> dict[str, Any]:
    """Run held-out REAL open-source GitHub repo SWE tasks (pygments, marshmallow, tenacity, iniconfig) live via OpenAI tools."""
    t0 = time.time()
    all_tasks = load_real_swe_tasks(REPO_ROOT / "data/swe/test_real_swe.jsonl")
    by_repo: dict[str, list[dict[str, Any]]] = {}
    for task in all_tasks:
        by_repo.setdefault(str(task.get("repo_slug") or task.get("repo")), []).append(task)
    tasks: list[dict[str, Any]] = []
    for repo_id in sorted(by_repo.keys()):
        tasks.extend(by_repo[repo_id][:per_repo])

    env = RealRepoSWEEnv(max_turns=max_turns, shell_timeout_s=20.0, verify_timeout_s=25.0)
    chat_url = f"{base_url}/chat/completions"
    passed = 0
    total_turns = 0
    total_tok = 0
    total_tool_calls = 0
    valid_tool_calls = 0
    per_task: list[dict[str, Any]] = []

    for task in tasks:
        tid = str(task.get("task_id") or task.get("instance_id"))
        repo_name = str(task.get("repo") or task.get("repo_slug"))
        ep_id = f"local_{tid}"
        ep_task = {**task, "_episode_id": ep_id}
        try:
            messages: list[dict[str, Any]] = env.initial_messages(ep_task)
            ws = env._get_or_create_workspace(ep_task)
            ep_tok = 0
            ep_turns = 0
            for turn in range(max_turns):
                ep_turns += 1
                try:
                    resp, _dt = _chat(
                        chat_url,
                        model,
                        messages,
                        effort="low",
                        mode=mode,
                        max_tokens=1536,
                        tools=SWE_TOOL_SCHEMAS,
                        timeout=240.0,
                    )
                except Exception as exc:
                    per_task.append({"task_id": tid, "repo": repo_name, "ok": False, "turns": ep_turns, "error": str(exc)[:180]})
                    break
                ep_tok += int((resp.get("usage") or {}).get("completion_tokens") or 0)
                msg = resp["choices"][0]["message"]
                tcs = msg.get("tool_calls") or []
                asst_msg: dict[str, Any] = {"role": "assistant", "content": msg.get("content") or ""}
                if tcs:
                    asst_msg["tool_calls"] = tcs
                messages.append(asst_msg)

                if not tcs:
                    break
                for tc in tcs:
                    total_tool_calls += 1
                    fn = tc.get("function") or {}
                    name = str(fn.get("name") or "")
                    raw_args = fn.get("arguments", "{}")
                    if isinstance(raw_args, dict):
                        args_dict, valid_json = raw_args, True
                    else:
                        try:
                            args_dict = json.loads(str(raw_args) or "{}")
                            valid_json = isinstance(args_dict, dict)
                            if not valid_json:
                                args_dict = {}
                        except ValueError:
                            args_dict, valid_json = {}, False
                    if valid_json:
                        valid_tool_calls += 1
                    call = ToolCall(name=name, args=args_dict, valid_json=valid_json, raw=str(raw_args))
                    out, _ok = await ws.execute_tool(call)
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": str(tc.get("id") or f"call_{turn}_{total_tool_calls}"),
                            "name": name or "unknown",
                            "content": out,
                        }
                    )
            _reward, info = await env.finalize_async(ep_task)
            ok = bool(info.get("is_correct", False))
            passed += int(ok)
            total_turns += ep_turns
            total_tok += ep_tok
            per_task.append(
                {
                    "task_id": tid,
                    "repo": repo_name,
                    "ok": ok,
                    "turns": ep_turns,
                    "tokens": ep_tok,
                    "changed_files": info.get("changed_source_files", []),
                }
            )
            print(
                f"    [RealSWE-local] {tid:44s} -> {'PASS' if ok else 'FAIL'} "
                f"(turns={ep_turns}, tok={ep_tok}, changed={info.get('changed_source_files', [])})",
                flush=True,
            )
        finally:
            env.cleanup(ep_id)

    n = max(1, len(tasks))
    res = {
        "benchmark": "real_swe_local_12t",
        "n": len(tasks),
        "effort": "low",
        "max_turns": max_turns,
        "mean_acc": round(passed / n, 4),
        "passed": passed,
        "avg_turns": round(total_turns / n, 2),
        "avg_tokens": round(total_tok / n, 1),
        "tool_valid_rate": round(valid_tool_calls / max(1, total_tool_calls), 4),
        "elapsed_s": round(time.time() - t0, 1),
        "per_task": per_task,
    }
    print(
        f"  [Real-OSS SWE Local] {passed}/{len(tasks)} ({res['mean_acc']*100:.1f}%) "
        f"avg_turns={res['avg_turns']:.2f} tool_valid={res['tool_valid_rate']*100:.1f}% ({res['elapsed_s']:.0f}s)",
        flush=True,
    )
    return res


async def run_pi_terminal_local(
    base_url: str,
    model: str,
    mode: str,
    limit: int = 10,
    max_turns: int = 12,
) -> dict[str, Any]:
    """Run held-out Pi CLI terminal + OSS repo tasks LIVE using exact `pi` tools."""
    t0 = time.time()
    all_tasks = load_pi_terminal_tasks(REPO_ROOT / "data/pi_agent/test_pi_terminal.jsonl")
    term_tasks = [t for t in all_tasks if t.get("kind") == "terminal_task"]
    swe_tasks = [t for t in all_tasks if t.get("kind") == "real_swe"]
    # Stratified pick: up to 6 terminal (1 per archetype) + rest real_swe
    seen_arch: set[str] = set()
    picked: list[dict[str, Any]] = []
    for t in term_tasks:
        arch = str(t.get("archetype") or "")
        if arch not in seen_arch:
            seen_arch.add(arch)
            picked.append(t)
    for t in swe_tasks:
        if len(picked) >= limit:
            break
        picked.append(t)
    tasks = picked[:limit]

    env = PiTerminalEnv(real_swe_max_turns=max_turns, terminal_max_turns=min(max_turns, 10))
    chat_url = f"{base_url}/chat/completions"
    passed = total_turns = total_tok = total_tc = valid_tc = 0
    per_task: list[dict[str, Any]] = []

    for task in tasks:
        tid = str(task.get("task_id"))
        ep_id = f"local_{tid}"
        ep_task = {**task, "_episode_id": ep_id}
        try:
            messages: list[dict[str, Any]] = env.initial_messages(ep_task)
            ws = env._get_or_create_workspace(ep_task)
            ep_tok = ep_turns = 0
            eff_turns = min(max_turns, env.max_turns_for(ep_task))
            for turn in range(eff_turns):
                ep_turns += 1
                try:
                    resp, _dt = _chat(
                        chat_url, model, messages, effort="low", mode=mode,
                        max_tokens=1536, tools=PI_TOOL_SCHEMAS, timeout=240.0,
                    )
                except Exception as exc:
                    per_task.append({"task_id": tid, "ok": False, "turns": ep_turns, "error": str(exc)[:160]})
                    break
                ep_tok += int((resp.get("usage") or {}).get("completion_tokens") or 0)
                msg = resp["choices"][0]["message"]
                tcs = msg.get("tool_calls") or []
                asst_msg: dict[str, Any] = {"role": "assistant", "content": msg.get("content") or ""}
                if tcs:
                    asst_msg["tool_calls"] = tcs
                messages.append(asst_msg)
                if not tcs:
                    break
                for tc in tcs:
                    total_tc += 1
                    fn = tc.get("function") or {}
                    name = str(fn.get("name") or "")
                    raw_args = fn.get("arguments", "{}")
                    if isinstance(raw_args, dict):
                        args_dict, vj = raw_args, True
                    else:
                        try:
                            args_dict = json.loads(str(raw_args) or "{}")
                            vj = isinstance(args_dict, dict)
                            if not vj:
                                args_dict = {}
                        except ValueError:
                            args_dict, vj = {}, False
                    if vj:
                        valid_tc += 1
                    call = ToolCall(name=name, args=args_dict, valid_json=vj, raw=str(raw_args))
                    out, _ok = await ws.execute_tool(call)
                    messages.append({
                        "role": "tool",
                        "tool_call_id": str(tc.get("id") or f"call_{turn}_{total_tc}"),
                        "name": name or "unknown",
                        "content": out,
                    })
            _rew, info = await env.finalize_async(ep_task)
            ok = bool(info.get("is_correct", False))
            passed += int(ok)
            total_turns += ep_turns
            total_tok += ep_tok
            per_task.append({"task_id": tid, "kind": task.get("kind"), "archetype": task.get("archetype"), "ok": ok, "turns": ep_turns, "tokens": ep_tok})
            print(f"    [Pi-local] {tid:44s} -> {'PASS' if ok else 'FAIL'} (turns={ep_turns}, tok={ep_tok})", flush=True)
        finally:
            env.cleanup(ep_id)

    n = max(1, len(tasks))
    res = {
        "benchmark": "pi_terminal_local",
        "n": len(tasks),
        "mean_acc": round(passed / n, 4),
        "passed": passed,
        "avg_turns": round(total_turns / n, 2),
        "avg_tokens": round(total_tok / n, 1),
        "tool_valid_rate": round(valid_tc / max(1, total_tc), 4),
        "elapsed_s": round(time.time() - t0, 1),
        "per_task": per_task,
    }
    print(f"  [Pi-Terminal Local] {passed}/{len(tasks)} ({res['mean_acc']*100:.1f}%) tool_valid={res['tool_valid_rate']*100:.1f}% ({res['elapsed_s']:.0f}s)", flush=True)
    return res


async def run_research_data_local(
    base_url: str,
    model: str,
    mode: str,
    limit: int = 10,
    max_turns: int = 10,
) -> dict[str, Any]:
    """Run held-out Research & Data-Analysis tasks (all 5 families) LIVE via OpenAI tools."""
    t0 = time.time()
    all_tasks = load_research_data_tasks(REPO_ROOT / "data/research_data/test_research_data.jsonl")
    by_fam: dict[str, list[dict[str, Any]]] = {}
    for t in all_tasks:
        by_fam.setdefault(str(t.get("family")), []).append(t)
    tasks: list[dict[str, Any]] = []
    per_fam = max(1, limit // max(1, len(by_fam)))
    for fam in sorted(by_fam):
        tasks.extend(by_fam[fam][:per_fam])
    tasks = tasks[:limit]

    env = ResearchDataEnv(max_turns=max_turns)
    chat_url = f"{base_url}/chat/completions"
    passed = total_turns = total_tok = total_tc = valid_tc = 0
    per_task: list[dict[str, Any]] = []

    for task in tasks:
        tid = str(task.get("task_id"))
        ep_id = f"local_{tid}"
        ep_task = {**task, "_episode_id": ep_id}
        try:
            messages: list[dict[str, Any]] = env.initial_messages(ep_task)
            ws = env._get_or_create_workspace(ep_task)
            ep_tok = ep_turns = 0
            last_content = ""
            for turn in range(max_turns):
                ep_turns += 1
                try:
                    resp, _dt = _chat(
                        chat_url, model, messages, effort="low", mode=mode,
                        max_tokens=1536, tools=RESEARCH_DATA_TOOL_SCHEMAS, timeout=240.0,
                    )
                except Exception as exc:
                    per_task.append({"task_id": tid, "ok": False, "turns": ep_turns, "error": str(exc)[:160]})
                    break
                ep_tok += int((resp.get("usage") or {}).get("completion_tokens") or 0)
                msg = resp["choices"][0]["message"]
                last_content = msg.get("content") or ""
                tcs = msg.get("tool_calls") or []
                asst_msg: dict[str, Any] = {"role": "assistant", "content": last_content}
                if tcs:
                    asst_msg["tool_calls"] = tcs
                messages.append(asst_msg)
                if not tcs:
                    break
                for tc in tcs:
                    total_tc += 1
                    fn = tc.get("function") or {}
                    name = str(fn.get("name") or "")
                    raw_args = fn.get("arguments", "{}")
                    if isinstance(raw_args, dict):
                        args_dict, vj = raw_args, True
                    else:
                        try:
                            args_dict = json.loads(str(raw_args) or "{}")
                            vj = isinstance(args_dict, dict)
                            if not vj:
                                args_dict = {}
                        except ValueError:
                            args_dict, vj = {}, False
                    if vj:
                        valid_tc += 1
                    call = ToolCall(name=name, args=args_dict, valid_json=vj, raw=str(raw_args))
                    out, _ok = await ws.execute_tool(call)
                    messages.append({
                        "role": "tool",
                        "tool_call_id": str(tc.get("id") or f"call_{turn}_{total_tc}"),
                        "name": name or "unknown",
                        "content": out,
                    })
            _rew, info = await env._grade_workspace(ep_task, ws, last_content)
            ok = bool(info.get("is_correct", False))
            passed += int(ok)
            total_turns += ep_turns
            total_tok += ep_tok
            per_task.append({"task_id": tid, "family": task.get("family"), "ok": ok, "turns": ep_turns, "tokens": ep_tok})
            print(f"    [Research-local] {tid:40s} -> {'PASS' if ok else 'FAIL'} (turns={ep_turns}, tok={ep_tok})", flush=True)
        finally:
            env.cleanup(ep_id)

    n = max(1, len(tasks))
    res = {
        "benchmark": "research_data_local",
        "n": len(tasks),
        "mean_acc": round(passed / n, 4),
        "passed": passed,
        "avg_turns": round(total_turns / n, 2),
        "avg_tokens": round(total_tok / n, 1),
        "tool_valid_rate": round(valid_tc / max(1, total_tc), 4),
        "elapsed_s": round(time.time() - t0, 1),
        "per_task": per_task,
    }
    print(f"  [Research-Data Local] {passed}/{len(tasks)} ({res['mean_acc']*100:.1f}%) tool_valid={res['tool_valid_rate']*100:.1f}% ({res['elapsed_s']:.0f}s)", flush=True)
    return res


def run_long_context_local(base_url: str, model: str, mode: str, limit: int = 8) -> dict[str, Any]:
    """Run held-out 11.6K-25.9K Long-Context tasks LIVE inside 32K RTX 2080 VRAM KV."""
    t0 = time.time()
    all_tasks = load_long_context_tasks(REPO_ROOT / "data/long_context/test_long_context.jsonl")
    by_fam: dict[str, list[dict[str, Any]]] = {}
    for t in all_tasks:
        by_fam.setdefault(str(t.get("family")), []).append(t)
    tasks: list[dict[str, Any]] = []
    per_fam = max(1, limit // max(1, len(by_fam)))
    for fam in sorted(by_fam):
        tasks.extend(by_fam[fam][:per_fam])
    tasks = tasks[:limit]

    env = LongContextEnv()
    chat_url = f"{base_url}/chat/completions"
    passed = 0
    total_tok = 0
    for t in tasks:
        resp, _dt = _chat(chat_url, model, env.initial_messages(t), effort="low", mode=mode, max_tokens=1536, timeout=300.0)
        msg = resp["choices"][0]["message"]
        txt = msg.get("content") or ""
        total_tok += int((resp.get("usage") or {}).get("completion_tokens") or 0)
        _, _r, _d, info = env.step(t, txt, 0)
        passed += int(bool(info.get("is_correct")))
    n = max(1, len(tasks))
    res = {
        "benchmark": "long_context_local",
        "n": len(tasks),
        "mean_acc": round(passed / n, 4),
        "passed": passed,
        "avg_tokens": round(total_tok / n, 1),
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(f"  [Long-Context Local 12K-26K] {passed}/{len(tasks)} ({res['mean_acc']*100:.1f}%) ({res['elapsed_s']:.0f}s)", flush=True)
    return res


async def run_fast_quant_local(base_url: str, model: str, mode: str, limit: int = 24) -> dict[str, Any]:
    """Run held-out effort=0.0 Fast-Quant tasks (step-by-step arith + IFEval + code_fast) LIVE."""
    t0 = time.time()
    all_tasks = load_fast_quant_tasks(REPO_ROOT / "data/fast_quant/test_fast_quant.jsonl")
    by_k: dict[str, list[dict[str, Any]]] = {}
    for t in all_tasks:
        by_k.setdefault(str(t.get("kind")), []).append(t)
    tasks = by_k.get("arith_step", [])[:12] + by_k.get("ifeval", [])[:8] + by_k.get("code_fast", [])[:4]
    tasks = tasks[:limit]

    env = FastQuantEnv()
    chat_url = f"{base_url}/chat/completions"
    passed = 0
    rew_sum = 0.0
    total_tok = 0
    for t in tasks:
        resp, _dt = _chat(chat_url, model, env.initial_messages(t), effort="none", mode=mode, max_tokens=1024, timeout=180.0)
        txt = resp["choices"][0]["message"].get("content") or ""
        total_tok += int((resp.get("usage") or {}).get("completion_tokens") or 0)
        _, r, _d, info = await env.step_async(t, txt, 0)
        passed += int(bool(info.get("is_correct")))
        rew_sum += float(r)
    n = max(1, len(tasks))
    res = {
        "benchmark": "fast_quant_local",
        "n": len(tasks),
        "mean_acc": round(passed / n, 4),
        "mean_reward": round(rew_sum / n, 4),
        "passed": passed,
        "avg_tokens": round(total_tok / n, 1),
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(f"  [Fast-Quant Local eff=0] {passed}/{len(tasks)} ({res['mean_acc']*100:.1f}%) rew={res['mean_reward']:.3f} ({res['elapsed_s']:.0f}s)", flush=True)
    return res


def _start_strata_server(cfg_path: Path, port: int, log_path: Path, extra_env: dict[str, str] | None = None) -> tuple[subprocess.Popen[Any], Any]:
    cmd = [
        str(STRATA_PYTHON),
        str(STRATA_SERVER_PY),
        "--engine",
        "strata",
        "--config",
        str(cfg_path),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]
    env = os.environ.copy()
    if extra_env:
        env.update({str(k): str(v) for k, v in extra_env.items()})
    log_f = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(
        cmd,
        cwd=str(STRATA_CWD),
        env=env,
        stdout=log_f,
        stderr=subprocess.STDOUT,
        preexec_fn=os.setsid,
    )
    t0 = time.time()
    while time.time() - t0 < 180:
        if proc.poll() is not None:
            log_f.flush()
            tail = log_path.read_text(errors="ignore")[-2500:]
            raise RuntimeError(f"Strata server exited early (rc={proc.returncode}):\n{tail}")
        try:
            h = _http_get_json(f"http://127.0.0.1:{port}/health", timeout=3.0)
            if h.get("status") == "ok" and h.get("loaded", True):
                return proc, log_f
        except Exception:
            pass
        time.sleep(1.5)
    raise TimeoutError("Timed out waiting for Strata server /health")


def _stop_proc(proc: subprocess.Popen[Any] | None, log_f: Any) -> None:
    if proc is not None:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            proc.wait(timeout=15)
        except Exception:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                pass
    if log_f is not None:
        try:
            log_f.close()
        except Exception:
            pass


async def main_async(args: argparse.Namespace) -> None:
    proc: subprocess.Popen[Any] | None = None
    log_f: Any = None
    td_obj: tempfile.TemporaryDirectory[str] | None = None
    boot_s = 0.0

    try:
        if args.base_url:
            base_url = args.base_url.rstrip("/")
            model = args.model
        else:
            td_obj = tempfile.TemporaryDirectory(prefix="strata_bench_")
            td = Path(td_obj.name)
            extra_env: dict[str, str] | None = None
            if args.strata_config:
                cfg = json.loads(Path(args.strata_config).read_text(encoding="utf-8"))
                cfg["port"] = args.port
                cfg["log"] = str(td / "engine.log")
                if isinstance(cfg.get("env"), dict):
                    extra_env = {str(k): str(v) for k, v in cfg["env"].items()}
                cfg_path = td / "bench_cfg.json"
                cfg_path.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
                model = args.model or str(cfg.get("model_name") or "strata-model")
            elif args.gguf:
                cfg_path = td / "bench_gguf.json"
                model = args.model or args.label
                write_strata_config(
                    cfg_path=cfg_path,
                    gguf_path=Path(args.gguf),
                    model_name=model,
                    port=args.port,
                    dspark_path=None if args.no_dspark else Path(args.dspark),
                    max_context=args.max_context,
                    vram_experts_gb=args.vram_experts_gb,
                )
            else:
                raise SystemExit("Provide --base-url, --strata-config, or --gguf")
            t_boot = time.time()
            proc, log_f = _start_strata_server(cfg_path, args.port, td / "server.log", extra_env=extra_env)
            boot_s = round(time.time() - t_boot, 2)
            base_url = f"http://127.0.0.1:{args.port}/v1"
            print(f"[STRATA] Ready on {base_url} (model={model}, boot={boot_s:.1f}s)", flush=True)

        suites = set(args.suites)
        out: dict[str, Any] = {
            "label": args.label,
            "model": model,
            "mode": args.mode,
            "boot_seconds": boot_s,
            "suites": {},
        }
        if "speed" in suites:
            out["suites"]["speed"] = run_speed_suite(base_url, model, args.mode)
        if "gsm8k_fast" in suites:
            out["suites"]["gsm8k_fast"] = run_gsm8k_fast(base_url, model, args.mode, args.gsm8k_limit)
        if "ifeval_fast" in suites:
            out["suites"]["ifeval_fast"] = run_ifeval_fast(base_url, model, args.mode, args.ifeval_limit)
        if "humaneval_fast" in suites:
            out["suites"]["humaneval_fast"] = await run_humaneval_fast(
                base_url, model, args.mode, args.humaneval_limit
            )
        if "math_low" in suites:
            out["suites"]["math_low"] = run_math_low(base_url, model, args.mode, args.aime_per_bench)
        if "swe_hard_local" in suites:
            out["suites"]["swe_hard_local"] = await run_swe_hard_local(
                base_url, model, args.mode, per_repo=args.swe_per_repo, max_turns=8
            )
        if "real_swe_local" in suites:
            out["suites"]["real_swe_local"] = await run_real_swe_local(
                base_url, model, args.mode, per_repo=args.real_swe_per_repo, max_turns=12
            )
        if "pi_terminal_local" in suites:
            out["suites"]["pi_terminal_local"] = await run_pi_terminal_local(
                base_url, model, args.mode, limit=args.pi_limit, max_turns=12
            )
        if "research_data_local" in suites:
            out["suites"]["research_data_local"] = await run_research_data_local(
                base_url, model, args.mode, limit=args.research_limit, max_turns=10
            )
        if "long_context_local" in suites:
            out["suites"]["long_context_local"] = run_long_context_local(
                base_url, model, args.mode, limit=args.long_ctx_limit
            )
        if "fast_quant_local" in suites:
            out["suites"]["fast_quant_local"] = await run_fast_quant_local(
                base_url, model, args.mode, limit=args.fast_quant_limit
            )

        # Compute clean quality composite across executed accuracy suites
        acc_vals = [
            v["mean_acc"]
            for k, v in out["suites"].items()
            if isinstance(v, dict) and "mean_acc" in v
        ]
        out["overall_quality_avg"] = round(sum(acc_vals) / max(1, len(acc_vals)), 4)

        if args.out_json:
            out_p = Path(args.out_json)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
            print(f"[SAVED] {out_p} (overall_quality_avg={out['overall_quality_avg']*100:.1f}%)", flush=True)
    finally:
        _stop_proc(proc, log_f)
        if td_obj is not None:
            td_obj.cleanup()


def main() -> None:
    p = argparse.ArgumentParser(description="Local RTX 2080 Strata Benchmark Suite")
    p.add_argument("--label", required=True)
    p.add_argument("--base-url", default=None, help="Connect to an already-running OpenAI /v1 server")
    p.add_argument("--strata-config", default=None, help="Path to existing strata-*.json to boot temporarily")
    p.add_argument("--gguf", default=None, help="Path to custom Inkling-2-Mini GGUF to boot via strata-inkling")
    p.add_argument("--dspark", default=str(DEFAULT_DSPARK))
    p.add_argument("--no-dspark", action="store_true")
    p.add_argument("--vram-experts-gb", type=float, default=1.80)
    p.add_argument("--max-context", type=int, default=16384)
    p.add_argument("--port", type=int, default=18087)
    p.add_argument("--model", default="")
    p.add_argument("--mode", choices=["inkling", "qwen"], default="inkling")
    p.add_argument(
        "--suites",
        nargs="+",
        default=["speed", "gsm8k_fast", "ifeval_fast", "humaneval_fast", "math_low", "swe_hard_local"],
    )
    p.add_argument("--gsm8k-limit", type=int, default=20)
    p.add_argument("--ifeval-limit", type=int, default=20)
    p.add_argument("--humaneval-limit", type=int, default=15)
    p.add_argument("--aime-per-bench", type=int, default=6)
    p.add_argument("--swe-per-repo", type=int, default=2)
    p.add_argument("--real-swe-per-repo", type=int, default=2)
    p.add_argument("--pi-limit", type=int, default=10)
    p.add_argument("--research-limit", type=int, default=10)
    p.add_argument("--long-ctx-limit", type=int, default=8)
    p.add_argument("--fast-quant-limit", type=int, default=24)
    p.add_argument("--out-json", required=True)
    asyncio.run(main_async(p.parse_args()))


if __name__ == "__main__":
    main()
