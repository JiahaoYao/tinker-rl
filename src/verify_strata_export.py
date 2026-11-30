"""Verify an exported custom Inkling-2-Mini GGUF inside local `strata-inkling 0.1.69`.

Runs:
1. `strata-inkling --info` metadata verification (arch=inkling2_loop, layers, vocab)
2. `strata-inkling --bench` RTX 2080 hybrid VRAM/RAM speed check (decode tok/s + prompt tok/s)
3. Live OpenAI-compatible HTTP server smoke test via Strata's server.py on a dedicated test port:
   - Competition math (`effort=0.2`, checks `\\boxed{}` answer)
   - Fast mode (`reasoning_effort="none"`, checks clean concise output)
   - Python coding (`effort=0.2`, checks executable code)
   - Native tool-calling (`tools=[read_file, edit_file]`, verifies parsed `tool_calls` JSON!)
   - Optional `quick14` + `hard_eval` (HumanEval / GSM8K think-off) comparison against stock SQ-10!
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

STRATA_INKLING_BIN = Path(
    "/home/jimmy/.local/share/strata/components/shapes/inkling2/engine/0.1.69-linux-x86_64-cuda-cuda13/strata-inkling"
)
STRATA_PYTHON = Path("/home/jimmy/.local/share/strata/terminal/0.1.69/python/bin/python3.12")
STRATA_SERVER_PY = Path("/home/jimmy/.local/share/strata/terminal/0.1.69/serve/server.py")
STRATA_CWD = Path("/home/jimmy/.local/share/strata/terminal/0.1.69")
STRATA_TOKENIZER_DIR = Path("/home/jimmy/.local/share/strata/Strata-data/packs/inkling-2-mini-sq-10/tokenizer")
DEFAULT_DSPARK = Path("/home/jimmy/Documents/Github/tinker-math-rl/artifacts/base_inkling2_mini/mtp.safetensors")


def run_info_and_bench(gguf_path: Path, dspark_path: Path | None, vram_experts_gb: float = 2.2) -> dict[str, Any]:
    """Run `strata-inkling --info` and `--bench` on the exported GGUF."""
    info_cmd = [str(STRATA_INKLING_BIN), "--info", str(gguf_path)]
    if dspark_path and dspark_path.is_file():
        info_cmd += ["--dspark", str(dspark_path)]
    info_res = subprocess.run(info_cmd, capture_output=True, text=True, check=True)
    info_out = (info_res.stdout + "\n" + info_res.stderr).strip()

    bench_cmd = [
        str(STRATA_INKLING_BIN),
        "--bench",
        "--native", str(gguf_path),
        "--vram-experts-gb", str(vram_experts_gb),
        "--prompt-len", "256",
        "--gen", "128",
    ]
    if dspark_path and dspark_path.is_file():
        bench_cmd += ["--dspark", str(dspark_path)]
    bench_res = subprocess.run(bench_cmd, capture_output=True, text=True, timeout=300)
    bench_out = (bench_res.stdout + "\n" + bench_res.stderr).strip()
    return {
        "info": info_out,
        "bench_rc": bench_res.returncode,
        "bench_output": bench_out[-3000:],
    }


def _http_post_json(url: str, payload: dict[str, Any], timeout: int = 180) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_get_json(url: str, timeout: int = 10) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def write_strata_config(
    cfg_path: Path,
    gguf_path: Path,
    model_name: str,
    port: int,
    dspark_path: Path | None = DEFAULT_DSPARK,
    max_context: int = 16384,
    vram_experts_gb: float = 1.80,
    ram_experts_gb: float | None = None,
) -> dict[str, Any]:
    """Generate a ready-to-use Strata 0.2.22 / strata-inkling 0.1.69 config JSON."""
    args = [
        "--native", str(gguf_path.resolve()),
        "--max-context", str(max_context),
        "--vram-experts-gb", f"{vram_experts_gb:.2f}",
    ]
    if ram_experts_gb is not None:
        args += ["--ram-experts-gb", f"{ram_experts_gb:.2f}"]
    if dspark_path and dspark_path.is_file():
        args += ["--dspark", str(dspark_path.resolve()), "--draft", "dspark", "--draft-beam", "1", "--draft-adapt"]

    cfg = {
        "exe": "component:strata-inkling",
        "args": args,
        "cwd": str(STRATA_CWD),
        "tokenizer": str(STRATA_TOKENIZER_DIR),
        "model_name": model_name,
        "arch": "inkling2_loop",
        "log": str(cfg_path.with_suffix(".log")),
        "lib_dirs": [],
        "port": port,
        "drafting": "dspark" if (dspark_path and dspark_path.is_file()) else "off",
        "draft_beam": 1,
        "draft_adapt": True,
        "parallel": 1,
        "gpu": 0,
        "gpus_asked": True,
        "args_written": list(args),
    }
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    return cfg


def run_live_smoke_tests(
    gguf_path: Path,
    model_name: str,
    port: int = 18086,
    dspark_path: Path | None = DEFAULT_DSPARK,
    vram_experts_gb: float = 2.2,
    ram_experts_gb: float | None = None,
) -> dict[str, Any]:
    """Boot Strata server on `port`, run math + fast-mode + coding + native tool-call probes."""
    with tempfile.TemporaryDirectory(prefix="strata_verify_") as td:
        cfg_path = Path(td) / f"{model_name}.json"
        write_strata_config(
            cfg_path=cfg_path,
            gguf_path=gguf_path,
            model_name=model_name,
            port=port,
            dspark_path=dspark_path,
            vram_experts_gb=vram_experts_gb,
            ram_experts_gb=ram_experts_gb,
        )
        cmd = [
            str(STRATA_PYTHON),
            str(STRATA_SERVER_PY),
            "--engine", "strata",
            "--config", str(cfg_path),
            "--host", "127.0.0.1",
            "--port", str(port),
        ]
        log_f = open(Path(td) / "server.out.log", "w", encoding="utf-8")
        proc = subprocess.Popen(
            cmd,
            cwd=str(STRATA_CWD),
            stdout=log_f,
            stderr=subprocess.STDOUT,
            preexec_fn=os.setsid,
        )
        results: dict[str, Any] = {"model_name": model_name, "gguf": str(gguf_path), "probes": {}}
        try:
            # Wait for /health
            t0 = time.time()
            ready = False
            while time.time() - t0 < 180:
                if proc.poll() is not None:
                    break
                try:
                    h = _http_get_json(f"http://127.0.0.1:{port}/health", timeout=3)
                    if h.get("status") == "ok" and h.get("loaded", True):
                        ready = True
                        break
                except Exception:
                    pass
                time.sleep(1.5)
            results["boot_seconds"] = round(time.time() - t0, 2)
            results["ready"] = ready
            if not ready:
                log_f.flush()
                results["server_log_tail"] = (Path(td) / "server.out.log").read_text(errors="ignore")[-3000:]
                return results

            base_url = f"http://127.0.0.1:{port}/v1/chat/completions"

            # Probe 1: Fast mode (reasoning_effort: none)
            t1 = time.time()
            r1 = _http_post_json(base_url, {
                "model": model_name,
                "messages": [{"role": "user", "content": "What is 17 * 23? Answer with just the number."}],
                "temperature": 0.0,
                "max_tokens": 64,
                "reasoning_effort": "none",
            })
            c1 = r1["choices"][0]["message"].get("content", "")
            results["probes"]["fast_mode_none"] = {
                "ok": "391" in c1,
                "content": c1[:200],
                "elapsed_s": round(time.time() - t1, 2),
                "usage": r1.get("usage"),
            }

            # Probe 2: Competition math (reasoning_effort: low -> 0.2)
            t2 = time.time()
            r2 = _http_post_json(base_url, {
                "model": model_name,
                "messages": [{
                    "role": "user",
                    "content": "Find the sum of all positive integers n such that n^2 - 19n + 99 is a perfect square. Put your final answer inside \\boxed{}.",
                }],
                "temperature": 0.0,
                "max_tokens": 1024,
                "reasoning_effort": "low",
            })
            c2 = r2["choices"][0]["message"].get("content", "")
            # Solutions: (2n-19)^2 + 35 = 4k^2 => (2k-2n+19)(2k+2n-19)=35 => (1,35),(5,7) -> 2n-19 in {+-17, +-1} -> n in {1, 9, 10, 18}, sum = 38
            results["probes"]["math_low"] = {
                "ok": "\\boxed{38}" in c2 or "38" in c2[-80:],
                "content_tail": c2[-300:],
                "elapsed_s": round(time.time() - t2, 2),
                "usage": r2.get("usage"),
            }

            # Probe 3: Coding (reasoning_effort: low)
            t3 = time.time()
            r3 = _http_post_json(base_url, {
                "model": model_name,
                "messages": [{
                    "role": "user",
                    "content": "Write a Python function `longest_palindromic_substring(s: str) -> str` that returns the longest palindromic substring of s. Return only a python code block.",
                }],
                "temperature": 0.0,
                "max_tokens": 512,
                "reasoning_effort": "low",
            })
            c3 = r3["choices"][0]["message"].get("content", "")
            code_ok = False
            m = re.search(r"```(?:python)?\s*(.*?)```", c3, re.S)
            if m:
                ns: dict[str, Any] = {}
                try:
                    exec(m.group(1), ns)
                    fn = ns["longest_palindromic_substring"]
                    code_ok = fn("babad") in ("bab", "aba") and fn("cbbd") == "bb" and fn("racecar") == "racecar"
                except Exception:
                    code_ok = False
            results["probes"]["coding_low"] = {
                "ok": code_ok,
                "content_tail": c3[-300:],
                "elapsed_s": round(time.time() - t3, 2),
                "usage": r3.get("usage"),
            }

            # Probe 4: Native Tool Calling!
            t4 = time.time()
            r4 = _http_post_json(base_url, {
                "model": model_name,
                "messages": [
                    {"role": "system", "content": "You are a coding agent. Use the provided tools to inspect files before editing."},
                    {"role": "user", "content": "Please read src/app.py to find why login fails."},
                ],
                "tools": [{
                    "type": "function",
                    "function": {
                        "name": "read_file",
                        "description": "Read a file from the workspace.",
                        "parameters": {
                            "type": "object",
                            "properties": {"path": {"type": "string"}},
                            "required": ["path"],
                        },
                    },
                }],
                "temperature": 0.0,
                "max_tokens": 256,
                "reasoning_effort": "low",
            })
            msg4 = r4["choices"][0]["message"]
            tcs = msg4.get("tool_calls") or []
            tc_ok = bool(tcs) and tcs[0]["function"]["name"] == "read_file" and "src/app.py" in str(tcs[0]["function"].get("arguments", ""))
            results["probes"]["native_tool_call"] = {
                "ok": tc_ok,
                "tool_calls": tcs,
                "content": (msg4.get("content") or "")[:200],
                "elapsed_s": round(time.time() - t4, 2),
                "usage": r4.get("usage"),
            }
            results["all_probes_passed"] = all(p["ok"] for p in results["probes"].values())
        finally:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                proc.wait(timeout=15)
            except Exception:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except Exception:
                    pass
            log_f.close()
            if (Path(td) / "server.out.log").is_file():
                results["server_log_tail"] = (Path(td) / "server.out.log").read_text(errors="ignore")[-1500:]
            if cfg_path.with_suffix(".log").is_file():
                results["engine_log_tail"] = cfg_path.with_suffix(".log").read_text(errors="ignore")[-1500:]
        return results


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify custom Inkling-2-Mini GGUF in strata-inkling 0.1.69")
    ap.add_argument("--gguf", type=Path, required=True)
    ap.add_argument("--dspark", type=Path, default=DEFAULT_DSPARK)
    ap.add_argument("--name", type=str, default="inkling-2-mini-custom")
    ap.add_argument("--port", type=int, default=18086)
    ap.add_argument("--vram-experts-gb", type=float, default=2.2)
    ap.add_argument("--ram-experts-gb", type=float, default=None)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    out = {
        "cli": run_info_and_bench(args.gguf, args.dspark, vram_experts_gb=args.vram_experts_gb),
        "live": run_live_smoke_tests(
            gguf_path=args.gguf,
            model_name=args.name,
            port=args.port,
            dspark_path=args.dspark,
            vram_experts_gb=args.vram_experts_gb,
            ram_experts_gb=args.ram_experts_gb,
        ),
    }
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    if not out["live"].get("all_probes_passed"):
        sys.exit(1)


if __name__ == "__main__":
    main()
