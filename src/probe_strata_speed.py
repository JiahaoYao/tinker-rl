"""Phase 4.0: Local RTX 2080 `strata-inkling 0.1.69` TTFT & Decode Speed Optimization Probe.

Sweeps KV precision (`fp16`, `fp8`, `k8v8`, `k8v4`), VRAM expert budgets, and cold-expert
execution lane (`STRATA_INK_EXACT=0` CPU vs `1` GPU-copy) at 2048-token prompt prefill +
128-token decode on our RTX 2080 (8 GB) to find the fastest TTFT/decode configuration
for custom Inkling-2-Mini GGUFs vs Stock `Inkling-2-Mini-SQ-10.strata`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any

STRATA_INKLING_BIN = Path(
    "/home/jimmy/.local/share/strata/components/shapes/inkling2/engine/0.1.69-linux-x86_64-cuda-cuda13/strata-inkling"
)
DEFAULT_DSPARK = Path("/home/jimmy/Documents/Github/tinker-math-rl/artifacts/base_inkling2_mini/mtp.safetensors")
STOCK_SQ10 = Path("/home/jimmy/.local/share/strata/Strata-data/models/inkling-2-mini/Inkling-2-Mini-SQ-10.strata")
V3_IQ3 = Path("/home/jimmy/Documents/Github/tinker-math-rl/artifacts/phase3_gguf/Inkling-2-Mini-v3-Unified-IQ3_XXS.gguf")


def run_one_bench(
    label: str,
    model_path: Path,
    *,
    kv: str = "fp16",
    vram_experts_gb: float = 1.8,
    prompt_len: int = 2048,
    gen: int = 128,
    dspark: bool = True,
    exact_env: str | None = None,
    cpu_threads: int | None = None,
) -> dict[str, Any]:
    cmd = [
        str(STRATA_INKLING_BIN),
        "--bench",
        "--native",
        str(model_path),
        "--kv",
        kv,
        "--vram-experts-gb",
        f"{vram_experts_gb:.2f}",
        "--prompt-len",
        str(prompt_len),
        "--gen",
        str(gen),
    ]
    if dspark and model_path.suffix == ".gguf" and DEFAULT_DSPARK.is_file():
        cmd += ["--dspark", str(DEFAULT_DSPARK)]
    if cpu_threads is not None:
        cmd += ["--cpu-threads", str(cpu_threads)]
    env = dict(os.environ)
    if exact_env is not None:
        env["STRATA_INK_EXACT"] = exact_env
    else:
        env.pop("STRATA_INK_EXACT", None)

    t0 = time.time()
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=240, env=env)
        out = (res.stdout + "\n" + res.stderr).strip()
        rc = res.returncode
    except subprocess.TimeoutExpired:
        out = "TIMEOUT"
        rc = -1

    prefill_ppts = None
    prefill_s = None
    decode_tps = None
    experts_gpu = None
    free_mib = None
    m = re.search(r"prefill=([0-9.]+)\s+ppts\s+\(([0-9.]+)s\)\s*\|\s*decode=([0-9.]+)\s+tps", out)
    if m:
        prefill_ppts = float(m.group(1))
        prefill_s = float(m.group(2))
        decode_tps = float(m.group(3))
    m_exp = re.search(r"experts=(\d+)\s+GPU0", out)
    if m_exp:
        experts_gpu = int(m_exp.group(1))
    m_free = re.search(r"(\d+)\s+MiB free now", out)
    if m_free:
        free_mib = int(m_free.group(1))

    row = {
        "label": label,
        "model": model_path.name,
        "kv": kv,
        "vram_experts_gb": vram_experts_gb,
        "dspark": dspark,
        "exact_env": exact_env,
        "cpu_threads": cpu_threads,
        "rc": rc,
        "prefill_ppts": prefill_ppts,
        "prefill_2k_s": prefill_s,
        "decode_tps": decode_tps,
        "experts_gpu": experts_gpu,
        "free_vram_mib": free_mib,
        "wall_s": round(time.time() - t0, 1),
        "tail": out[-600:],
    }
    print(
        f"  [PROBE] {label:34s} rc={rc} prefill={prefill_ppts} ppts ({prefill_s}s) | "
        f"decode={decode_tps} tps | gpu_exp={experts_gpu} free={free_mib} MiB",
        flush=True,
    )
    return row


def main() -> None:
    p = argparse.ArgumentParser(description="Probe RTX 2080 strata-inkling speed & TTFT flags")
    p.add_argument("--gguf", type=Path, default=V3_IQ3)
    p.add_argument("--out-json", type=Path, default=Path("results/phase4_0_strata_speed_probe.json"))
    args = p.parse_args()

    configs = [
        ("stock_sq10_default", STOCK_SQ10, dict(kv="fp16", vram_experts_gb=3.20, dspark=False)),
        ("v3_iq3_fp16_v1.80_dspark", args.gguf, dict(kv="fp16", vram_experts_gb=1.80, dspark=True)),
        ("v3_iq3_fp8_v2.20_dspark", args.gguf, dict(kv="fp8", vram_experts_gb=2.20, dspark=True)),
        ("v3_iq3_k8v4_v2.40_dspark", args.gguf, dict(kv="k8v4", vram_experts_gb=2.40, dspark=True)),
        ("v3_iq3_k8v4_v2.40_nodspark", args.gguf, dict(kv="k8v4", vram_experts_gb=2.40, dspark=False)),
        ("v3_iq3_k8v4_v2.40_exact1_gpu", args.gguf, dict(kv="k8v4", vram_experts_gb=2.40, dspark=True, exact_env="1")),
        ("v3_iq3_k8v4_v2.40_t12", args.gguf, dict(kv="k8v4", vram_experts_gb=2.40, dspark=True, cpu_threads=12)),
    ]

    results = []
    for label, mp, kw in configs:
        if not mp.is_file():
            continue
        results.append(run_one_bench(label, mp, **kw))

    out = {
        "strata_pack_note": "strata_pack.py and iq_pack.py target the Qwen/Swift PLE engine; strata-inkling 0.1.69 runs .gguf natively and proprietary .strata v1.1.",
        "results": results,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
