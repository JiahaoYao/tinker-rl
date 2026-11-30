# Phase 4: `Inkling-2-Mini-v4-Frontier-Agent` — 16K/32K Long-Horizon RL, Real-World Open-Source SWE & Native `.strata` SQ-10 / SQ-9-Fast RTX 2080 Deployment ($0.00)

## Summary
Pushes `thinkingmachines/Inkling-2-Mini:peft:65536:free` strictly at **`$0.000000`** (`1.85B` cumulative free tokens, `$0.00` storage) from our Phase 3 Champion (`v3-Unified`) to **`v4-Frontier-Agent`** (`phase4_v4a_long_horizon_rl_s100_best_s100`):

- **26-Benchmark All-In Cloud Macro Avg:** **`66.11%` → `67.55%` (`+1.44pp`)** (19 Core 6-Axis + 7 Long-Horizon 16K `effort=0.7`).
- **16K `effort=0.7` High-Effort Scaling (`+4.95pp` avg):** OlympiadBench greedy **2.0×** (`18.0% → 36.0%`, `pass@4=64.0%`, `maj@4=54.0%`, trunc `-31.5pp`), AIME25 greedy **`70.0% → 83.3%` (`+13.3pp`)**.
- **Real-World Open-Source GitHub SWE (`n=44`, 4 completely disjoint unseen OSS repos: `pygments`, `marshmallow`, `tenacity`, `iniconfig`):** Base `65.9%` → `v3-Unified` `70.5%` → **`v4-Frontier-Agent` `77.3%` (`34/44`, `+6.8pp` vs v3, `+11.4pp` vs Base)**.
- **Hard Multi-File SWE (`n=40`, 8t):** **`75.0%`** (`+2.5pp` vs v3, `+35.0pp` vs Base, `0.0%` trunc).
- **OlympiadBench 8K (`eff=0.2`):** **`38.0%`** (**`+16.0pp` vs v3**, **`6.3×` Base**) | **New All-Time 3-Year AIME `maj@4` Record:** **`94.4%` (`85/90`)** (`96.7% / 93.3% / 93.3%`).
- **Zero Fast-Mode Regression (`effort=0.0`):** IFEval Fast **`91.7%`** (tie), IFEval Low **`95.0%`** (new peak), GSM8K Fast **`98.3%`**, HumanEval+ Fast **`94.0%`** / Low **`96.0%`**.
- **Local RTX 2080 8 GB Native `.strata` + GGUF Benchmarks (6-Suite Avg incl. Live Real OSS SWE):** Stock SQ-10 `57.5%` (`4.39s` TTFT, `21.1 tok/s`) · **`v4-Frontier SQ-10 (.strata, 10.47 GB)` `65.7%`** (**`3.90s` TTFT, `23.3–33.2 tok/s`, Live Real OSS SWE `62.5%` = 2.5× Stock SQ-10**) · **`v4-Frontier SQ-9-Fast (.strata, 8.95 GB)` `64.9%`** (**`0.47s` short / `3.89s` 2.3K TTFT, `28.1–42.7 tok/s` = 2.54× GGUF, `1,789` VRAM experts**) · **`v4-Frontier IQ3_XXS (.gguf, 12.66 GB)` `74.2%`** (Live Real OSS SWE `62.5%`, Live SWE-Hard `62.5%`).

## What Changed
- **Phase 4.0:** Added `src/eval_phase4_ceiling.py`, `results/phase4_0_ceiling_v3_16k_eff07.json`, `results/phase4_0_strata_speed_probe.json`, and `LOOP_CORE_UD` dynamic quantization in `src/export_strata_gguf.py`.
- **Phase 4.1:** Added `src/real_swe_env.py` (`RealRepoSWEEnv` + anti-cheat single-commit repo init + anti-test-tampering `bwrap` verification), `src/build_real_swe.py` (`240` train / `44` disjoint test tasks across 12 real GitHub repos), `src/mine_phase4_hard.py` (`294` cross-contender P3-A + P3-B verified synthesis traces), deepened BigCodeBench library inspection in `src/coding_env.py`, wired `real_swe` & `--length-bonus` into `src/unified_env.py`, `src/async_trainer.py`, and `src/eval_phase3.py`, and added `tests/test_phase4.py` (`36/36` unit tests pass).
- **Phase 4.2 & 4.3:** Added `configs/phase4_v4a_long_horizon_rl.yaml`, `configs/phase4_v4b_kl_sft.yaml`, `configs/phase4_v4b_long_horizon_rl.yaml`, full cloud eval JSONs (`phase4_eval_v4a_*`, `phase4_eval_v4b_*`, `phase4_champion_maj4_summary.json`).
- **Phase 4.4 & Native `.strata` Exporter:** Added `src/export_strata_sq10.py` (native 6-section `.strata` v1.1 packer with Stock-GPTQ-Anchored Unbiased LoRA Merge + imatrix-weighted `sq9_fast` / `sq8_turbo` high-VRAM presets), live `real_swe_local` suite in `src/bench_local_strata.py`, archived Strata configs in `configs/strata/strata-inkling-2-mini-v4-{sq10,sq9-fast,iq3}.json`, local RTX 2080 benchmark JSONs (`results/local_bench_*`), `src/build_phase4_report.py`, `results/phase4_report.md`, `results/phase4_report.html`, `AGENTS.md`, `MEMORY.md`, and updated `results/dashboard.html`.

## Verification
- `pytest -q tests/test_framework.py tests/test_phase3.py tests/test_phase4.py` → **`36/36 passed`**.
- `tinker -f json billing usage` → **`$0.000000`** across `1.85B` free tokens & `$0.00` storage.
- `strata-inkling --selfcheck --verify-hash` **PASS** on `SQ-10.strata` (`KLD=0.0038`) and `SQ-9-Fast.strata` + full 7-suite live RTX 2080 HTTP benchmarks (`100.0%` tool validity).
