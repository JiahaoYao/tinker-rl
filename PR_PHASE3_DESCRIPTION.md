# Phase 3: Unified Math + Native-Tool Agentic SWE RL & Local RTX 2080 Strata GGUF Deployment

## Summary
End-to-end execution of Phases 0–4 on **`thinkingmachines/Inkling-2-Mini:peft:65536:free`** at **`$0.0000` total cost** (`887.6M` free tokens), producing **`Inkling-2-Mini-v3-Unified`** — a single rank-32 LoRA specialist that improves **17 of 18 held-out cloud benchmarks (0 regressions)** and deploys natively into local **`strata-inkling 0.1.69`** on an 8 GB RTX 2080 in both **`IQ3_XXS`** (`12.66 GB`) and **`IQ4_XS`** (`15.08 GB`) dynamic imatrix GGUFs.

## Key Cloud Results (`phase3_p3a_full_agentic_s100_best_s50`, 0% Train/Test Overlap)

| Axis | Metric | Base | P3-B (SFT→RL) | **P3-A Champion** | Δ vs Base |
|---|---|---:|---:|---:|---:|
| **Axis 1: Hard Multi-File SWE** | 4 Unseen Repos, 8t (`n=40`) | 40.0% | 67.5% | **72.5%** | **+32.5pp** |
| **Axis 2: Native-Tool Code** | Codeforces 4-Turn (`n=30`) | 33.3% | 50.0% | **56.7%** | **+23.4pp** |
| **Axis 3: Single-Turn Code** | HumanEval+ Fast `eff=0.0` (`n=50`) | 84.0% | 94.0% | **96.0%** | **+12.0pp** |
| **Axis 3: Single-Turn Code** | LeetCode 1-Turn (`n=30`) | 63.3% | 80.0% | **83.3%** | **+20.0pp** |
| **Axis 4: Competition Math** | 6-Bench Avg (`n=240`, 8K) | 62.5% | 67.2% | **68.8%** | **+6.3pp** |
| **Axis 4: Competition Math** | OlympiadBench (`n=50`) | 6.0% | 12.0% | **22.0%** | **+16.0pp (3.7×)** |
| **Axis 4: Competition Math** | 3-Year AIME `maj@4` (`n=90`) | — | — | **93.3%** | A24 96.7% / A25 86.7% / A26 96.7% |
| **Axis 5: Fast Mode (`eff=0`)** | IFEval (`n=60`) / GSM8K (`n=60`) | 85.0% / 98.3% | 91.7% / 98.3% | **91.7% / 100.0%** | **+6.7pp / +1.7pp** |
| **Overall** | **18-Benchmark Macro Average** | **62.1%** | **69.3%** | **71.0%** | **+8.9pp** |

## Local RTX 2080 `strata-inkling 0.1.69` Benchmarks

| Local Model | Decode tok/s | GSM8K Fast | IFEval Fast | HumanEval+ Fast | AIME Low | **Live SWE-Hard 8t** | Quality Avg |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stock Inkling-2-Mini SQ-10 (.strata, 10.5 GB) | 21.1 | 50.0% | 60.0% | 93.3% | 91.7% | **25.0%** (2/8) | **64.0%** |
| Inkling-2-Mini-v3-Unified IQ3_XXS (.gguf, 12.7 GB) | 16.1 | 75.0% | 65.0% | 93.3% | 100.0% | **62.5%** (5/8) | **79.2%** |
| Inkling-2-Mini-v3-Unified IQ4_XS (.gguf, 15.1 GB) | 13.8 | 50.0% | 75.0% | 93.3% | 100.0% | **50.0%** (4/8) | **73.7%** |
| Local Qwen3.8-Flash-Next Q2_0 (.gguf) | 39.6 | 100.0% | 70.0% | 100.0% | 100.0% | **12.5%** (1/8) | **76.5%** |

## Reports & Key New Files
- `PLAN_PHASE3.md` — Full Phase 0–4 engineering blueprint
- `results/phase3_report.md` & `results/phase3_report.html` — Full Phase 3 report + interactive SVG charts
- `results/dashboard.html` — Updated static experiment dashboard (`7` baselines, `20` runs)
- `src/export_strata_gguf.py`, `src/verify_strata_export.py`, `src/bench_local_strata.py` — Streaming LoRA→GGUF merger, RAM-resident `imatrix` pipeline, and local Strata benchmark suite
- `src/agentic_tools.py`, `src/swe_env.py`, `src/swe_hard_factory.py`, `src/swe_hard/`, `src/ifeval_env.py`, `src/unified_env.py`, `src/eval_phase3.py` — Native-tool agentic SWE/coding/IFEval environments & 5-axis eval harness
- `src/qwen_hint_distill.py`, `src/swe_hint_distill.py`, `src/build_stage3a_mix.py` — Local Qwen3.8 Q2_0 STaR-Hint distillation pipeline
- `configs/strata/strata-inkling-2-mini-v3-{iq3,iq4}.json` — Ready-to-run local Strata 0.1.69 configs

## Test & Cost Verification
- `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest -v tests/test_framework.py tests/test_phase3.py` — **`31/31` passed**
- Tinker billing (`2026-11-20` to `2026-11-30`): **`$0.0000`** (`887.6M` free tokens, `13` pruned checkpoints)