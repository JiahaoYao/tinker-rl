---
name: tinker-cloud-eval
description: >-
  Evaluate Tinker sampler checkpoints (`sampler_weights/...`) across the 19-benchmark
  6-axis suite, 7-benchmark 16K/32K high-effort (`effort=0.7`) ceiling suite, and
  3-year AIME `maj@4` suite, and regenerate Phase reports & HTML dashboards. Use when
  benchmarking a newly trained RL/SFT checkpoint against Base, v3-Unified, and v4-Frontier.
---

# Tinker Cloud Evaluation & Reporting Runbook

## 1. Prerequisites
```bash
set -a && source /home/jimmy/.secrets && set +a
cd /home/jimmy/Documents/Github/tinker-math-rl
SAMPLER="<tinker://.../sampler_weights/...>"
```
- Always use a `sampler_weights/...` URI (free on `Inkling-2-Mini:peft:65536:free`).
- All SWE & coding evaluations execute inside `bwrap --unshare-net --unshare-pid` with untouched hidden tests.

## 2. Standard 26-Benchmark + 3-Year AIME `maj@4` Suite

### A. Core 19-Benchmark 6-Axis Suite (`eff=0.2` & `0.0`, 8K + 32K Real SWE)
```bash
/home/jimmy/anaconda3/envs/dl/bin/python src/eval_phase3.py \
  --label <run_label>_6axis --model-path "$SAMPLER" \
  --axes real_swe swe code_agentic code_single math fast \
  --swe-path data/swe/test_swe_hard.jsonl \
  --real-swe-path data/swe/test_real_swe.jsonl \
  --out-json results/<run_label>_6axis.json
```

### B. Long-Horizon 16K/32K `effort=0.7` Ceiling Suite (7 Benchmarks)
```bash
/home/jimmy/anaconda3/envs/dl/bin/python src/eval_phase4_ceiling.py \
  --label <run_label>_16k_eff07 --model-path "$SAMPLER" \
  --effort 0.7 --max-tokens 16384 --maj-k 4 \
  --out-json results/<run_label>_16k_eff07.json
```

### C. 3-Year AIME `maj@4` (90 Problems: AIME 24/25/26, `eff=0.2`, 8K, `temp=0.6`)
```bash
/home/jimmy/anaconda3/envs/dl/bin/python src/eval_math.py \
  --model-path "$SAMPLER" --benchmarks aime24 aime25 aime26 \
  --num-samples 4 --temperature 0.6 --effort 0.2 --max-tokens 8192 \
  --out-dir results/<run_label>_maj4
```

### D. Regenerate Reports & Static Dashboard
```bash
/home/jimmy/anaconda3/envs/dl/bin/python src/build_phase4_report.py
/home/jimmy/anaconda3/envs/dl/bin/python src/build_html_report.py
```

## 3. Baselines to Beat (Verified Cloud Scoreboard)

| Benchmark | Base | `v3-Unified` | **`v4-Frontier-Agent`** |
|---|---:|---:|---:|
| Real GitHub OSS SWE (`n=44`, 4 unseen repos, 14t) | 65.9% | 70.5% | **77.3%** (`34/44`) |
| Hard Multi-File SWE (`n=40`, 4 unseen repos, 8t) | 40.0% | 72.5% | **75.0%** (`30/40`) |
| Codeforces 4t / 1t (`n=30`) | 30.0% / 33.3% | 56.7% / 40.0% | **60.0% / 50.0%** |
| LeetCode 4t / 1t (`n=30`) | 80.0% / 63.3% | **83.3% / 83.3%** | 80.0% / 70.0% |
| BigCodeBench-Hard 4t / 1t (`n=40`) | 25.0% / 20.0% | 27.5% / 25.0% | 27.5% / 22.5% |
| HumanEval+ (`eff=0.2` / `0.0`, `n=50`) | 92.0% / 84.0% | **96.0% / 96.0%** | **96.0%** / 94.0% |
| OlympiadBench 8K `eff=0.2` (`n=50`) | 6.0% | 22.0% | **38.0%** |
| IFEval `eff=0.0` / `0.2` (`n=60`) | 76.7% / 88.3% | 91.7% / 93.3% | **91.7% / 95.0%** |
| **19-Bench Core Macro Avg** | **62.32%** | **70.97%** | **71.12%** |
| OlympiadBench 16K `eff=0.7` Greedy / Mean@4 (`pass@4`) | — | 18.0% / 33.0% (52%) | **36.0% / 42.5% (64%)** |
| AIME25 16K `eff=0.7` Greedy / Mean@4 | — | 70.0% / 86.7% | **83.3% / 89.2%** |
| **7-Bench 16K `eff=0.7` Macro Avg** | — | **52.91%** | **57.86%** |
| **26-Bench ALL-IN Macro Avg** | — | **66.11%** | **67.55%** |
| **3-Year AIME `maj@4` (90 probs)** | **87.8%** | **93.3%** | **94.4%** (`85/90`) |

## 4. Verification Before Committing Results
- Keep raw per-problem `results/runs/*/eval_step*.json` and `results/phase*_maj4/` gitignored (commit only compact summary JSONs & reports).
- Run secret grep across `results/` and `*.md` before `git add`.
