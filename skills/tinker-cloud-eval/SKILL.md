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

## 2. Standard 31-Benchmark + 3-Year AIME `maj@4` Suite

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

### C. Phase 5 5-Suite Specialist & Long-Context Suite (`src/eval_phase5.py`)
Evaluates `long_context` (`n=48`, 11.6K–25.9K tok), `real_swe_v5_hard` (`n=30`, 3 unseen repos), `pi_terminal` (`n=48`, exact `pi` CLI schemas), `research_data` (`n=48`, 5 families), and `fast_quant` (`n=60`, 100% `eff=0.0`):
```bash
/home/jimmy/anaconda3/envs/dl/bin/python src/eval_phase5.py \
  --label <run_label>_p5 --model-path "$SAMPLER" \
  --suites long_context real_swe_v5_hard pi_terminal research_data fast_quant \
  --concurrency 8 --out-json results/<run_label>_p5.json
```

### D. 3-Year AIME `maj@4` (90 Problems: AIME 24/25/26, `eff=0.2`, 8K, `temp=0.6`)
```bash
/home/jimmy/anaconda3/envs/dl/bin/python src/eval_math.py \
  --model-path "$SAMPLER" --benchmarks aime24 aime25 aime26 \
  --num-samples 4 --temperature 0.6 --effort 0.2 --max-tokens 8192 \
  --out-dir results/<run_label>_maj4
```

### E. Regenerate Reports & Static Dashboard
```bash
/home/jimmy/anaconda3/envs/dl/bin/python src/build_phase5_report.py
/home/jimmy/anaconda3/envs/dl/bin/python src/build_html_report.py
```

## 3. Baselines to Beat (Verified 31-Benchmark Cloud Scoreboard)

| Benchmark | Base | `v4-Frontier` | **`v5-Apex s100`** | **`v5-FastQuant s40`** | Specialist Peak |
|---|---:|---:|---:|---:|---|
| Real GitHub OSS SWE (`n=44`, 4 unseen repos, 14t) | 65.9% | 77.3% | 77.3% | **84.1%** (`37/44`) | `v5-Apex s50`: 79.5% |
| Hard Multi-File SWE (`n=40`, 4 unseen repos, 8t) | 40.0% | 75.0% | **82.5%** (`33/40`) | 70.0% | — |
| LeetCode 4t / 1t (`n=30`) | 80.0% / 63.3% | 80.0% / 70.0% | **86.7% / 80.0%** | 80.0% / 73.3% | `v5-Apex s50`: 86.7% / 83.3% |
| Codeforces 4t / 1t (`n=30`) | 30.0% / 33.3% | **60.0% / 50.0%** | **60.0%** / 43.3% | **60.0%** / 43.3% | `v5-Apex s50`: 56.7% 1t |
| OlympiadBench 8K `eff=0.2` (`n=50`) | 6.0% | 38.0% | 36.0% | **44.0%** | `v5-Apex s50`: **46.0%** |
| IFEval `eff=0.0` / `0.2` (`n=60`) | 76.7% / 88.3% | 91.7% / 95.0% | 91.7% / 91.7% | **93.3% / 95.0%** | `v5-Research s80`: **95.0% / 95.0%** |
| GSM8K Fast `eff=0.0` (`n=60`) | 98.3% | 98.3% | 98.3% | **100.0%** | — |
| **19-Bench Core Macro Avg** | **62.32%** | **71.12%** | **71.80%** | 70.96% | `v5-Apex s50`: 71.06% |
| Olympiad 16K `eff=0.7` Greedy / Mean@4 (`pass@4`/`maj@4`) | — | 36.0% / 42.5% (64/54) | **46.0%** / 48.5% (62/56) | 42.0% / **50.5% (68/58)** | — |
| AIME25 16K `eff=0.7` Greedy / Mean@4 (`pass@4`/`maj@4`) | — | 83.3% / 89.2% (97/93) | **90.0%** / 87.5% (**100/97**) | **90.0%** / 81.7% (93/93) | — |
| Codeforces 1t 16K / 4t 32K `eff=0.7` (`n=30`) | — | 60.0% / 50.0% | **66.7% / 53.3%** | 53.3% / **53.3%** | — |
| **7-Bench 16K `eff=0.7` Macro Avg** | — | **57.86%** | **61.43%** (`+3.57pp`) | **59.55%** | — |
| **26-Bench ALL-IN Macro Avg** | — | **67.55%** | **69.00%** (`+1.45pp`) | **67.89%** | — |
| Long-Context (`n=48`, 11.6K–25.9K tok) | 77.1% | 87.5% | 85.4% | **93.8%** | **`v5-Research s80`: 97.9%** |
| Real-OSS SWE v5-Hard (`n=30`, 3 new repos) | 76.7% | 86.7% | 83.3% | 86.7% | **`v5-Pi s60` & `s50`: 90.0%** |
| Pi CLI Terminal Agent (`n=48`, exact `pi` tools) | 81.2% | 83.3% | 83.3% | 87.5% | **`v5-Pi s60`: 89.6%** |
| Research & Data-Analysis (`n=48`, 5 families) | 81.2% | 83.3% | 83.3% | 83.3% | **`v5-Research s80` & `s50`: 89.6%** |
| Fast-Quant (`n=60`, 100% `eff=0.0`) | 91.7% | 93.3% | **96.7%** | **96.7%** | — |
| **5-Suite Phase 5 Macro Avg** | **81.58%** | **86.83%** | 86.42% | **89.58%** | **`v5-Apex s50`: 90.33%** |
| **31-Bench ALL-IN Macro Avg** | — | **70.66%** | **71.81%** (`+1.15pp`) | **71.39%** | — |

## 4. Verification Before Committing Results
- Keep raw per-problem `results/runs/*/eval_step*.json` and `results/phase*_maj4/` gitignored (commit only compact summary JSONs & reports).
- Run secret grep across `results/` and `*.md` before `git add`.
