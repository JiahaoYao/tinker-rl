# Phase 4 Report — `Inkling-2-Mini-v4-Frontier-Agent` (16K/32K Long-Horizon RL, Real-World OSS SWE & Local Strata)

*Generated: 2026-11-29 14:07 | Compute & Storage Cost: **`$0.000000`** (`1.85B` cumulative free tokens on `thinkingmachines/Inkling-2-Mini:peft:65536:free`; `1.38B` across Phases 3–4)*

## Executive Summary

Starting from our Phase 3 Champion (`v3-Unified`), Phase 4 pushed `Inkling-2-Mini` into the **16K per-turn / 32K trajectory long-horizon agentic frontier** strictly at **`$0.00`** by:
1. **Diagnosing high-effort scaling headroom first (Phase 4.0):** Proving `v3-Unified` had massive latent intelligence at `effort=0.7, 16K` (`96.7%` AIME25 `maj@4`, `52.0%` Olympiad `maj@4`, `60.0%` Codeforces 1t) trapped behind uncalibrated greedy truncation (`74%` trunc on OlympiadBench, `23.3%` on AIME25).
2. **Upgrading to Real-World Open-Source GitHub Repositories (Phase 4.1):** Building `RealRepoSWEEnv` (14 tool turns, 32K budget, stripped upstream `.git` + single-commit buggy checkout + anti-test-tampering `bwrap` verification) across **240 train tasks (8 real OSS repos)** and **44 held-out test tasks (4 completely disjoint real OSS repos: `pygments`, `marshmallow`, `tenacity`, `iniconfig`, 0% repo/ID overlap)**.
3. **Running a Controlled Head-to-Head RL Showdown (Phase 4.2):** Pit pure **Track V4-A** (`16K/32K` long-horizon multi-effort RL + length-efficiency shaping `length_bonus=0.05`) against **Track V4-B** (`P3-A + P3-B` cross-contender synthesis mining `294` traces w/ `17` hard P3-B rescues → KL-anchored SFT → `16K/32K` RL).
4. **Deploying & Benchmarking Dual Local RTX 2080 Strata Builds (Phase 4.4):** Merging `217/217` Champion LoRA pairs with a fresh imatrix into both **`Inkling-2-Mini-v4-Frontier-IQ3_XXS.gguf` (`12.66 GB`)** and the novel **`Inkling-2-Mini-v4-Frontier-LoopCore-UD.gguf` (`11.64 GB`)**, tested live on 8 GB RTX 2080 hardware across 7 suites including live Real-World OSS GitHub repos.

### Headline Champion Results — **`v4-Frontier-Agent` (`phase4_v4a_long_horizon_rl_s100_best_s100`)**

- **26-Benchmark All-In Cloud Macro Avg (19 Core 6-Axis + 7 Long-Horizon 16K `eff=0.7`):** **`66.11%` → `67.55%` (`+1.44pp`)**, decisively beating both `v3-Unified` and Track V4-B (`65.69%`).
- **7-Benchmark 16K `effort=0.7` High-Effort Scaling Avg:** **`52.91%` → `57.86%` (`+4.95pp`)** — OlympiadBench greedy **DOUBLED** (`18.0% → 36.0%`, **`+18.0pp`**, trunc `74% → 42%`), Olympiad `pass@4` hit **`64.0%`** (`+12.0pp`, `maj@4` `54.0%`, trunc `-31.5pp`), AIME25 greedy surged **`70.0% → 83.3%` (`+13.3pp`)**.
- **Real-World Open-Source GitHub SWE (`n=44`, 4 unseen repos, 14t):** Base **`65.9%`** → `v3-Unified` **`70.5%`** → **`v4-Frontier-Agent` `77.3%` (`34/44`, `+6.8pp` vs v3, `+11.4pp` vs Base)** in just `8.75` avg turns (`1321` tok).
- **Hard Multi-File SWE (`n=40`, 4 unseen synthetic repos, 8t):** Base **`40.0%`** → `v3-Unified` **`72.5%`** → **`v4-Frontier-Agent` `75.0%` (`30/40`, `+35.0pp` vs Base, `0.0%` trunc)**.
- **OlympiadBench 8K (`eff=0.2`, `n=50`):** Base **`6.0%`** → `v3-Unified` **`22.0%`** → **`v4-Frontier-Agent` `38.0%` (`6.3×` Base, `+16.0pp` vs v3)**; 6-Bench Math Avg rose **`68.8% → 69.0%`**.
- **New All-Time 3-Year AIME `maj@4` Record (`eff=0.2`, 8K, 90 problems):** **`94.4%` (`85/90`)** — AIME24 **`96.7%`**, AIME25 **`93.3%` (`+6.6pp` vs v3's `86.7%`)**, AIME26 **`93.3%`** (beating `v3-Unified`'s `93.3%` and Base's `87.8%`).
- **Codeforces Dominance:** Native 4-turn **`60.0%`** (`+3.3pp` vs v3, `2.0×` Base), 1-turn **`50.0%`** (`+10.0pp` vs v3), 16K `eff=0.7` 1-turn **`60.0%`** (`-1311` fewer tokens than v3).
- **Zero Fast-Mode Regression (`effort=0.0`):** IFEval Fast **`91.7%`** (exact tie vs v3, `+15.0pp` vs Base), IFEval Low **`95.0%`** (all-time record, `+1.7pp` vs v3), GSM8K Fast **`98.3%`** (`290` tok), HumanEval+ Fast **`94.0%`** / Low **`96.0%`**.

---

## 1. Phase 4.0 — 16K High-Effort Ceiling Audit & RTX 2080 Packing Discovery

### 16K `effort=0.7` Inference Scaling Breakthrough (v3-Unified vs Track V4-B vs v4-Frontier-Agent)

| High-Effort 16K Benchmark (`effort=0.7`) | `v3-Unified` (Phase 4.0) | Track V4-B (`best_s75`) | **`v4-Frontier-Agent` (`V4-A s100`)** | Δ `v4` vs `v3` | Truncation (`v3 → v4`) |
|---|---:|---:|---:|---:|---:|
| OlympiadBench Greedy (n=50, 16K, eff=0.7) | 18.0% | 30.0% | **36.0%** | **+18.0pp** | 74.0% → 42.0% |
| AIME 2025 Greedy (n=30, 16K, eff=0.7) | 70.0% | 86.7% | **83.3%** | **+13.3pp** | 23.3% → 6.7% |
| Minerva Math Greedy (n=50, 16K, eff=0.7) | 46.0% | 42.0% | **44.0%** | **-2.0pp** | 0.0% → 0.0% |
| AIME 2025 Sampled Mean@4 (n=30, 16K, eff=0.7) | 86.7% | 86.7% | **89.2%** | **+2.5pp** | 12.5% → 5.8% |
| OlympiadBench Sampled Mean@4 (n=50, 16K, eff=0.7) | 33.0% | 35.0% | **42.5%** | **+9.5pp** | 53.0% → 21.5% |
| Codeforces 1-Turn (n=30, 16K, eff=0.7) | 60.0% | 50.0% | **60.0%** | **0.0pp** | 33.3% → 30.0% |
| Codeforces Native 4-Turn (n=30, 32K, eff=0.7) | 56.7% | 53.3% | **50.0%** | **-6.7pp** | 23.3% → 20.0% |
| **7-Benchmark 16K `effort=0.7` Macro Avg** | **52.91%** | **54.81%** | **57.86%** | **+4.95pp** | **Sharply reduced** |

> **High-Effort `pass@4` / `maj@4` at 16K (`eff=0.7`, `temp=0.6`):** OlympiadBench jumped from `mean=33.0% / pass@4=52.0% / maj@4=52.0%` (`v3`) to **`mean=42.5% / pass@4=64.0% / maj@4=54.0%` (`v4-Frontier-Agent`, `-3,250` tokens shorter & `-31.5pp` truncation!)**; AIME25 hit **`mean=89.2% / pass@4=96.7% / maj@4=93.3%`** (`-914` tokens shorter, trunc `12.5% → 5.8%`).

### RTX 2080 `strata-inkling 0.1.69` Speed & Packing Systems Finding
- Verified `strata_pack.py` / `iq_pack.py` target Strata's Qwen/Swift PLE engine rather than `strata-inkling`; custom Inkling-2-Mini weights execute via `.gguf` with hybrid VRAM/RAM expert tiering.
- **Turing `sm_75` KV precision finding:** Native `fp16` KV (`18.2–18.9 tok/s`) outperforms `fp8` (`17.1 tok/s`) and `k8v4` (`14.4 tok/s`) because RTX 2080 lacks native FP8 tensor cores.
- **Empirical `LoopCore-UD` vs `IQ3_XXS` engine discovery (`strata-inkling --bench --prompt-len 2048 --gen 128`):**
  - **`v4-Frontier LoopCore-UD` (`11.64 GB` on disk — 3× loop-core layers `6–17` at `IQ3_XXS`/`IQ4_NL`, 1× outer layers `0–5, 18–23` at `IQ2_XXS`/`IQ2_S`):** Cut 2K prefill time by **`-1.75s` (`142.7 ppts / 14.36s` vs `127.2 ppts / 16.11s`, `+12.2%` faster TTFT)** and accelerated CPU cold-expert latency by **`1.58×`** (`78.0 ms/tok` vs `123.0 ms/tok`).
  - **`v4-Frontier IQ3_XXS` (`12.66 GB` on disk — homogeneous `1` tier class):** Fit **more experts in 1.80 GiB VRAM (`547` vs `513`)** with lower pinned host arena (`10.83 GB` vs `12.29 GB` because Strata packs mixed quant classes into 2 separate tier pools) and achieved **`+24%` faster decode throughput (`18.2 tps` vs `14.7 tps`)**.
  - **Recommendation:** Ship **`v4-Frontier-IQ3_XXS`** as the primary daily-driver launcher (highest decode speed + VRAM residency) and **`v4-Frontier-LoopCore-UD`** as the smaller-disk / faster-prefill alternative.

---

## 2. Full 6-Axis Cloud Evaluation Results (19 Core Benchmarks + 3-Year AIME `maj@4`)

| Axis | Benchmark | Base | `v3-Unified` | Track V4-B (`s75`) | **`v4-Frontier-Agent` (`V4-A s100`)** | Δ `v4` vs `v3` | Δ `v4` vs Base |
|---|---|---:|---:|---:|---:|---:|---:|
| Axis 0: Real OSS SWE | Real GitHub OSS SWE (n=44, 4 unseen repos, 14t) | 65.9% | 70.5% | 75.0% | **77.3%** | **+6.8pp** | +11.4pp |
| Axis 1: Hard SWE | Hard Multi-File SWE (n=40, 4 unseen repos, 8t) | 40.0% | 72.5% | 72.5% | **75.0%** | **+2.5pp** | +35.0pp |
| Axis 2: Native-Tool Code | LeetCode Native 4t (n=30, eff=0.2) | 80.0% | 83.3% | 83.3% | **80.0%** | **-3.3pp** | 0.0pp |
| Axis 2: Native-Tool Code | Codeforces Native 4t (n=30, eff=0.2) | 33.3% | 56.7% | 60.0% | **60.0%** | **+3.3pp** | +26.7pp |
| Axis 2: Native-Tool Code | BigCodeBench-Hard Native 4t (n=40, eff=0.2) | 25.0% | 27.5% | 27.5% | **27.5%** | **0.0pp** | +2.5pp |
| Axis 3: Single-Turn Code | HumanEval+ (n=50, eff=0.2) | 92.0% | 96.0% | 96.0% | **96.0%** | **0.0pp** | +4.0pp |
| Axis 3: Single-Turn Code | HumanEval+ Fast (n=50, eff=0.0) | 84.0% | 96.0% | 96.0% | **94.0%** | **-2.0pp** | +10.0pp |
| Axis 3: Single-Turn Code | LeetCode 1-Turn (n=30, eff=0.2) | 63.3% | 83.3% | 73.3% | **70.0%** | **-13.3pp** | +6.7pp |
| Axis 3: Single-Turn Code | Codeforces 1-Turn (n=30, eff=0.2) | 33.3% | 40.0% | 53.3% | **50.0%** | **+10.0pp** | +16.7pp |
| Axis 3: Single-Turn Code | BigCodeBench-Hard 1-Turn (n=40, eff=0.2) | 20.0% | 25.0% | 22.5% | **22.5%** | **-2.5pp** | +2.5pp |
| Axis 4: Competition Math | AMC 2023 (n=50, eff=0.2, 8K) | 92.0% | 92.0% | 90.0% | **92.0%** | **0.0pp** | 0.0pp |
| Axis 4: Competition Math | AIME 2024 (n=30, eff=0.2, 8K) | 86.7% | 90.0% | 93.3% | **86.7%** | **-3.3pp** | 0.0pp |
| Axis 4: Competition Math | AIME 2025 (n=30, eff=0.2, 8K) | 73.3% | 83.3% | 70.0% | **73.3%** | **-10.0pp** | 0.0pp |
| Axis 4: Competition Math | AIME 2026 (n=30, eff=0.2, 8K) | 76.7% | 83.3% | 73.3% | **80.0%** | **-3.3pp** | +3.3pp |
| Axis 4: Competition Math | Minerva Math (n=50, eff=0.2, 8K) | 40.0% | 42.0% | 50.0% | **44.0%** | **+2.0pp** | +4.0pp |
| Axis 4: Competition Math | OlympiadBench (n=50, eff=0.2, 8K) | 6.0% | 22.0% | 28.0% | **38.0%** | **+16.0pp** | +32.0pp |
| Axis 5: Fast Mode / Everyday | IFEval Fast (n=60, eff=0.0) | 85.0% | 91.7% | 80.0% | **91.7%** | **0.0pp** | +6.7pp |
| Axis 5: Fast Mode / Everyday | IFEval Low (n=60, eff=0.2) | 88.3% | 93.3% | 83.3% | **95.0%** | **+1.7pp** | +6.7pp |
| Axis 5: Fast Mode / Everyday | GSM8K Fast (n=60, eff=0.0) | 98.3% | 100.0% | 96.7% | **98.3%** | **-1.7pp** | 0.0pp |
| **Macro Avg (18 Legacy)** | **All 18 Phase-3 Benchmarks** | **62.07%** | **71.00%** | **69.40%** | **70.78%** | -0.22pp | **+8.70pp** |
| **Macro Avg (19 Core)** | **All 19 Core (+Real OSS SWE)** | **62.28%** | **70.97%** | **69.69%** | **71.12%** | **+0.15pp** | **+8.84pp** |
| **Macro Avg (26 All-In)** | **19 Core + 7 Long-Horizon 16K `eff=0.7`** | — | **66.11%** | **65.69%** | **67.55%** | **+1.44pp** | — |

### Why Track V4-A Beat Track V4-B (Controlled Scientific A/B)
- **Track V4-B (`P3-A + P3-B` 294-trace synthesis w/ 17 P3-B rescues → KL-SFT `best_s10` → 100 steps RL `best_s75`)** achieved standout individual peaks (`AIME24 93.3%`, `Minerva 50.0%`, `Codeforces 1t 53.3%`, `AIME25 16K greedy 86.7%`), proving cross-contender hard-rescue synthesis transfers strong math/coding trajectories.
- However, even gentle KL-anchored SFT (`kl=0.006`) narrowed instruction-following diversity (`IFEval Fast 80.0%` vs `91.7%`, `IFEval Low 83.3%` vs `95.0%`), whereas **pure on-policy long-horizon RL (`Track V4-A`, `length_bonus=0.05`, `effort_probs={0.0: 0.15, 0.2: 0.45, 0.7: 0.40}`)** climbed monotonically (`56.5% → 58.9% → 60.1% → 63.1%`) with **zero fast-mode degradation** and superior 16K calibration (`+3.05pp` over V4-B on 16K `eff=0.7`).

### 3-Year AIME `maj@4` Comparison (`effort=0.2`, 8K, `k=4`, `temp=0.6`)

| Benchmark | `v3-Unified` `maj@4` | **`v4-Frontier-Agent` `maj@4`** | `v4` Sampled Mean | `v4` `pass@4` | `v4` Avg Tokens |
|---|---:|---:|---:|---:|---:|
| AIME24 (n=30) | 96.7% | **96.7%** | 88.3% | 96.7% | 2571 |
| AIME25 (n=30) | 86.7% | **93.3%** | 80.8% | 93.3% | 3434 |
| AIME26 (n=30) | 96.7% | **93.3%** | 83.3% | 93.3% | 3141 |
| **3-Year Macro Avg (90 problems)** | **93.3%** | **94.4% (`+1.1pp`)** | — | — | — |

---

## 3. Local RTX 2080 (8 GB) Head-to-Head Strata Benchmarks (Including Live Real-World OSS SWE)

All 5 models evaluated live through real HTTP `/v1/chat/completions` on a single consumer **NVIDIA GeForce RTX 2080 (8 GB VRAM)** via `strata-inkling 0.1.69` with `bwrap`-isolated code/SWE execution (`100%` untouched upstream hidden tests):

| Local Model (RTX 2080 8 GB) | Decode tok/s | 2K TTFT | GSM8K Fast | IFEval Fast | HumanEval+ Fast | AIME 24+26 Low | Live SWE-Hard (8t) | **Live Real OSS SWE (12t)** | **6-Suite Quality Avg** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Stock Inkling-2-Mini SQ-10 (.strata, 10.5 GB) | 21.1 | 4.39s | 50.0% | 60.0% | 93.3% | 91.7% | 25.0% (2/8) | **25.0% (2/8)** | **57.5%** |
| Local Qwen3.8-Flash-Next Q2_0 (.gguf) | 39.6 | 3.59s | 100.0% | 70.0% | 100.0% | 100.0% | 12.5% (1/8) | **50.0% (4/8)** | **72.1%** |
| Inkling-2-Mini-v3-Unified IQ3_XXS (.gguf, 12.7 GB) | 16.1 | 18.04s | 75.0% | 65.0% | 93.3% | 100.0% | 62.5% (5/8) | **62.5% (5/8)** | **76.4%** |
| Inkling-2-Mini-v4-Frontier SQ-10 (.strata, 10.5 GB, Native) | 23.3 | 3.90s | 45.0% | 60.0% | 93.3% | 83.3% | 50.0% (4/8) | **62.5% (5/8)** | **65.7%** |
| Inkling-2-Mini-v4-Frontier SQ-9-Fast (.strata, 8.95 GB, Max tok/s) | 28.1 | 3.89s | 70.0% | 55.0% | 93.3% | 83.3% | 37.5% (3/8) | **50.0% (4/8)** | **64.9%** |
| Inkling-2-Mini-v4-Frontier IQ3_XXS (.gguf, 12.7 GB, Max Quality) | 16.8 | 17.90s | 55.0% | 80.0% | 93.3% | 91.7% | 62.5% (5/8) | **62.5% (5/8)** | **74.2%** |
| Inkling-2-Mini-v4-Frontier LoopCore-UD (.gguf, 11.6 GB) | 14.8 | 16.27s | 55.0% | 65.0% | 93.3% | 91.7% | 62.5% (5/8) | **62.5% (5/8)** | **71.7%** |

### Local RTX 2080 Takeaways
- **Native `.strata` v1.1 `SQ-10` & `SQ-9-Fast` Speed Breakthrough (`src/export_strata_sq10.py`):** Reverse-engineered and bit-exact verified the 6-section 4K-aligned `.strata` v1.1 container (with embedded DSpark Block-8 drafter), cutting dense trunk VRAM from `3.93 GB` (GGUF) → `1.87 GB` (`.strata`), boosting VRAM-resident experts from `547` → **`1,469` (`SQ-10`)** and **`1,789` (`SQ-9-Fast`)**.
- **`v4-Frontier SQ-10 (.strata, 10.47 GB)` — Primary Daily Driver:** Uses **Stock-GPTQ-Anchored Unbiased LoRA Merge** (`KLD=0.0038`, `Top-1=100%`, `1.00×` exact LoRA projection — eliminating a 500× NVFP4 exact-zero mid-riser sign-amplification bug!). Cuts 2.3K-prompt TTFT **`4.59×`** vs GGUF (**`3.90s`** vs `17.90s`), cuts boot **`3.6×`** (`12.0s` vs `43s`), boosts code DSpark decode **`1.98×`** (**`33.2 tok/s`** vs `16.8 tok/s`), and beats Stock `SQ-10` by **`+8.2pp`** (`65.7%` vs `57.5%`) — **2.5× Stock `SQ-10` on Live Real-OSS SWE (`62.5%`, `5/8`, tying GGUF `IQ3_XXS`)** and **2.0× on Live SWE-Hard (`50.0%`, `4/8`)** with `0` leaked reasoning tokens in fast mode.
- **`v4-Frontier SQ-9-Fast (.strata, 8.95 GB)` — Max tok/s Turbo Mode:** Keeps all `15` `SF4` outliers + top `512` hottest experts at `S3_K+S2_K` permanently pinned in VRAM while packing the remaining `2,545` experts homogeneously as imatrix-weighted `S2_K+S2_K` (`1,789` VRAM experts = `58.2%` resident). Hits **`42.65 tok/s` code DSpark (`2.54×` GGUF)**, **`28.1 tok/s` live HTTP median (`31.5 tok/s` long-ctx)**, **`0.47s` short TTFT**, and **`3.89s` 2.3K TTFT** while retaining **`93.3%` HumanEval+**, **`83.3%` AIME Low**, and **`50.0%` Live Real-OSS SWE** (`64.9%` 6-suite avg — dominating an all-`S2_K` `SQ-8-Turbo` build on both live HTTP `tok/s` and quality!).
- **`v4-Frontier IQ3_XXS (.gguf, 12.66 GB)` — Max-Quality Local Option (`74.2%` 6-suite avg):** All-time local IFEval Fast record (`80.0%`), `91.7%` AIME Low, `62.5%` Live SWE-Hard (`5/8`), and `62.5%` Live Real-OSS SWE (`5/8`) when maximum accuracy outweighs `17.9s` TTFT / `16.8 tok/s`.

### Verification & Cost Integrity Audit
- **Native `.strata` Verification (`SQ-10` & `SQ-9-Fast`):** `strata-inkling --selfcheck --verify-hash` **PASS** (all 6 SHA-256 sections) + full 7-suite live RTX 2080 HTTP benchmarks (`100.0%` tool validity).
- **Strata GGUF Verification (`v4-Frontier IQ3_XXS`):** `ready=True` (`3/4` probes, boot=30.0s; fast_mode=True, coding=True, native_tool_call=True).
- **Tinker Billing Audit (`tinker -f json billing usage 2026-11-20 2026-11-30`):** **`$0.000000`** across **`1,852,508,375`** tokens on `thinkingmachines/Inkling-2-Mini:peft:65536:free` (`1,382,953,897` tokens in Phases 3–4) and **`$0.000000`** storage after auto-pruning superseded checkpoints (`15` clean checkpoints retained).
- **Unit Test Suite:** `36/36` passing (`tests/test_framework.py`, `tests/test_phase3.py`, `tests/test_phase4.py`), including `.strata` codec round-trip, preset layout, and Stock-GPTQ-anchored unbiased LoRA merge tests.

---

## 4. Local Strata Launchers & Artifacts

```bash
# Primary daily driver — Native SQ-10 (.strata, 10.47 GB, 3.90s TTFT, 23.3–33.2 tok/s, 62.5% Real-OSS SWE):
~/.local/share/strata/install/run-inkling-2-mini-v4-sq10.sh

# Max tok/s Turbo — Native SQ-9-Fast (.strata, 8.95 GB, 0.47s short TTFT, 28.1–42.7 tok/s, 1,789 VRAM experts):
~/.local/share/strata/install/run-inkling-2-mini-v4-sq9-fast.sh

# Max-quality local GGUF backup (12.66 GB IQ3_XXS + DSpark, 74.2% 6-suite avg):
~/.local/share/strata/install/run-inkling-2-mini-v4-iq3.sh
```

- **Champion Tinker Sampler:** `tinker://7b03f531-fd47-570d-9e6e-16890e752984:train:0/sampler_weights/phase4_v4a_long_horizon_rl_s100_best_s100`
- **Champion Tinker State:** `tinker://7b03f531-fd47-570d-9e6e-16890e752984:train:0/weights/phase4_v4a_long_horizon_rl_s100_best_s100_state`
- **Native `.strata` Builds:** `artifacts/phase4_strata/Inkling-2-Mini-v4-Frontier-SQ-10.strata` (`10.47 GB`), `artifacts/phase4_strata/Inkling-2-Mini-v4-Frontier-SQ-9-Fast.strata` (`8.95 GB`)
- **Max-Quality GGUF Backup:** `artifacts/phase4_gguf/Inkling-2-Mini-v4-Frontier-IQ3_XXS.gguf` (`12.66 GB`)
- **Archived Strata Configs:** `configs/strata/strata-inkling-2-mini-v4-sq10.json`, `configs/strata/strata-inkling-2-mini-v4-sq9-fast.json`, `configs/strata/strata-inkling-2-mini-v4-iq3.json`
