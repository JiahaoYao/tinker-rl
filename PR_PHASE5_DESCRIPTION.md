# Phase 5 Full Multi-Track Report — `v5-Apex-Agent` & Bespoke Specialists (`$0.00` Tinker RL)

*Generated: 2026-11-30 08:27 | Compute & Storage Verified: **`$0.000000`** on `thinkingmachines/Inkling-2-Mini:peft:65536:free` (`3,235,648,778` cumulative tokens across Phases 1–5; `$0.000000` storage)*

---

## 1. Executive Summary — All 4 Phase 5 Tracks Delivered

| Track | Champion Checkpoint | Key Breakthroughs (Cloud, 0% Overlap) | Local Native `.strata` Build |
|---|---|---|---|
| **Track 1: `v5-Apex-Agent`** | `phase5_v5_apex_agent_s100_final` (`s100`) & `best_s50` (`s50`) | **19-Bench: `71.80%`** (`+0.68pp` vs `v4`), **16K `eff=0.7`: `61.43%`** (`+3.57pp` vs `v4`, Olympiad `46%`, AIME25 `90%` / `100% pass@4`, CF-1t `66.7%`), **26-Bench All-In: `69.00%`**; `s50` hits **`90.33%`** on Phase 5 5-suite (`79.5%` Real-SWE, `90.0%` Real-SWE-v5-Hard) | `Inkling-2-Mini-v5-Apex-Soup-SQ-10.strata` (`10.47 GB`) & `SQ-11-HQ.strata` (`11.66 GB`) |
| **Track 2: `v5-Pi-Terminal-Agent`** | `phase5_pi_terminal_agent_s80_best_s60` | Exact `@earendil-works/pi-coding-agent` tools (`read`, `bash`, batched `edit(edits:[{oldText,newText}])`, `write`, `grep`, `find`, `ls`): **`pi_terminal = 89.6%`** (`real_swe` via `pi` tools **`66.7% → 79.2%` (+12.5pp)**, 6/6 terminal archetypes `100%` / `rew=1.000`), **`real_swe_v5_hard = 90.0%`** (`oauthlib 100%`) | `Inkling-2-Mini-v5-Pi-Agent-SQ-9-Fast.strata` (`8.95 GB`, `40+ tok/s` `0.1.71+DFlash2`) |
| **Track 3: `v5-Research-Data-Agent`** | `phase5_research_data_agent_s80_best_s80` | Multi-turn Python (`pandas`/`scipy`/`statsmodels`/`sklearn`/`matplotlib`) + offline DuckDB/SQLite + grounded citations: **`long_context = 97.9%`** (`log_agg 8.3% Base → 50% v4 → 91.7%`!), **`research_data = 89.6%`** (`100%` on SQL, Stats, Viz, Synthesis; `+10pp` ETL), **`ifeval_eff00 = 95.0%`** (all-time record!) | `Inkling-2-Mini-v5-Research-SQ-10.strata` (`10.47 GB`) |
| **Track 4: `v5-FastQuant-Closure` + `SQ-11-HQ` + LoRA Soup** | `phase5_fast_quant_closure_s60_best_s40` + `0.55 v5_apex_s100 + 0.45 fq_s40` Soup | **Real-OSS SWE = `84.1%` (`37/44`, all-time record, `+6.8pp` vs `v4`)**, **GSM8K Fast = `100.0%` (`+25pp` explicit `>=2`-eq density on concise prompts!)**, **IFEval = `93.3%`/`95.0%`**, **Long-Context = `93.8%`**; new homogeneous **`SQ-11-HQ`** cuts `down_proj` quant wMSE **`4.68×`** (`corr 0.9111 → 0.9795`)! | `Inkling-2-Mini-v5-Apex-Soup-SQ-11-HQ.strata` (`11.66 GB`, `3,057 S3_K+S3_K + 15 SF4`) |

---

## 2. Master Cloud Scoreboard — 19 Core 6-Axis + 7 Long-Horizon 16K `eff=0.7` (= 26 Benchmarks)

| Benchmark | Base | `v3-Unified` | `v4-Frontier` | `v5-Apex s50` | **`v5-Apex s100`** | **`v5-FastQuant s40`** | Δ Best v5 vs v4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Real GitHub OSS SWE (`n=44`, 4 unseen repos, 14t) | 65.9% | 70.5% | 77.3% | 79.5% | **77.3%** | **84.1%** | +6.8pp |
| Hard Multi-File SWE (`n=40`, 4 unseen repos, 8t) | 40.0% | 72.5% | 75.0% | 72.5% | **82.5%** | **70.0%** | +7.5pp |
| LeetCode Native 4t (`n=30`) | 80.0% | 83.3% | 80.0% | 86.7% | **86.7%** | **80.0%** | +6.7pp |
| Codeforces Native 4t (`n=30`) | 33.3% | 56.7% | 60.0% | 50.0% | **60.0%** | **60.0%** | +0.0pp |
| BigCodeBench-Hard Native 4t (`n=40`) | 25.0% | 27.5% | 27.5% | 25.0% | **25.0%** | **25.0%** | -2.5pp |
| HumanEval+ (`eff=0.2`, `n=50`) | 92.0% | 96.0% | 96.0% | 90.0% | **94.0%** | **96.0%** | +0.0pp |
| HumanEval+ Fast (`eff=0.0`, `n=50`) | 84.0% | 96.0% | 94.0% | 96.0% | **94.0%** | **94.0%** | +2.0pp |
| LeetCode 1t (`n=30`) | 63.3% | 83.3% | 70.0% | 83.3% | **80.0%** | **73.3%** | +13.3pp |
| Codeforces 1t (`n=30`) | 33.3% | 40.0% | 50.0% | 56.7% | **43.3%** | **43.3%** | +6.7pp |
| BigCodeBench-Hard 1t (`n=40`) | 20.0% | 25.0% | 22.5% | 22.5% | **15.0%** | **17.5%** | +0.0pp |
| AMC23 (`n=50`, 8K) | 92.0% | 92.0% | 92.0% | 88.0% | **90.0%** | **90.0%** | -2.0pp |
| AIME24 (`n=30`, 8K) | 86.7% | 90.0% | 86.7% | 83.3% | **90.0%** | **83.3%** | +3.3pp |
| AIME25 (`n=30`, 8K `eff=0.2`) | 73.3% | 83.3% | 73.3% | 73.3% | **70.0%** | **76.7%** | +3.3pp |
| AIME26 (`n=30`, 8K `eff=0.2`) | 76.7% | 83.3% | 80.0% | 76.7% | **86.7%** | **76.7%** | +6.7pp |
| Minerva (`n=50`, 8K) | 40.0% | 42.0% | 44.0% | 44.0% | **52.0%** | **46.0%** | +8.0pp |
| OlympiadBench (`n=50`, 8K) | 6.0% | 22.0% | 38.0% | 46.0% | **36.0%** | **44.0%** | +8.0pp |
| IFEval Fast (`eff=0.0`, `n=60`) | 85.0% | 91.7% | 91.7% | 88.3% | **91.7%** | **93.3%** | +1.7pp |
| IFEval Low (`eff=0.2`, `n=60`) | 88.3% | 93.3% | 95.0% | 90.0% | **91.7%** | **95.0%** | +0.0pp |
| GSM8K Fast (`eff=0.0`, `n=60`) | 98.3% | 100.0% | 98.3% | 98.3% | **98.3%** | **100.0%** | +1.7pp |
| **19-Bench Core Macro Avg** | **62.28%** | **70.97%** | **71.12%** | **71.06%** | **71.80%** | **70.96%** | **+0.7pp** |
| OlympiadBench 16K `eff=0.7` Greedy (`n=50`) | — | 18.0% | 36.0% | — | **46.0%** | **42.0%** | +10.0pp |
| AIME25 16K `eff=0.7` Greedy (`n=30`) | — | 70.0% | 83.3% | — | **90.0%** | **90.0%** | +6.7pp |
| Minerva 16K `eff=0.7` Greedy (`n=50`) | — | 46.0% | 44.0% | — | **38.0%** | **46.0%** | +2.0pp |
| AIME25 16K `eff=0.7` Mean@4 (`n=30`) | — | 86.7% | 89.2% | — | **87.5%** | **81.7%** | -1.7pp |
| Olympiad 16K `eff=0.7` Mean@4 (`n=50`) | — | 33.0% | 42.5% | — | **48.5%** | **50.5%** | +8.0pp |
| Codeforces 1t 16K `eff=0.7` (`n=30`) | — | 60.0% | 60.0% | — | **66.7%** | **53.3%** | +6.7pp |
| Codeforces 4t 32K `eff=0.7` (`n=30`) | — | 56.7% | 50.0% | — | **53.3%** | **53.3%** | +3.3pp |
| **7-Bench 16K `eff=0.7` Macro Avg** | — | **52.91%** | **57.86%** | — | **61.43%** | **59.55%** | **+3.6pp** |
| **26-Bench ALL-IN Macro Avg** | — | **66.11%** | **67.55%** | — | **69.00%** | **67.89%** | **+1.5pp** |

---

## 3. Phase 5 New Benchmarks Scoreboard (5 Brand-New Held-Out Suites, 0% Overlap)

| Phase 5 Suite | Base | `v4-Frontier` | `v5-Apex s50` | `v5-Apex s100` | `v5-Pi-Term s60` | `v5-Research s80` | `v5-FastQuant s40` | Best Δ vs `v4` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Long-Context (`n=48`, 11.6K–25.9K tok, 4 families) | 77.1% | 87.5% | 91.7% | 85.4% | — | 97.9% | 93.8% | **+10.4pp** |
| Real-OSS SWE v5-Hard (`n=30`, 3 NEW unseen repos, 16t) | 76.7% | 86.7% | 90.0% | 83.3% | 90.0% | 80.0% | 86.7% | **+3.3pp** |
| Pi CLI Terminal Agent (`n=48`, exact `pi` tools, 14t) | 81.2% | 83.3% | 85.4% | 83.3% | 89.6% | — | 87.5% | **+6.2pp** |
| Research & Data-Analysis (`n=48`, 5 families, 10t) | 81.2% | 83.3% | 89.6% | 83.3% | — | 89.6% | 83.3% | **+6.2pp** |
| Fast-Quant (`n=60`, 100% `eff=0.0` arith+IFEval+code) | 91.7% | 93.3% | 95.0% | 96.7% | 95.0% | 91.7% | 96.7% | **+3.3pp** |
| **5-Suite Phase 5 Macro Avg** | **81.58%** | **86.83%** | **90.33%** | **86.42%** | — *(3 suites)* | — *(4 suites)* | **89.58%** | **+3.5pp** |

> **31-Bench ALL-IN Macro Avg** (19 Core 6-Axis + 7 Long-Horizon 16K `eff=0.7` + 5 Phase 5 Suites): `v4-Frontier` = **70.66%** → **`v5-Apex s100` = 71.81% (+1.2pp)**, **`v5-FastQuant s40` = 71.39% (+0.7pp)**.

### Track 2 (`v5-Pi-Terminal s60`) Core Retention Check

| Suite | `v4-Frontier` | `v5-Pi-Terminal s60` |
|---|---:|---:|
| `real_swe_heldout` | 77.3% | **77.3%** |
| `swe_agent_hard_heldout` | 75.0% | **70.0%** |
| `leetcode_native4t` | 80.0% | **83.3%** |
| `codeforces_native4t` | 60.0% | **50.0%** |
| `bigcodebench_hard_native4t` | 27.5% | **27.5%** |
| `ifeval_eff00` | 91.7% | **91.7%** |
| `ifeval_eff02` | 95.0% | **95.0%** |
| `gsm8k_eff00` | 98.3% | **98.3%** |

---

## 4. Track 4A Controlled Ablation: Un-Hinted Concise GSM8K (`effort=0.0`, `n=40`)

| Model | Accuracy | Avg Tokens | Avg Explicit `=` Steps | `>=2` Explicit Steps Rate | Ultra-Terse (`<80` tok) |
|---|---:|---:|---:|---:|---:|
| `v4_frontier` | 100.0% | 196.1 | 1.65 | **50.0%** | 2.5% |
| `v5_apex_s100` | 97.5% | 187.6 | 1.70 | **50.0%** | 0.0% |
| `v5_fast_quant_s40` | 100.0% | 182.4 | 2.02 | **75.0%** | 0.0% |

---

## 5. Track 4B Quantization Closure: Native `.strata` `SQ-10` vs Homogeneous `SQ-11-HQ` + Multi-LoRA Soup

| Native `.strata` Build | File Size | Expert Layout | `gate_up` wMSE (`corr`) | `down_proj` wMSE (`corr`) | `strata-inkling 0.1.71 --selfcheck --verify-hash` |
|---|---:|---|---:|---:|:---:|
| `v5_Apex_Soup_SQ10` | 10.472 GB | 658 `S3+S3`, 1814 `S3+S2`, 585 `S2+S2`, 15 `SF4` | `3.608e-05` (0.9564) | **`1.317e-04` (0.9111)** | PASS |
| `v5_Apex_Soup_SQ11_HQ` | 11.656 GB | 3,057 `S3_K+S3_K` + 15 `SF4` (homogeneous) | `2.429e-05` (0.9710) | **`2.812e-05` (0.9795)** | PASS |

---

## 6. Local RTX 2080 8 GB `.strata` Verification & Ready-to-Serve Profiles

All 4 flagship Phase 5 native `.strata` builds passed `strata-inkling 0.1.71 --selfcheck --verify-hash` (all 6 SHA-256 section hashes + CUDA forward pass verified on RTX 2080). Live HTTP throughput/quality runs via `src/bench_local_strata.py` were deferred during final wrap-up to avoid interrupting an active user GPU workload (`llama-loop-probe`, `6.2 GiB` VRAM) and can be executed immediately once VRAM is free:

| Build | Artifact (`artifacts/phase5_strata/`) | Size | Serving Profile (`configs/strata/`) | `--selfcheck --verify-hash` |
|---|---|---:|---|:---:|
| **`v5-Apex-Soup SQ-11-HQ`** *(Flagship Quality)* | `Inkling-2-Mini-v5-Apex-Soup-SQ-11-HQ.strata` | `11.66 GB` | `configs/strata/strata-inkling-2-mini-v5-apex-sq11-hq.json` | **PASS** |
| **`v5-Apex-Soup SQ-10`** *(Balanced Primary)* | `Inkling-2-Mini-v5-Apex-Soup-SQ-10.strata` | `10.47 GB` | `configs/strata/strata-inkling-2-mini-v5-apex-sq10.json` | **PASS** |
| **`v5-Pi-Agent SQ-9-Fast`** *(Local `pi` CLI)* | `Inkling-2-Mini-v5-Pi-Agent-SQ-9-Fast.strata` | `8.95 GB` | `configs/strata/strata-inkling-2-mini-v5-pi-sq9-fast.json` | **PASS** |
| **`v5-Research SQ-10`** *(Data & Long-Ctx)* | `Inkling-2-Mini-v5-Research-SQ-10.strata` | `10.47 GB` | `configs/strata/strata-inkling-2-mini-v5-research-sq10.json` | **PASS** |

```bash
# Run live RTX 2080 HTTP benchmarks once GPU VRAM is free (<500 MiB):
/home/jimmy/anaconda3/envs/dl/bin/python src/bench_local_strata.py \
  --label v5_apex_soup_sq11_hq --strata-config configs/strata/strata-inkling-2-mini-v5-apex-sq11-hq.json \
  --port 18089 --mode inkling --suites speed gsm8k_fast ifeval_fast humaneval_fast math_low swe_hard_local real_swe_local fast_quant_local \
  --out-json results/local_bench_v5_apex_soup_sq11_hq.json
```

---

## 7. Checkpoint & Artifact Registry (`$0.00` Tinker Compute & Storage)

| Role | Tinker Sampler URI | Resumable State URI | Local `.strata` Artifact |
|---|---|---|---|
| **Track 1A: `v5-Apex s100` (`69.00%` 26-bench, `71.81%` 31-bench)** | `tinker://12c9add4-38a8-5fda-82e6-0f144e7f46a4:train:0/sampler_weights/phase5_v5_apex_agent_s100_final_sampler` | `tinker://12c9add4-38a8-5fda-82e6-0f144e7f46a4:train:0/weights/phase5_v5_apex_agent_s100_final` | Souped (`0.55` + `0.45 FQ`) into `Inkling-2-Mini-v5-Apex-Soup-{SQ-10,SQ-11-HQ}.strata` |
| **Track 1B: `v5-Apex s50` (`90.33%` P5-5suite)** | `tinker://12c9add4-38a8-5fda-82e6-0f144e7f46a4:train:0/sampler_weights/phase5_v5_apex_agent_s100_best_s50` | `tinker://12c9add4-38a8-5fda-82e6-0f144e7f46a4:train:0/weights/phase5_v5_apex_agent_s100_best_s50_state` | Local PEFT LoRA cached in `artifacts/phase5_loras/v5_apex_s50/` |
| **Track 2: `v5-Pi-Terminal s60`** | `tinker://2ae6871e-5f57-5d9b-9137-6f2135eb93b5:train:0/sampler_weights/phase5_pi_terminal_agent_s80_best_s60` | `tinker://2ae6871e-5f57-5d9b-9137-6f2135eb93b5:train:0/weights/phase5_pi_terminal_agent_s80_best_s60_state` | `artifacts/phase5_strata/Inkling-2-Mini-v5-Pi-Agent-SQ-9-Fast.strata` (`8.95 GB`) |
| **Track 3: `v5-Research-Data s80`** | `tinker://f1cd1663-8aa2-584f-bef1-483650863265:train:0/sampler_weights/phase5_research_data_agent_s80_best_s80` | `tinker://f1cd1663-8aa2-584f-bef1-483650863265:train:0/weights/phase5_research_data_agent_s80_best_s80_state` | `artifacts/phase5_strata/Inkling-2-Mini-v5-Research-SQ-10.strata` (`10.47 GB`) |
| **Track 4A: `v5-FastQuant s40` (`84.1%` Real-SWE)** | `tinker://ec7c3806-ca4a-599b-a9be-af9017e01e10:train:0/sampler_weights/phase5_fast_quant_closure_s60_best_s40` | `tinker://ec7c3806-ca4a-599b-a9be-af9017e01e10:train:0/weights/phase5_fast_quant_closure_s60_best_s40_state` | Souped (`0.45` + `0.55 Apex`) into `Inkling-2-Mini-v5-Apex-Soup-{SQ-10,SQ-11-HQ}.strata` |
