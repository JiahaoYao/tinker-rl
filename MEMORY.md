# MEMORY.md — Project State, Champion Lineage & Research Findings (`tinker-math-rl`)

*Last updated: 2026-11-30 (after Phase 5 Multi-Track Release: `v5-Apex-Agent`, `v5-Pi-Terminal-Agent`, `v5-Research-Data-Agent`, `v5-FastQuant-Closure` + Homogeneous `SQ-11-HQ` & FP32 Multi-LoRA Soup on `feat/phase5-apex-and-specialists` → `main`, strictly `$0.00` Tinker RL)*

---

## 1. Current Phase 5 Champions & Artifact Registry (`$0.00` Free Tier)

### Phase 5 Champion Quartet (Trained on `thinkingmachines/Inkling-2-Mini:peft:65536:free`, `$0.00` Compute & Storage)

| Track / Role | Tinker Sampler URI | Tinker Resumable State URI (`--resume-from` / Download) | Headline Cloud Results (0% Overlap) | Local Native `.strata` Build (`0.1.71 --selfcheck` PASS) |
|---|---|---|---|---|
| **#1 Generalist Frontier (`v5-Apex s100`)** | `tinker://12c9add4-38a8-5fda-82e6-0f144e7f46a4:train:0/sampler_weights/phase5_v5_apex_agent_s100_final_sampler` | `tinker://12c9add4-38a8-5fda-82e6-0f144e7f46a4:train:0/weights/phase5_v5_apex_agent_s100_final` | **19-Bench `71.80%`** (`+0.68pp` vs v4; `82.5%` SWE-Hard, `86.7%` LC-4t, `80%` LC-1t, `90%` AIME24, `86.7%` AIME26, `52%` Minerva), **16K `eff=0.7` `61.43%`** (`+3.57pp`! `46%` Olympiad, `90%` AIME25 / `100% pass@4`, `66.7%` CF-1t), **26-Bench `69.00%`** (`+1.45pp`), **31-Bench `71.81%`** | Souped (`0.55` + `0.45` FastQuant) → `Inkling-2-Mini-v5-Apex-Soup-{SQ-11-HQ,SQ-10}.strata` |
| **Phase 5 Balanced Peak (`v5-Apex s50`)** | `tinker://12c9add4-38a8-5fda-82e6-0f144e7f46a4:train:0/sampler_weights/phase5_v5_apex_agent_s100_best_s50` | `tinker://12c9add4-38a8-5fda-82e6-0f144e7f46a4:train:0/weights/phase5_v5_apex_agent_s100_best_s50_state` | **#1 Phase 5 5-Suite: `90.33%`** (`+3.50pp` vs v4; `91.7%` Long-Ctx, `90.0%` Real-SWE-v5-Hard, `89.6%` Research/Data, `95.0%` Fast-Quant), `79.5%` Real-SWE, `46.0%` Olympiad 8K | Cached PEFT LoRA: `artifacts/phase5_loras/v5_apex_s50/` |
| **#1 Real-OSS SWE & Fast-Quant (`v5-FastQuant s40`)** | `tinker://ec7c3806-ca4a-599b-a9be-af9017e01e10:train:0/sampler_weights/phase5_fast_quant_closure_s60_best_s40` | `tinker://ec7c3806-ca4a-599b-a9be-af9017e01e10:train:0/weights/phase5_fast_quant_closure_s60_best_s40_state` | **#1 Real-OSS SWE `84.1%` (`37/44`, `+6.8pp` vs v4!)**, **#1 Olympiad 16K `maj@4` `50.5% mean / 68.0% pass@4 / 58.0% maj@4`**, **`100.0%` GSM8K Fast** (`+25.0pp` `>=2`-eq explicit steps on concise prompts!), `93.3%/95.0%` IFEval, `93.8%` Long-Ctx, `89.58%` P5-5suite, `71.39%` 31-bench | Souped (`0.45` + `0.55` Apex) → `Inkling-2-Mini-v5-Apex-Soup-{SQ-11-HQ,SQ-10}.strata` |
| **Track 2 Local `pi` CLI Specialist (`v5-Pi-Terminal s60`)** | `tinker://2ae6871e-5f57-5d9b-9137-6f2135eb93b5:train:0/sampler_weights/phase5_pi_terminal_agent_s80_best_s60` | `tinker://2ae6871e-5f57-5d9b-9137-6f2135eb93b5:train:0/weights/phase5_pi_terminal_agent_s80_best_s60_state` | **#1 `pi_terminal` `89.6%`** (`+6.3pp` vs v4; `real_swe` via exact `@earendil-works/pi-coding-agent` tools **`66.7% → 79.2%` (+12.5pp)**, 6/6 terminal archetypes `100%`), **#1 `real_swe_v5_hard` `90.0%`** (`oauthlib 100%`), `77.3%` standard Real-SWE (0% forgetting) | `artifacts/phase5_strata/Inkling-2-Mini-v5-Pi-Agent-SQ-9-Fast.strata` (`8.95 GB`, `configs/strata/strata-inkling-2-mini-v5-pi-sq9-fast.json`) |
| **Track 3 Data/Research Specialist (`v5-Research-Data s80`)** | `tinker://f1cd1663-8aa2-584f-bef1-483650863265:train:0/sampler_weights/phase5_research_data_agent_s80_best_s80` | `tinker://f1cd1663-8aa2-584f-bef1-483650863265:train:0/weights/phase5_research_data_agent_s80_best_s80_state` | **#1 Long-Context `97.9%` (`47/48`, `log_agg 8.3% Base → 50% v4 → 91.7%`!)**, **#1 Research/Data `89.6%`** (`100%` SQL, Stats, Viz, Synthesis), **#1 IFEval Fast `95.0%`** (all-time record!) | `artifacts/phase5_strata/Inkling-2-Mini-v5-Research-SQ-10.strata` (`10.47 GB`, `configs/strata/strata-inkling-2-mini-v5-research-sq10.json`) |

- **Phase 5 W&B Runs:** Track 1 `16a1t4sd`, Track 2 `uaz276cl`, Track 3 `uizb5qgr`, Track 4A `3hzbv92a`.
- **Phase 5 Native `.strata` Builds (All 4 Packed on RTX 2080 CUDA & Verified via `strata-inkling 0.1.71 --selfcheck --verify-hash`):**
  1. **`Inkling-2-Mini-v5-Apex-Soup-SQ-11-HQ.strata`** (`11.656 GB`, `0.55 v5-Apex s100 + 0.45 v5-FastQuant s40` FP32 linear soup, **homogeneous `3,057 S3_K+S3_K + 15 SF4`**, imatrix-weighted): Stratified 46-expert audit proved **`4.68×` lower `down_proj` wMSE** (`1.317e-4 → 2.812e-5`, corr `0.9111 → 0.9795`) and `-33%` `gate_up` wMSE vs `SQ-10` while staying smaller than `12.66 GB` `IQ3_XXS` GGUF and preserving full native `0.1.71 + DFlash2 + 32K k8v4` speed! Config: `configs/strata/strata-inkling-2-mini-v5-apex-sq11-hq.json`.
  2. **`Inkling-2-Mini-v5-Apex-Soup-SQ-10.strata`** (`10.472 GB`, same soup, Stock-GPTQ-anchored `SQ-10`): Config `configs/strata/strata-inkling-2-mini-v5-apex-sq10.json`.
  3. **`Inkling-2-Mini-v5-Pi-Agent-SQ-9-Fast.strata`** (`8.95 GB`, `v5-Pi-Terminal s60`, imatrix `SQ-9-Fast`): Config `configs/strata/strata-inkling-2-mini-v5-pi-sq9-fast.json`.
  4. **`Inkling-2-Mini-v5-Research-SQ-10.strata`** (`10.472 GB`, `v5-Research-Data s80`, `SQ-10`): Config `configs/strata/strata-inkling-2-mini-v5-research-sq10.json`.

### Previous Deployed Phase 4 Champion (`Inkling-2-Mini-v4-Frontier-Agent`, Live on `llm-gateway :8090`)
- **Base Model:** `thinkingmachines/Inkling-2-Mini:peft:65536:free` (`$0.00` compute & storage)
- **Tinker Sampler URI (for eval/inference):**
  `tinker://7b03f531-fd47-570d-9e6e-16890e752984:train:0/sampler_weights/phase4_v4a_long_horizon_rl_s100_best_s100`
- **Tinker Resumable State URI (for Phase 5 `--resume-from` & LoRA download):**
  `tinker://7b03f531-fd47-570d-9e6e-16890e752984:train:0/weights/phase4_v4a_long_horizon_rl_s100_best_s100_state`
- **Training Config:** [configs/phase4_v4a_long_horizon_rl.yaml](configs/phase4_v4a_long_horizon_rl.yaml) (100 steps from `v3-Unified best_s50_state`, `StableReinforce`, Adam cosine `2e-5 → 2e-6`, `16K/32K`, `length_bonus=0.05`, `effort_probs={0.0: 0.15, 0.2: 0.45, 0.7: 0.40}`)
- **W&B Run:** `https://wandb.ai/jimmy-yao/tinker-math-rl/runs/ay6rtn3k`
- **Local Downloaded PEFT LoRA (`1.48 GB`, `r=32`, `217/217` pairs):**
  `artifacts/phase4_champion_lora/7b03f531-fd47-570d-9e6e-16890e752984:train:0_weights_phase4_v4a_long_horizon_rl_s100_best_s100_state`
- **Local RTX 2080 8 GB Strata Builds (Kept Best-of-the-Best Arsenal + `strata-inkling 0.1.71` + `DFlash2` + `32K` 100%-VRAM `k8v4` KV Live on `llm-gateway` & Open WebUI):**
  - **#1 Primary Coding-Agent Driver — Native `.strata` `SQ-10` (`10.47 GB`, `inkling-2-mini-v4` / `inkling-2-mini` on `llm-gateway :8090` → `strata-inkling.service :18084`):**
    - File: `artifacts/phase4_strata/Inkling-2-Mini-v4-Frontier-SQ-10.strata`
    - Engine & Drafter: `strata-inkling 0.1.71` + `Inkling-2-Mini-DFlash2-mix.safetensors` (`552 MB`, `540 MiB` VRAM) + **`--max-context 32768 --kv k8v4 --kv-offload off --vram-experts-gb 2.60 --draft on`** + `STRATA_INK_DEC_PCIE_SHARE=0.35`, `STRATA_INK_EXACT=0` (`972` VRAM experts, **100% VRAM `32K` KV**, `990 MiB` free VRAM).
    - Verified Speed & Quality: **`33.7 tok/s`** (`t=0.0`) / **`21.1 tok/s`** (`t=0.6`) at **`10,418` tokens** (`0.21s` warm follow-up TTFT; 100% lossless DFlash2), **`14/14` `quick14` in `61s`**, `62.5%` Live Real-OSS SWE, `50.0%` SWE-Hard, `KLD=0.0038`.
    - Live Config: `/home/jimmy/.config/strata/inkling-2-mini.json` (repo mirror: `configs/strata/strata-inkling-2-mini-v4-sq10.json`).
  - **#2 Max `tok/s` Daily Driver — Native `.strata` `SQ-9-Fast` (`8.95 GB`, `inkling-2-mini-v4-fast` on `llm-gateway :8090` → `strata-inkling-fast.service :18085`):**
    - File: `artifacts/phase4_strata/Inkling-2-Mini-v4-Frontier-SQ-9-Fast.strata`
    - Engine & Drafter: `strata-inkling 0.1.71` + `Inkling-2-Mini-DFlash2-mix.safetensors` + **`--max-context 32768 --kv k8v4 --kv-offload off --vram-experts-gb 2.60 --draft on`** + `STRATA_INK_DEC_PCIE_SHARE=0.35`, `STRATA_INK_EXACT=0` (`1,183` VRAM experts, **100% VRAM `32K` KV**, `994 MiB` free VRAM).
    - Verified Speed & Quality: **`40.2 tok/s`** (`t=0.0`) / **`24.8 tok/s`** (`t=0.6`) at **`10,418` tokens** (`0.19s` warm follow-up TTFT; up from `10.3 tok/s` when KV spilled to host RAM!), **`14/14` `quick14` in `47s`**, `93.3%` HumanEval+, `83.3%` AIME, `64.9%` 6-suite avg.
    - Live Config: `/home/jimmy/.config/strata/inkling-2-mini-fast.json` (repo mirror: `configs/strata/strata-inkling-2-mini-v4-sq9-fast.json`).
  - **#3 Max-Quality Local GGUF Backup — `IQ3_XXS` (`12.66 GB`, `547` VRAM experts, `16.8 tok/s`, `17.90s` TTFT, `74.2%` 6-suite avg, `80%` IFEval, `91.7%` AIME, `62.5%` SWE-Hard & Real-OSS SWE):**
    - File: `artifacts/phase4_gguf/Inkling-2-Mini-v4-Frontier-IQ3_XXS.gguf`
    - Config: `configs/strata/strata-inkling-2-mini-v4-iq3.json`
    - Launcher: `~/.local/share/strata/install/run-inkling-2-mini-v4-iq3.sh`
  - **Companion Qwen3.8-Flash-Next Q2_0 (`qwen3.8-flash-next-q2_0` on `llm-gateway :8090` → `strata-q2_0.service :18081`):**
    - Upgraded `0.1.59.1 → 0.1.69` (`~/.local/share/strata/components/engine/0.1.69-linux-x86_64-cuda-cuda13/strata`) with `STRATA_BF16_TC=1`, `STRATA_ROUTE_TAIL_SKIP=7`, `STRATA_SM75_PERF=1`, `STRATA_PREFILL_WARM=0`, `STRATA_ARENA_THP=1` → **`48.3 tok/s` geomean (`+7.6%`)**, `2.57s` @2K (`-12%`), `8.47s` @8K (`-17.5%`, `1,028 tok/s` prefill), **`14/14` `quick14` in `45s`** (down from `57s`).
  - *(Cleaned up dominated `SQ-8-Turbo.strata` and superseded `v4-LoopCore-UD.gguf` / `v3-IQ3.gguf`, keeping `artifacts/base_inkling2_mini/`, `artifacts/phase4_champion_lora/`, and `artifacts/phase4_gguf/Inkling-2-Mini-v4-Frontier.imatrix` for 1–2 min rebuilds.)*

### Previous Champion & Key Contenders Retained on Tinker (`15` Checkpoints Total, `~36.9 GB`, `$0.00`)

| Role | Checkpoint Type | Tinker URI | Key Strength |
|---|---|---|---|
| **Phase 4 Champion (`V4-A s100`)** | `sampler` + `weights` | `tinker://7b03f531-fd47-570d-9e6e-16890e752984:train:0/{sampler_weights/phase4_v4a_long_horizon_rl_s100_best_s100,weights/..._state}` | #1 overall (`67.55%` 26-bench, `77.3%` Real OSS SWE, `75.0%` Hard SWE, `38%/36%` Olympiad, `94.4%` 3-yr AIME `maj@4`, `95.0%/91.7%` IFEval) |
| **Phase 4 Runner-Up (`V4-B s75`)** | `sampler` only | `tinker://720fb41a-9d53-5dba-946a-66e9107d8fb2:train:0/sampler_weights/phase4_v4b_synthesis_to_rl_s100_best_s75` | Niche peaks: `93.3%` AIME24, `50.0%` Minerva, `53.3%` CF 1t, `86.7%` AIME25 16K greedy (IFEval dipped to `80%`) |
| **Phase 3 Champion (`v3-Unified`)** | `sampler` + `weights` | `tinker://30fd0b74-fa73-5f88-8166-8333db24da86:train:0/{sampler_weights/phase3_p3a_full_agentic_s100_best_s50,weights/..._state}` | `71.00%` 18-bench, `83.3%` LeetCode 1t/4t, `83.3%` AIME25/26 @ 8K, `100%` GSM8K Fast; local `v3-IQ3` GGUF kept at `artifacts/phase3_gguf/Inkling-2-Mini-v3-Unified-IQ3_XXS.gguf` |
| **Phase 3 Runner-Up (`P3-B s120`)** | `sampler` only | `tinker://e8b03284-29e6-5c2e-ac2d-6df9ab29aed6:train:0/sampler_weights/phase3_p3b_sft_to_rl_s120_best_s120` | Complementary CF 1t (`50%`), AMC23 (`94%`), Minerva (`44%`) |
| **Phase 1–2 Specialists** | 6 samplers + 3 states | `agentic_coding_sr_s60`, `agentic_sr_s80`, `coding_sr_s60`, `frontier_sr_s150`, `sft_gentle_to_rl_sr_s100`, `sft_deepseek_v4_pro_gentle_s40` | Historical baselines & ablation anchors (safe to prune old training states first if free storage ever gets tight) |

### Billing Audit Proof (Verified via `tinker -f json billing usage 2026-11-20 2026-12-01`)
- **`thinkingmachines/Inkling-2-Mini:peft:65536:free`**: **`$0.000000`** across **`3,235,648,778`** total tokens (`~1.38B` new tokens across all 4 Phase 5 tracks + 31-bench cloud evals).
- **Storage**: **`$0.000000`** (pruned 7 obsolete duplicate repo checkpoints, freeing `25.1 GB` -> well below free storage quota).

---

## 2. Verified Benchmark History (Progression Across Phases)

### A. Cloud Evaluation Scoreboard (19 Core 6-Axis + 7 Long-Horizon 16K `eff=0.7` = 26 Benchmarks)

| Benchmark | Base | `v3-Unified` (Ph 3) | Track V4-B (`s75`) | **`v4-Frontier-Agent` (Ph 4)** | Δ `v4` vs `v3` |
|---|---:|---:|---:|---:|---:|
| **Real GitHub OSS SWE (`n=44`, 4 unseen repos, 14t)** | 65.9% | 70.5% | 75.0% | **77.3%** (`34/44`) | **+6.8pp** |
| **Hard Multi-File SWE (`n=40`, 4 unseen repos, 8t)** | 40.0% | 72.5% | 72.5% | **75.0%** (`30/40`) | **+2.5pp** |
| LeetCode Native 4t (`n=30`) | 80.0% | 83.3% | 83.3% | 80.0% | -3.3pp |
| **Codeforces Native 4t (`n=30`)** | 30.0% | 56.7% | 60.0% | **60.0%** | **+3.3pp** |
| BigCodeBench-Hard Native 4t (`n=40`) | 25.0% | 27.5% | 27.5% | 27.5% | 0.0pp |
| HumanEval+ (`eff=0.2` / `eff=0.0`, `n=50`) | 92.0% / 84.0% | 96.0% / 96.0% | 96.0% / 96.0% | **96.0% / 94.0%** | 0.0pp / -2.0pp |
| LeetCode 1t (`n=30`) | 63.3% | 83.3% | 73.3% | 70.0% | -13.3pp |
| **Codeforces 1t (`n=30`)** | 33.3% | 40.0% | 53.3% | **50.0%** | **+10.0pp** |
| BigCodeBench-Hard 1t (`n=40`) | 20.0% | 25.0% | 22.5% | 22.5% | -2.5pp |
| AMC23 (`n=50`, 8K) | 92.0% | 92.0% | 90.0% | 92.0% | 0.0pp |
| AIME24 (`n=30`, 8K) | 86.7% | 90.0% | 93.3% | 86.7% | -3.3pp |
| AIME25 (`n=30`, 8K `eff=0.2`) | 73.3% | 83.3% | 70.0% | 73.3% | -10.0pp |
| AIME26 (`n=30`, 8K `eff=0.2`) | 76.7% | 83.3% | 73.3% | 80.0% | -3.3pp |
| Minerva (`n=50`, 8K `eff=0.2`) | 40.0% | 42.0% | 50.0% | **44.0%** | **+2.0pp** |
| **OlympiadBench (`n=50`, 8K `eff=0.2`)** | 6.0% | 22.0% | 28.0% | **38.0%** | **+16.0pp** |
| **IFEval Fast (`eff=0.0`) / Low (`eff=0.2`, `n=60`)** | 76.7% / 88.3% | 91.7% / 93.3% | 80.0% / 83.3% | **91.7% / 95.0%** | **0.0pp / +1.7pp** |
| GSM8K Fast (`eff=0.0`, `n=60`) | 98.3% | 100.0% | 96.7% | 98.3% | -1.7pp |
| **19-Bench Core Macro Avg** | **62.32%** | **70.97%** | **69.69%** | **71.12%** | **+0.15pp** |
| **OlympiadBench 16K `eff=0.7` Greedy (`n=50`)** | — | 18.0% (74% trunc) | 30.0% (64% trunc) | **36.0%** (42% trunc) | **+18.0pp (`2.0×`)** |
| **AIME25 16K `eff=0.7` Greedy (`n=30`)** | — | 70.0% (23% trunc) | 86.7% (13% trunc) | **83.3%** (6.7% trunc) | **+13.3pp** |
| Minerva 16K `eff=0.7` Greedy (`n=50`) | — | 46.0% | 42.0% | 44.0% | -2.0pp |
| **AIME25 16K `eff=0.7` Mean@4 (`pass@4` / `maj@4`)** | — | 86.7% (96.7 / 96.7) | 86.7% (93.3 / 93.3) | **89.2%** (96.7 / 93.3) | **+2.5pp mean** |
| **Olympiad 16K `eff=0.7` Mean@4 (`pass@4` / `maj@4`)** | — | 33.0% (52.0 / 52.0) | 35.0% (56.0 / 48.0) | **42.5%** (**64.0 / 54.0**) | **+9.5pp / +12pp p@4** |
| Codeforces 1t 16K `eff=0.7` (`n=30`) | — | 60.0% (8218 tok) | 50.0% | **60.0%** (6907 tok) | 0.0pp (`-1311` tok) |
| Codeforces 4t 32K `eff=0.7` (`n=30`) | — | 56.7% | 53.3% | 50.0% | -6.7pp |
| **7-Bench 16K `eff=0.7` Macro Avg** | — | **52.91%** | **54.81%** | **57.86%** | **+4.95pp** |
| **26-Bench ALL-IN Macro Avg** | — | **66.11%** | **65.69%** | **67.55%** | **+1.44pp** |
| **3-Year AIME `maj@4` (`eff=0.2`, 8K, 90 probs)** | 87.8% | 93.3% (`84/90`) | — | **94.4%** (`85/90`: `96.7 / 93.3 / 93.3`) | **+1.1pp** |

### A2. Phase 5 31-Benchmark Cloud Summary (`results/phase5_report.md`, 0% Overlap)

| Benchmark Group | Base | `v4-Frontier` | `v5-Apex s50` | **`v5-Apex s100`** | **`v5-FastQuant s40`** | Specialist Peak |
|---|---:|---:|---:|---:|---:|---|
| **19-Bench Core 6-Axis Macro Avg** | 62.32% | 71.12% | 71.06% | **71.80%** (`+0.68pp`) | 70.96% | `Real-SWE 84.1%` (`FQ`), `SWE-Hard 82.5%` (`s100`) |
| **7-Bench 16K `eff=0.7` Macro Avg** | — | 57.86% | — | **61.43%** (`+3.57pp`) | 59.55% | `Olympiad 16K 46%` (`s100`) / `maj@4 58%` (`FQ`), `AIME25 90% / 100% p@4` |
| **26-Bench ALL-IN Macro Avg** | — | 67.55% | — | **69.00%** (`+1.45pp`) | 67.89% | — |
| Long-Context (`n=48`, 11.6K–25.9K tok) | 77.1% | 87.5% | 91.7% | 85.4% | 93.8% | **`v5-Research s80`: 97.9% (`47/48`)** |
| Real-OSS SWE v5-Hard (`n=30`, 3 new repos) | 76.7% | 86.7% | **90.0%** | 83.3% | 86.7% | **`v5-Pi s60` & `s50`: 90.0%** |
| Pi CLI Terminal Agent (`n=48`, exact `pi` tools) | 81.2% | 83.3% | 85.4% | 83.3% | 87.5% | **`v5-Pi s60`: 89.6%** (`real_swe` via `pi` `+12.5pp`) |
| Research & Data-Analysis (`n=48`, 5 families) | 81.2% | 83.3% | **89.6%** | 83.3% | 83.3% | **`v5-Research s80` & `s50`: 89.6%** (`100%` 4/5 fam) |
| Fast-Quant (`n=60`, 100% `eff=0.0`) | 91.7% | 93.3% | 95.0% | **96.7%** | **96.7%** | `+25.0pp` `>=2`-eq steps on concise `gsm8k_eff0` |
| **5-Suite Phase 5 Macro Avg** | 81.58% | 86.83% | **90.33%** | 86.42% | **89.58%** | — |
| **31-Bench ALL-IN Macro Avg** | — | 70.66% | — | **71.81%** (`+1.15pp`) | **71.39%** (`+0.73pp`) | Souped `0.55 s100 + 0.45 FQ` into `SQ-11-HQ` & `SQ-10` |

### B. Local RTX 2080 (8 GB VRAM) Live Head-to-Head

#### B1. 6-Suite Quality & Speed Benchmark (`src/bench_local_strata.py`, `strata-inkling 0.1.69` DSpark baseline)

| Local Model | Size / VRAM Exp | Live Decode (Code DSpark) | 2.3K TTFT | GSM8K Fast | IFEval Fast | HumanEval+ Fast | AIME Low | SWE-Hard 8t | **Real OSS SWE 12t** | 6-Suite Avg |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Stock `SQ-10` (`.strata`) | `10.5 GB` / `1,469` | `21.1` (`~31`) | `4.39s` | 50.0% | 60.0% | 93.3% | 91.7% | 25.0% (`2/8`) | 25.0% (`2/8`) | 57.5% |
| `Qwen3.8-Flash-Next Q2_0` (`.gguf`) | — | `23.6` | `3.59s` | 100.0% | 70.0% | 100.0% | 100.0% | 12.5% (`1/8`) | 50.0% (`4/8`) | 72.1% |
| **`v4-Frontier SQ-10` (`.strata`, Primary)** | **`10.5 GB` / `1,469`** | **`23.3 / 26.9` (`33.2`)** | **`3.90s`** | 45.0% (`0` rtok) | 60.0% | **93.3%** | 83.3% | **50.0%** (`4/8`) | **62.5%** (`5/8`) | **65.7%** |
| **`v4-Frontier SQ-9-Fast` (`.strata`, Max tok/s)** | **`8.95 GB` / `1,789`** | **`28.1 / 31.5` (`42.7`)** | **`3.89s`** | 70.0%* | 55.0% | **93.3%** | 83.3% | 37.5% (`3/8`) | 50.0% (`4/8`) | 64.9% |
| `v4-Frontier SQ-8-Turbo` (`.strata`, dropped) | `8.61 GB` / `1,918` | `23.9 / 27.1` (`47.0`) | `3.99s` | 50.0%* | 70.0% | 80.0% | 66.7% | 50.0% (`4/8`) | 50.0% (`4/8`) | 61.1% |
| **`v4-Frontier IQ3_XXS` (`.gguf`, Max Quality)** | `12.7 GB` / `547` | `16.8` (`16.8`) | `17.90s` | 55.0% | **80.0%** (#1) | **93.3%** | **91.7%** | **62.5%** (`5/8`) | **62.5%** (`5/8`) | **74.2%** |
| `v4-Frontier LoopCore-UD` (`.gguf`, retired) | `11.6 GB` / `513` | `14.8` | `16.27s` | 55.0% | 65.0% | 93.3% | 91.7% | 62.5% (`5/8`) | 62.5% (`5/8`) | 71.7% |

#### B2. Production Engine Upgrade (`2026-11-29`, Live HTTP via `llm-gateway :8090` — Short Bench + 10K-Context `32K` VRAM-KV)

| Deployed Model / Gateway ID | Engine + Drafter + KV | VRAM Exp | Short Geomean (`0.1K–2K`) | **10K Ctx (`t=0.0` / `t=0.6`)** | Warm 10K TTFT | `quick14` |
|---|---|---:|---:|---:|---:|---:|
| `v4 SQ-10` (old `0.1.69` baseline, 16K) | `0.1.69` + DSpark + FP16 KV | `1,469` | `27.2 tok/s` | — | — | *(89s stock)* |
| **`inkling-2-mini-v4` (`v4 SQ-10`, LIVE `32K`)** | **`0.1.71` + DFlash2 + `k8v4` (`32K` 100% VRAM)** | `972` | `35.6` *(16K k8v8)* | **`33.7` / `21.1 tok/s`** | **`0.21s`** | **`14/14` (`61s`)** |
| **`inkling-2-mini-v4-fast` (`v4 SQ-9-Fast`, LIVE `32K`)** | **`0.1.71` + DFlash2 + `k8v4` (`32K` 100% VRAM)** | `1,183` | `42.2` *(16K k8v8)* | **`40.2` / `24.8 tok/s`** | **`0.19s`** | **`14/14` (`47s`)** |
| **`qwen3.8-flash-next-q2_0` (LIVE `16K`)** | **`strata 0.1.69` tuned + DFlash2 + `int8`** | `1,608` | **`48.3 tok/s (+7.6%)`** | — (`8.47s` 8K prefill) | `0.15s` | **`14/14` (`45s`)** |

---

## 3. Hard-Won Scientific & Engineering Lessons

1. **Pure Multi-Stage On-Policy RL (`StableReinforce` + Adam) Consistently Beats `KL-SFT → RL` for Generalists:**
   - Verified twice in controlled A/Bs: Phase 3 (`P3-A > P3-B` on 18-bench, Hard SWE, Olympiad) and Phase 4 (`V4-A > V4-B` on 19-bench, 16K `eff=0.7`, Real OSS SWE, Hard SWE, and zero IFEval regression).
   - Even ultra-gentle KL-anchored SFT (`kl_anchor_beta=0.05`, `kl=0.006`) creates minor diversity narrowing on deterministic instruction following (`IFEval`).
2. **16K `effort=0.7` RL + Length-Efficiency Shaping Unlocks Massive Latent Ceiling:**
   - Phase 4.0 proved `v3-Unified` already held high latent capability at `eff=0.7, 16K`, but greedy decoding spiraled into truncation (`74%` trunc on OlympiadBench → `18%` acc).
   - Training with `40%` `effort=0.7` + `16K/32K` + `length_bonus=0.05` doubled Olympiad greedy (`18% → 36%`), jumped Olympiad `pass@4` to `64%`, lifted AIME25 16K greedy `+13.3pp` (`70% → 83.3%`), and boosted 8K Olympiad `+16pp` (`22% → 38%`).
3. **Real-World OSS SWE Scales Cleanly Inside `bwrap` Without Docker & Transfers Positively:**
   - `SWE-bench/SWE-smith-py` repos run `pytest` in `0.1–1.5s` inside `bwrap`. Training on 240 tasks across 8 real GitHub repos (`sqlglot`, `mistune`, `click`, `parso`, `sqlparse`, `pyparsing`, `pypika`, `gpxpy`) pushed 4 completely unseen repos (`pygments`, `marshmallow`, `tenacity`, `iniconfig`) to **`77.3%`** (`+6.8pp` vs v3, `+11.4pp` vs Base) AND lifted synthetic Hard SWE (`72.5% → 75.0%`).
4. **Local `Qwen3.8-Flash-Next Q2_0` Distillation Verdict:**
   - Useful for single/multi-turn coding (`21.4%` rescue rate) & competition math (`16.7%`), but `0/30` (`0%`) on long-context multi-file SWE due to 2-bit quantization degradation.
5. **Loop-Core-Aware Quantization Works Qualitatively, But Strata's Tiering Prefers Homogeneous Expert Sizes:**
   - Keeping 3×-visited loop-core layers `6–17` at `IQ3_XXS`/`IQ4_NL` and compressing 1× outer layers `0–5, 18–23` to `IQ2_XXS`/`IQ2_S` (`LoopCore-UD`, `11.64 GB`) preserved **100% of coding, AIME, SWE-Hard, and Real OSS SWE accuracy** and sped up 2K prefill by `+12.2%` (`-1.63s` TTFT). However, mixed expert sizes split `strata-inkling`'s VRAM tiering into 2 classes (`513` vs `547` GPU experts), giving homogeneous `IQ3_XXS` `+24%` faster decode.

6. **Native `.strata` v1.1 Packing & NVFP4 Exact-Zero Mid-Riser Discovery (SOLVED via `src/export_strata_sq10.py`):**
   - Reverse-engineered the 6-section 4K-aligned `.strata` v1.1 format (`Q8_ROW`/`BF16`/`S6_K` dense trunk + embedded DSpark Block-8 drafter + `S2_K`/`S3_K`/`SF4` experts with SmoothQuant `sq_xd_dn` and frequency-ranked `vram_load_order`), shrinking trunk VRAM from `3.93 GB` (GGUF) → `1.87 GB`, slashing 2.3K TTFT **`4.6×`** (`17.90s → 3.90s`), and boosting code DSpark decode **`2.0–2.54×`** (`16.8 → 33.2 tok/s` `SQ-10` / **`42.65 tok/s` `SQ-9-Fast`**).
   - **Critical Quantization Insight:** Naive `round((W_base + dW)/step + qmax)` on NVFP4 `layers 0..19` hits `6.89%` exact `0.0` weights dead on the mid-riser tie boundary (`1.5`/`3.5`), amplifying `sign(dW_lora)` by `280×–1,500×` and breaking SWE tool calling! Anchoring onto Stock `SQ-10`'s official Hessian-GPTQ codes with unbiased stochastic delta rounding (`apply_unbiased_lora_delta_to_sk`) slashed KLD `47×` (`0.180 → 0.0038`, `Top-1 = 100%`) and restored **`62.5%` Live Real-OSS SWE (`5/8`, 2.5× Stock SQ-10)**!
   - **Why `SQ-9-Fast` Beats `SQ-8-Turbo`:** Keeping the top `512` hottest experts at `S3_K+S2_K` + `15` `SF4` permanently in VRAM while unifying the remaining `2,545` experts as `S2_K+S2_K` preserves high drafter acceptance AND preserves `93.3%` HumanEval+ and `83.3%` AIME (`64.9%` vs `61.1%`).
7. **`strata-inkling 0.1.71` + Official `Inkling-2-Mini-DFlash2` + `32K` `k8v4` VRAM KV Unlocks `+31%–55%` Lossless Speedup on RTX 2080 8 GB (2026-11-29):**
   - `strata-engine/Inkling-2-Mini-DFlash2` (`Inkling-2-Mini-DFlash2-mix.safetensors`, `552 MB`, `540 MiB` VRAM with host-mapped codebooks) works seamlessly on `v4-Frontier` LoRA-merged `.strata` builds (mathematically lossless speculative verification!) when paired with `--max-context 32768 --kv k8v4 --kv-offload off --vram-experts-gb 2.60 --draft on` + `STRATA_INK_DFLASH2_FORCE=1`, `STRATA_INK_DEC_PCIE_SHARE=0.35`, `STRATA_INK_EXACT=0`. (Without `STRATA_INK_DFLASH2_FORCE=1`, `0.1.71` auto-disables DFlash2 on 8 GB GPUs — incorrectly assuming `1,217 MiB` VRAM rather than `540 MiB` with mapped codebooks.)
   - **CRITICAL 10K-Context Host-KV Cliff & Open WebUI Gotchas (FIXED 2026-11-29):**
     - With `--vram-experts-gb 4.00` + `DFlash2` + auto KV offload, `0.1.71` placed `global KV = 0 VRAM + 16384 host`, collapsing real `10K`-token Open WebUI chats to **`10.3 tok/s`** over PCIe. Switching to **`32K` `k8v4` `--kv-offload off --vram-experts-gb 2.60`** keeps **all `32,768` KV tokens 100% in VRAM** (`~990 MiB` free VRAM), jumping `10,418`-token decode to **`40.2 tok/s` (`t=0.0`) / `24.8 tok/s` (`t=0.6`)** on `SQ-9-Fast` and **`33.7 tok/s` (`t=0.0`) / `21.1 tok/s` (`t=0.6`)** on `SQ-10` with **`0.19–0.21s` warm follow-up TTFT**.
     - **Why `temperature: 0` matters for `DFlash2`:** Greedy decoding uses `strata-inkling`'s zero-D2H on-GPU verification path with 100% argmax match acceptance (`~34–40 tok/s`), whereas `temperature: 0.6` runs lossless rejection sampling that breaks draft streaks (`~21–25 tok/s`). Both Open WebUI Inkling cards are set to `temperature: 0` (`webui-20261129-pre-temp0.db` backup).
     - **Preventing KV-cache eviction without `--parallel 2`:** On GPUs `< 24 GiB`, `--parallel 2` disables `DFlash2` and halves per-slot VRAM KV. Instead, Open WebUI's background `task.follow_up.enable` and `task.tags.enable` were set to `false` (`task.title.enable` remains `true`, Turn 1 only; backup `webui-20261129-pre-taskoff.db`) so Turn 2+ retains its cached 11K–32K conversation in Slot 0 for `~0.2s` TTFT.
   - **`[InkCpuProf]` kernel finding:** `ink_host_avx2.cpp::sk_accumulate()` hits `11.4–14.1 GB/s` across 6 `i7-8700K` cores (vs `18.3 GB/s` in Qwen's AVX2 pool) due to per-64-element horizontal reductions and scalar `add_nofuse`. Because `0.1.71 + DFlash2` already closed the gap to `36–42 tok/s` (peaks `58 tok/s`) with zero custom-fork maintenance, a custom C++/CUDA fork is deferred unless a future workload specifically demands `>45 tok/s` on lossless `SQ-10`.
   - **Qwen `0.1.69` lesson (`strata-q2_0.service`):** Earlier `0.1.65` regressed `-14%` only because `0.1.63+` disabled `STRATA_ROUTE_TAIL_SKIP=7` by default, disabled `MADV_HUGEPAGE`, and warmed cuBLAS before cache sizing (`-96` VRAM slots). Restoring `STRATA_ROUTE_TAIL_SKIP=7`, `STRATA_SM75_PERF=1`, `STRATA_PREFILL_WARM=0`, `STRATA_ARENA_THP=1` on `0.1.69` beat `0.1.59.1` everywhere (`44.9 → 48.3 tok/s`, 8K TTFT `10.26s → 8.47s`, `quick14` `57s → 45s`).

8. **Phase 5 Multi-Track Discoveries (2026-11-30):**
   - **BigCodeBench Dedup Dilution Bug (FIXED):** Listing `train_bigcodebench.jsonl` twice inside Phase 4's `code_agentic` list silently deduplicated to 8% via `load_code_tasks(..., dedup=True)`. Separating it into dedicated domain `bcb_agentic` fixed domain sampling cleanly.
   - **Effort-Conditional `length_bonus` + Step-by-Step Concise RL (SOLVED):** Gating `length_bonus` to `effort >= 0.01` (`--length-bonus-min-effort 0.01`) plus Track 4A's 50/50 `"Solve concisely..."` step-by-step arithmetic RL boosted `>=2`-equation explicit step density from **`50.0% → 75.0%` (`+25.0pp`)** on un-hinted concise GSM8K prompts while using *fewer* tokens (`182.4` vs `196.1`) AND hitting `100.0%` GSM8K Fast + an unexpected **`84.1%` (`37/44`) all-time Real-OSS SWE record**!
   - **Unbiased Stochastic Delta Rounding Is Essential; Homogeneous `SQ-11-HQ` Delivers Real Quant Closure:** Empirical checks on real `v4` layers proved deterministic rounding and sigma-delta (`0.00%` flips) wipe out tiny expert LoRAs (`lora_scale = 0.000×`), whereas `apply_unbiased_lora_delta_to_sk()` preserves `1.008×`. Upgrading `SQ-10`'s `2,399` `S2_K` (`2.19 bpw`) `down_proj` experts to homogeneous **`SQ-11-HQ`** (`3,057 S3_K+S3_K + 15 SF4`, `11.66 GB`) cut `down_proj` wMSE **`4.68×`** (`1.317e-4 → 2.812e-5`, corr `0.9111 → 0.9795`) and `-33%` `gate_up` wMSE without breaking Strata's homogeneous VRAM tiering!
   - **Exact Target Tool Schema RL (`v5-Pi-Terminal`) & Multi-Turn Data RL (`v5-Research-Data`) Yield Large Zero-Forgetting Gains:** Training directly on `@earendil-works/pi-coding-agent`'s batched `edit(edits:[{oldText,newText}])` lifted `real_swe` via `pi` tools **`+12.5pp`** (`66.7% → 79.2%`) while holding `77.3%` on standard Real-SWE; training on multi-turn DuckDB/SQLite/stats/citation tasks pushed `long_context` to **`97.9%` (`47/48`)** (`log_agg 8.3% Base → 50% v4 → 91.7%`) and `ifeval_eff00` to **`95.0%`**!

---

## 4. Phase 5 Delivered & Phase 6 High-Leverage Horizon

All 4 Phase 5 tracks (`v5-Apex-Agent`, `v5-Pi-Terminal-Agent`, `v5-Research-Data-Agent`, `v5-FastQuant-Closure` + `SQ-11-HQ` + `--lora-soup`) are complete and verified at `$0.00`. High-ROI Phase 6 next steps:

1. **Live Local RTX 2080 Benchmarking & `llm-gateway` Promotion:** Run `src/bench_local_strata.py` across the 4 packed Phase 5 `.strata` builds (`configs/strata/strata-inkling-2-mini-v5-*.json`) once active GPU workloads clear, and promote `v5-Apex-Soup-SQ-11-HQ` / `SQ-10` and `v5-Pi-Agent-SQ-9-Fast` to live `llm-gateway :8090` slots.
2. **Break Through `BigCodeBench-Hard` (`27.5% → 45%+`):** Dedicated 6-turn `effort=0.7` RL encouraging `inspect.signature`/`help()` docstring verification and scientific-Python edge-case fuzzing.
3. **Close `etl_pipeline` (`50% → 90%+`) & Scale Multi-File PR SWE:** Expand `research_data`'s dirty-CSV/JSON ETL generator and add multi-file `combine_file`/`pr_mirror` OSS SWE commits.
4. **3-Way / 4-Way FP32 LoRA Soup Exploration (`SQ-11-HQ`):** Test local zero-cost linear & TIES blends combining `v5-Apex s100`, `v5-FastQuant s40`, `v5-Research s80`, and `v5-Pi s60` (~67s per pack on RTX 2080).
