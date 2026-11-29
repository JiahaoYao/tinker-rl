# PLAN_PHASE4.md — Phase 4: `v4-Frontier-Agent` (Real-World SWE, 16K High-Effort Reasoning & Fast Local RTX 2080 Strata Deployment)

**Target Model:** `thinkingmachines/Inkling-2-Mini:peft:65536:free` (**`$0.00` compute & storage ONLY**)  
**Starting Checkpoint:** Phase 3 Unified Champion (`tinker://30fd0b74-fa73-5f88-8166-8333db24da86:train:0/weights/phase3_p3a_full_agentic_s100_best_s50_state`, `71.0%` 18-bench macro avg, `72.5%` Hard SWE, `93.3%` 3-yr AIME `maj@4`)  
**Complementary Synthesis Partner:** Phase 3 Runner-Up `P3-B` (`tinker://e8b03284-29e6-5c2e-ac2d-6df9ab29aed6:train:0/weights/phase3_p3b_sft_to_rl_s120_best_s120_state`, `+10pp` over P3-A on Codeforces 1t, `+2pp` on AMC23 & Minerva)  
**Branch:** `feat/phase4-v4-frontier-agent` → SSH push to `git@github.com:JiahaoYao/tinker-rl.git`

---

## Motivation & Empirical Gaps Identified in Phase 3

| Bottleneck Measured in Phase 3 | Phase 3 (`v3-Unified`) Metric | Phase 4 (`v4-Frontier-Agent`) Target |
|---|---|---|
| **1. Long-Horizon 16K Math/Code Truncation** | `OlympiadBench` `22.0%` (`62%` truncated @ 8K); `Codeforces 1t` `40.0%` (`46.7%` truncated) | Unlock `16K` per-turn / `effort=0.7` high-effort reasoning (`+10–20pp` OlympiadBench & Codeforces) |
| **2. Library-Heavy Coding (`BigCodeBench-Hard`)** | `25.0%` 1t / `27.5%` 4t (lowest coding axis) | Deep multi-turn library-API inspection & traceback-driven RL (`35%+` target) |
| **3. Real-World Open-Source SWE Repos** | `72.5%` on custom 650-LOC repos; `0` real GitHub OSS repos evaluated yet | Add `RealRepoSWEEnv` over real GitHub Python repos (`SWE-smith-py` + held-out OSS repos, `12–16` turns, `32K` budget, `0%` repo overlap) |
| **4. RTX 2080 2K-Prompt TTFT & Speed** | `v3-IQ3_XXS` `#1` quality (`79.2%`, `5/8` local SWE), but 2K TTFT `18.0s` vs Stock SQ-10 `4.4s` | Probe Strata `--kv fp8/k8v4`, `--vram-experts-gb`, and loop-core-aware dynamic GGUF (`~9.5–10.5 GB`) to cut TTFT sharply while retaining `#1` quality |

---

## Execution Roadmap (Phases 4.0 – 4.4)

### Phase 4.0 — 16K / High-Effort Ceiling Audit & Fast Local Packing Probe
1. **Cloud Inference Scaling Baseline (`src/eval_phase4_ceiling.py`):**
   - Evaluate `v3-Unified` (`best_s50`) at **`max_tokens=16384`, `effort=0.7`** on `OlympiadBench` (`n=50`), `AIME25` (`n=30`), `Minerva` (`n=50`), `Codeforces 1t` (`n=30`), and `Codeforces 4t` (`n=30`, `8K/turn`), plus `maj@4` on `AIME25` & `OlympiadBench` (`n=50`) to measure pure test-time scaling headroom before Phase 4 RL.
2. **Local RTX 2080 Speed & Packing Probe (`src/probe_strata_speed.py`):**
   - Confirm installed Strata tools (`strata_pack.py`, `iq_pack.py` target the Qwen/Swift PLE engine, while `strata-inkling 0.1.69` consumes `.gguf` and proprietary `.strata v1.1`).
   - Benchmark `strata-inkling --bench` and live server TTFT/decode on RTX 2080 across `--kv fp16|fp8|k8v8|k8v4`, `--vram-experts-gb 1.8..2.6`, `STRATA_INK_EXACT=0|1`, and a **loop-core-aware dynamic GGUF** (`~9.5–10.5 GB`: keeping 3×-visited loop-core layers `6..17` at `IQ3_XXS`/`IQ4_NL` and outer 1× layers `0..5, 18..23` at `IQ2_S`/`IQ2_XXS`) to find the optimal quality-speed Pareto point for Phase 4.4.

### Phase 4.1 — Real-World Open-Source SWE & Library-Coding Environment Upgrade
1. **Real-World OSS SWE Builder & Environment (`src/real_swe_env.py`, `src/build_real_swe.py`):**
   - Source real open-source Python bug-fix instances from `SWE-bench/SWE-smith-py` (plus held-out disjoint repos for strict **0% repo overlap** between train and test!).
   - Clone selected pure-Python OSS repos cleanly into `artifacts/real_swe_repos/` (zero heavy C-extension build failures; fast `pytest` inside Python 3.12 `dl` env).
   - 3-stage `bwrap --unshare-net --unshare-pid` verification for every single task:
     1. Buggy checkout **FAILS** `FAIL_TO_PASS` tests.
     2. Gold patch **PASSES** `FAIL_TO_PASS + PASS_TO_PASS` tests.
     3. Zero repo or `instance_id` overlap between `data/swe/train_real_swe.jsonl` (~180–300 verified real tasks across 6–10 OSS repos) and `data/swe/test_real_swe.jsonl` (~35–45 verified real tasks across 3–4 completely unseen OSS repos).
   - `RealRepoSWEEnv`: `12–16` native Inkling tool turns (`list_files`, `search_files`, `read_file`, `edit_file`, `write_file`, `run_shell` including `git diff`/`git status`), `32K` trajectory token budget, anti-test-tampering verification (extracts non-test `git diff` and applies onto a pristine checkout before running untouched hidden `FAIL_TO_PASS + PASS_TO_PASS` pytest targets).
   - Establish **Baseline `v3-Unified`** & **Base `Inkling-2-Mini`** scores on `data/swe/test_real_swe.jsonl` so Phase 4 gains are measured against verified baselines.
2. **Deepened Multi-Turn Library Coding & Hard-Failure Mining (`src/mine_phase4_hard.py`):**
   - Upgrade `NativeToolCodingEnv` (`max_turns=6`, `max_tokens=8192/turn` for hard code) with library-inspection guidance (`inspect.signature`, `help`, targeted unit verification) for `BigCodeBench-Hard` & `Codeforces`.
   - Mine hard failures from `v3-Unified` (`P3-A`) across `BigCodeBench`, `Codeforces`, Hard Math (`deepscaler diff >= 6.5` / `aime`), and `Real-World SWE`, sampling `effort=0.7, 16K` verified rescues from **both `P3-A` (`best_s50`) and `P3-B` (`best_s120`)** to create an ultra-clean on-policy / cross-contender RFT dataset (`data/phase4_rft/v4_hard_rescues.jsonl`).
3. **Verification:** Add comprehensive tests in `tests/test_phase4.py` and verify **100% pytest pass** alongside `tests/test_framework.py` & `tests/test_phase3.py`.

### Phase 4.2 — Head-to-Head Long-Horizon Multi-Effort v4 RL (`Track V4-A` vs `Track V4-B`)
Both tracks run on `thinkingmachines/Inkling-2-Mini:peft:65536:free` (`$0.00`) with `StableReinforce`, `Adam`, `keep_last_n_best=1`, and auto-pruning of intermediate checkpoints:
- **Track V4-A (`Long-Horizon Unified RL`, from `v3-Unified best_s50_state`):**
  - `max_tokens=16384`, `max_total_tokens=32768`, `max_turns=14` (Real SWE), `6` (Native Code), `8` (Hard SWE).
  - Multi-effort distribution: `{"0.0": 0.15, "0.2": 0.45, "0.7": 0.40}`.
  - Domain weights: `real_swe: 0.25`, `swe_hard: 0.10`, `code_agentic` (weighted 60% BigCodeBench + 40% CF/LC): `0.25`, `math` (`diff >= 6.0` hard competition): `0.25`, `ifeval/fast`: `0.15`.
  - Mild **length-efficiency bonus** (`+0.05 * max(0, 1 - tok / budget)` on correct solutions only, zero penalty on hard 16K breakthroughs) to preserve Phase 3's concise reasoning and zero fast-mode bloat.
  - `100` steps, `lr=2.0e-5` cosine, `eval_every=25` tracking 6 domains (`real_swe`, `swe_hard`, `bigcodebench_hard`, `codeforces`, `olympiad/aime25`, `ifeval_eff0`).
- **Track V4-B (`Best-of-Both Synthesis + Hard-Rescue RFT → Long-Horizon RL Polish`):**
  - Stage 4B-1: Ultra-gentle KL-anchored SFT (`kl_anchor_beta=0.05`, `lr=8e-6`, `25` steps) starting from `v3-Unified best_s50_state` on `data/phase4_rft/v4_hard_rescues.jsonl` (combining verified `P3-A` 16K `effort=0.7` rescues + `P3-B` complementary Codeforces/Math rescues + `effort=0.0` fast-mode anchors).
  - Stage 4B-2: Long-Horizon Unified RL Polish (`100` steps, `16K/32K`, `lr=2.0e-5`, same domain & effort mix as V4-A).

### Phase 4.3 — Full Cloud Evaluation Suite & Champion Selection
- Evaluate **both** `Track V4-A` and `Track V4-B` best checkpoints on:
  1. All **18 Phase-3 cloud benchmarks** (`effort=0.2 & 0.0`, 8K) for exact apples-to-apples delta vs `v3-Unified` (`71.0%`) and `Base` (`62.1%`).
  2. **16K High-Effort (`effort=0.7`) Reasoning Suite**: `OlympiadBench`, `AIME25`, `Minerva`, `Codeforces 1t`, `Codeforces 4t`, plus AIME24/25/26 `maj@4`.
  3. **Held-Out Real-World Open-Source SWE (`data/swe/test_real_swe.jsonl`, `12–16` turns, `32K` budget)**.
- Declare **`v4-Frontier-Agent`** Champion ONLY if it beats `v3-Unified` cleanly across the composite suite with **zero fast-mode (`effort=0.0`) regression** (keeping `GSM8K >= 98%`, `HumanEval+ >= 94%`, `IFEval >= 90%`).

### Phase 4.4 — Fast Local RTX 2080 Strata Export, Head-to-Head Benchmarks & SSH PR
1. Download the `v4` Champion PEFT LoRA (`$0.00`), free temp disk space as needed, and build the speed-optimized **loop-core-aware dynamic imatrix GGUF** (plus standard `IQ3_XXS` for direct comparison) via `src/export_strata_gguf.py`.
2. Install ready-to-use Strata configs & launchers in `~/.local/share/strata/install/` (`strata-inkling-2-mini-v4-*.json`, `run-inkling-2-mini-v4-*.sh`) and archive configs in `configs/strata/`.
3. Benchmark live on the local **RTX 2080 (8 GB)** head-to-head against **`v3-Unified IQ3_XXS`**, **Stock `SQ-10`**, and **Local `Qwen3.8-Flash-Next Q2_0`** across throughput/2K-TTFT, Fast Mode (GSM8K/IFEval/HumanEval+), AIME 24+26 Low, Live Local Multi-File SWE-Hard, AND a Live Local **Real-World Open-Source SWE** suite!
4. Prune superseded Tinker checkpoints (keeping storage clean & `$0.00`), run full pytest verification, generate `results/phase4_report.md`, `results/phase4_report.html`, updated `results/dashboard.html`, and `PR_PHASE4_DESCRIPTION.md`, and push `feat/phase4-v4-frontier-agent` to `git@github.com:JiahaoYao/tinker-rl.git` over SSH.
