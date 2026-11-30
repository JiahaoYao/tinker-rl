# AGENTS.md — Operational Guide for Coding & RL Agents (`tinker-math-rl`)

This file is the working handbook for future AI agents and engineers picking up **`tinker-math-rl`**. Read this together with [MEMORY.md](MEMORY.md) (champion checkpoints, benchmark scoreboards, empirical findings, and Phase 5 roadmap) and the auto-discovered modular runbooks under [skills/](skills/) (registered via [.agents/skills.json](.agents/skills.json)).

---

## 1. Non-Negotiable Constraints & Safety Rules

1. **Strictly `$0.00` Compute & Storage:**
   - **ONLY** train and sample on `thinkingmachines/Inkling-2-Mini:peft:65536:free`. Never launch paid Tinker endpoints (`Inkling-2-Small`, etc.) unless the user explicitly authorizes spend.
   - Always keep `keep_last_n_best: 1` in RL configs and prune superseded `*_final` / intermediate optimizer `weights/...` checkpoints via `tinker checkpoint delete --yes <uri>` so storage stays comfortably inside the free quota (`$0.00`).
   - Verify `$0.00` billing before closing any phase using a `<= 14`-day window:
     ```bash
     set -a && source /home/jimmy/.secrets && set +a
     tinker -f json billing usage YYYY-MM-DD YYYY-MM-DD
     ```
2. **Secrets Hygiene:**
   - API keys (`TINKER_API_KEY`, etc.) live in `/home/jimmy/.secrets` (`set -a && source /home/jimmy/.secrets && set +a`).
   - **Never** print, commit, or embed secrets in code, YAML, JSON, logs, or markdown. Always run a secret grep before committing:
     ```bash
     grep -rnE "tml-[A-Za-z0-9_-]{20,}|sk-[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}|wandb_v1_[A-Za-z0-9]{20,}" \
       src/ configs/ tests/ skills/ .agents/ *.md results/
     ```
3. **Git & Remote Policy:**
   - Always use **SSH** (`origin` = `git@github.com:JiahaoYao/tinker-rl.git`).
   - Keep `data/`, `artifacts/`, `wandb/`, `checkpoints/`, and raw per-problem `results/runs/*/eval_step*.json` / `results/phase*_maj4/` gitignored (check `.gitignore` before `git add -A`).
4. **Local RTX 2080 GPU Respect:**
   - Always check `nvidia-smi` before booting local Strata servers or GPU benchmarks. If another user process (e.g. `.venv/bin/python` or Ollama) is actively using GPU VRAM (`>500 MiB`), **never kill or interrupt it** — wait until VRAM is free (`<500 MiB`).
5. **Anti-Cheat & Benchmark Integrity:**
   - Maintain **0% train/test overlap** across all datasets (problems, synthetic repos, and real GitHub OSS repos).
   - Every code/SWE evaluation MUST run inside `bwrap --unshare-net --unshare-pid` with untouched hidden/upstream tests copied onto a pristine workspace (agents cannot pass by modifying test files or running `git checkout`/`git log`).

---

## 2. Local Environment & Tooling Map

| Resource | Path / Command |
|---|---|
| Repository Root | `/home/jimmy/Documents/Github/tinker-math-rl` |
| Python Conda Env (`tinker`, `tml_renderers`, `torch`, `pytest`, `sympy`, `wandb`) | `/home/jimmy/anaconda3/envs/dl/bin/python` |
| Secrets File | `/home/jimmy/.secrets` |
| Bubblewrap Sandbox | `/usr/bin/bwrap` |
| Custom `llama.cpp` (with `Inkling2LoopModel` converter + `llama-imatrix` + `llama-quantize`) | `/home/jimmy/Documents/Github/inkling2-mini-rtx2080-lab/llama.cpp` |
| Base `Inkling-2-Mini` HF Checkpoint + `mtp.safetensors` (DSpark drafter) | `/home/jimmy/Documents/Github/tinker-math-rl/artifacts/base_inkling2_mini` |
| Cloned Real-World OSS SWE Repos (12 repos from `SWE-bench/SWE-smith-py`) | `/home/jimmy/Documents/Github/tinker-math-rl/artifacts/real_swe_repos` |
| Local `strata-inkling` Engine (`0.1.71`, CUDA 13; `0.1.69` kept as backup) | `/home/jimmy/.local/share/strata/components/shapes/inkling2/engine/0.1.71-linux-x86_64-cuda-cuda13/strata-inkling` |
| Official Inkling DFlash2 Drafter (`552 MB`, `540 MiB` VRAM) | `/home/jimmy/.local/share/strata/Strata-data/dflash2/Inkling-2-Mini-DFlash2-mix.safetensors` |
| Strata HTTP Server (`0.1.69` wrapper) | `/home/jimmy/.local/share/strata/terminal/0.1.69/serve/server.py` (using `terminal/0.1.69/python/bin/python3.12`) |
| Live `llm-gateway` (`127.0.0.1:8090`, GPU-arbitrated 5-backend proxy) | `/home/jimmy/Documents/GitHub/llm-gateway/gateway.py` (`strata-inkling.service :18084` `inkling-2-mini-v4` `SQ-10` + `strata-inkling-fast.service :18085` `inkling-2-mini-v4-fast` `SQ-9-Fast`) |
| Live Inkling Strata Profiles (used by `llm-gateway` systemd units) | `/home/jimmy/.config/strata/inkling-2-mini.json` (`SQ-10`) & `/home/jimmy/.config/strata/inkling-2-mini-fast.json` (`SQ-9-Fast`) |
| Local `Qwen3.8-Flash-Next Q2_0` Strata Config (`0.1.69` tuned, `:18081`) | `/home/jimmy/Strata/strata-q2_0-webui.json` (`~/.local/share/strata/components/engine/0.1.69-linux-x86_64-cuda-cuda13/strata`) |
| Hardware | Single NVIDIA GeForce RTX 2080 (8 GB VRAM, Turing `sm_75`), ~46 GB RAM, 12 CPU threads |
| Tinker Free Parallelism | Up to **2 concurrent training jobs** on `Inkling-2-Mini:peft:65536:free` + concurrent sampling/eval clients |

---

## 3. Repository Structure

```text
tinker-math-rl/
├── .agents/skills.json              # Auto-registers repo-root skills/ for Antigravity agents
├── skills/                          # Modular task-focused agent skills (summarized from repo docs)
│   ├── tinker-rl-training/          # $0.00 Tinker RL/SFT guardrails, recipes, anti-cheat & Phase 5 roadmap
│   ├── tinker-cloud-eval/           # 26-bench cloud eval commands, maj@4, baselines & dashboard regen
│   ├── strata-inkling-export/       # LoRA download -> Native SQ-10/SQ-9-Fast .strata & GGUF export
│   └── rtx2080-strata-serving/      # RTX 2080 8 GB Strata 0.1.71 + DFlash2 + 32K KV + llm-gateway ops
├── AGENTS.md                        # This operational handbook for future agents
├── MEMORY.md                        # Champion URIs, full benchmark tables, findings, Phase 5 roadmap
├── PLAN_PHASE{2,3,4}.md             # Phase design plans
├── PR_PHASE{3,4}_DESCRIPTION.md     # Ready-to-paste PR summaries
├── configs/
│   ├── phase4_v4a_long_horizon_rl.yaml   # Phase 4 Champion config (16K/32K unified RL)
│   ├── phase4_v4b_kl_sft.yaml            # Track V4-B Stage 1 KL-SFT config
│   ├── phase4_v4b_long_horizon_rl.yaml   # Track V4-B Stage 2 RL config
│   ├── phase5_v5_apex_agent.yaml         # Phase 5 Track 1 Generalist + Long-Ctx + Expanded SWE + BCB
│   ├── phase5_pi_terminal_agent.yaml     # Phase 5 Track 2 Exact `@earendil-works/pi-coding-agent` RL
│   ├── phase5_research_data_agent.yaml   # Phase 5 Track 3 Multi-Turn Data Science & Citation RL
│   ├── phase5_fast_quant_closure.yaml    # Phase 5 Track 4A 100% effort=0.0 step-by-step closure RL
│   └── strata/                           # Archived & Phase 5 Strata JSON configs (v3, v4, v5)
├── src/
│   ├── async_trainer.py             # Async Producer/Consumer RL engine (StableReinforce, effort-conditional length_bonus)
│   ├── sft_trainer.py               # KL-anchored SFT trainer (`kl_anchor_beta`, `--resume-from`)
│   ├── sft_data.py                  # OpenAI messages / tool-call -> Inkling2 SFT datum builder
│   ├── env.py                       # Single/multi-turn `run_episode` with exact StableReinforce spans
│   ├── unified_env.py               # 11-domain router (`real_swe`, `swe_agent`, `code_agentic`, `bcb_agentic`, `code_single`, `math`, `ifeval`, `long_context`, `pi_terminal`, `research_data`, `fast_quant`)
│   ├── real_swe_env.py              # Real GitHub OSS repo SWE env (14–16t, anti-cheat `.git` strip, bwrap verify)
│   ├── build_real_swe.py & build_real_swe_v5.py # bwrap-verified builders from `SWE-bench/SWE-smith-py` (16 repos, 620 train + 74 test)
│   ├── long_context_env.py          # 11K–34K Long-Context RL env (4 families: repo_xref, log_agg, policy_override, doc_extract)
│   ├── pi_terminal_env.py           # Exact `@earendil-works/pi-coding-agent` CLI schema RL env (6 archetypes + Real OSS SWE)
│   ├── research_data_env.py         # Multi-turn Data Analysis & Research env (DuckDB/SQLite/pandas/scipy/matplotlib + citations)
│   ├── fast_quant_env.py            # 100% effort=0.0 step-by-step arith + strict IFEval + code_fast closure env
│   ├── swe_env.py & swe_hard_factory.py  # Synthetic multi-file Hard SWE env & 14-repo factory
│   ├── coding_env.py                # Single-turn & 4–6 turn `NativeToolCodingEnv` (LC, CF, BCB, HE+)
│   ├── agentic_tools.py             # Shared `WorkspaceSandbox` (`bwrap`), 6 SWE tools, Inkling tool parser
│   ├── ifeval_env.py & math_grader.py    # Deterministic IFEval & competition math graders
│   ├── mine_phase4_hard.py          # Cross-contender verified trajectory miner (`run_recorded_episode`)
│   ├── eval_phase3.py               # 19-benchmark 6-axis cloud evaluator (`--axes real_swe swe ...`)
│   ├── eval_phase4_ceiling.py       # 16K/32K `effort=0.7` + `maj@4` high-effort cloud evaluator
│   ├── eval_phase5.py               # 5-suite Phase 5 cloud evaluator (`long_context`, `real_swe_v5_hard`, `pi_terminal`, `research_data`, `fast_quant`)
│   ├── eval_math.py                 # Standalone math & `maj@k` evaluator (AIME24/25/26, Olympiad, etc.)
│   ├── export_strata_sq10.py        # Native .strata v1.1 `SQ-11-HQ` / `SQ-10` / `SQ-9-Fast` packer + `--lora-soup` (linear/TIES)
│   ├── export_strata_gguf.py        # Streaming Tinker PEFT LoRA -> BF16 -> imatrix -> IQ3_XXS / LOOP_CORE_UD
│   ├── verify_strata_export.py      # Live Strata smoke verifier (`/health`, DSpark, efforts, tools)
│   ├── bench_local_strata.py        # 11-suite live RTX 2080 benchmark (incl. Phase 5 local suites)
│   ├── probe_strata_speed.py        # Direct `strata-inkling --bench` KV/VRAM/exact/thread sweeper
│   ├── build_phase4_report.py & build_phase5_report.py # Generates `results/phase{4,5}_report.md` & `PR_PHASE{4,5}_DESCRIPTION.md`
│   └── build_html_report.py         # Generates `results/dashboard.html` from all run logs
└── tests/
    ├── test_framework.py            # Core RL, losses, math grader, sandbox tests
    ├── test_phase3.py               # Native tool dialect, Hard SWE, IFEval, unified env tests
    ├── test_phase4.py               # RealRepoSWEEnv anti-cheat/tampering, 0% overlap, CLI flags tests
    └── test_phase5.py               # Phase 5 envs, effort-conditional length_bonus, SQ-11-HQ & LoRA soup tests
```

---

## 4. Golden Commands (Copy-Paste Workflows)

### A. Unit Tests (Must be 100% Pass Before/After Changes — `42/42`)
```bash
cd /home/jimmy/Documents/Github/tinker-math-rl
/home/jimmy/anaconda3/envs/dl/bin/pytest -q tests/test_framework.py tests/test_phase3.py tests/test_phase4.py tests/test_phase5.py
```

### B. Launch Long-Horizon Unified RL (Resuming from `v5-Apex` Champion State)
```bash
set -a && source /home/jimmy/.secrets && set +a
cd /home/jimmy/Documents/Github/tinker-math-rl
/home/jimmy/anaconda3/envs/dl/bin/python src/async_trainer.py \
  --config configs/phase5_v5_apex_agent.yaml \
  --resume-from tinker://12c9add4-38a8-5fda-82e6-0f144e7f46a4:train:0/weights/phase5_v5_apex_agent_s100_final
```
> Note: Always pass a `weights/...` state URI to `--resume-from` (never `sampler_weights/...`), and leave `--resume-optimizer` unset when starting a new phase/LR schedule.

### C. Full Cloud Evaluation Suite (All 31 Benchmarks + 3-Year AIME `maj@4`)
```bash
set -a && source /home/jimmy/.secrets && set +a
cd /home/jimmy/Documents/Github/tinker-math-rl
SAMPLER="<tinker://.../sampler_weights/...>"

# 1. Core 19-benchmark 6-axis suite (eff=0.2 & 0.0, 8K + 32K real_swe)
/home/jimmy/anaconda3/envs/dl/bin/python src/eval_phase3.py \
  --label my_eval_6axis --model-path "$SAMPLER" \
  --axes real_swe swe code_agentic code_single math fast \
  --swe-path data/swe/test_swe_hard.jsonl \
  --real-swe-path data/swe/test_real_swe.jsonl \
  --out-json results/my_eval_6axis.json

# 2. High-effort 16K/32K effort=0.7 + maj@4 suite (7 benchmarks)
/home/jimmy/anaconda3/envs/dl/bin/python src/eval_phase4_ceiling.py \
  --label my_eval_16k_eff07 --model-path "$SAMPLER" \
  --effort 0.7 --max-tokens 16384 --maj-k 4 \
  --out-json results/my_eval_16k_eff07.json

# 3. Phase 5 5-suite specialist & long-context suite
/home/jimmy/anaconda3/envs/dl/bin/python src/eval_phase5.py \
  --label my_eval_p5 --model-path "$SAMPLER" \
  --suites long_context real_swe_v5_hard pi_terminal research_data fast_quant \
  --concurrency 8 --out-json results/my_eval_p5.json

# 4. 3-Year AIME maj@4 (eff=0.2, 8K, k=4, temp=0.6)
/home/jimmy/anaconda3/envs/dl/bin/python src/eval_math.py \
  --model-path "$SAMPLER" --benchmarks aime24 aime25 aime26 \
  --num-samples 4 --temperature 0.6 --effort 0.2 --max-tokens 8192 \
  --out-dir results/my_maj4
```

### D. Export Champion PEFT LoRA → Native `.strata` (`SQ-10` / `SQ-9-Fast`) & Optional GGUF → RTX 2080 Benchmark
```bash
set -a && source /home/jimmy/.secrets && set +a
cd /home/jimmy/Documents/Github/tinker-math-rl

# 1. Download training weights checkpoint (NOT sampler_weights!)
tinker checkpoint download --output artifacts/phase5_champion_lora \
  "tinker://<run_id>:train:0/weights/<best_state_name>"

# 2. Pack directly into Native .strata v1.1 SQ-11-HQ (or SQ-10 / SQ-9-Fast) with optional FP32 --lora-soup (~67s on RTX 2080 CUDA!)
#    Preserves 100% of Stock SQ-10 Hessian-GPTQ base codes + embedded DSpark drafter + exact 1.00x unbiased LoRA merge!
#    SQ-11-HQ (11.66 GB, 3,057 homogeneous S3_K+S3_K + 15 SF4) cuts down_proj wMSE 4.68x vs SQ-10!
/home/jimmy/anaconda3/envs/dl/bin/python src/export_strata_sq10.py \
  --lora-soup "artifacts/phase5_loras/v5_apex_s100/<subdir>:0.55,artifacts/phase5_loras/fast_quant_s40/<subdir>:0.45" \
  --soup-mode linear \
  --imatrix artifacts/phase4_gguf/Inkling-2-Mini-v4-Frontier.imatrix \
  --preset sq11_hq --build-name SQ-11-HQ \
  --out-strata artifacts/phase5_strata/Inkling-2-Mini-v5-Apex-Soup-SQ-11-HQ.strata \
  --device cuda

# 2b. (Optional Max tok/s Turbo preset: SQ-9-Fast, 8.95 GB, 1,789 VRAM experts, 28.1–42.7 tok/s)
/home/jimmy/anaconda3/envs/dl/bin/python src/export_strata_sq10.py \
  --lora-dir "artifacts/phase5_champion_lora/<downloaded_subdir>" \
  --imatrix artifacts/phase4_gguf/Inkling-2-Mini-v4-Frontier.imatrix \
  --preset sq9_fast --build-name SQ-10 \
  --out-strata artifacts/phase5_strata/Inkling-2-Mini-v5-SQ-9-Fast.strata \
  --device cuda

# 2c. Verify all 6 SHA-256 section hashes & CUDA forward self-check (using 0.1.71)
LD_LIBRARY_PATH=/home/jimmy/.local/share/strata/components/shapes/inkling2/engine/0.1.71-linux-x86_64-cuda-cuda13 \
  /home/jimmy/.local/share/strata/components/shapes/inkling2/engine/0.1.71-linux-x86_64-cuda-cuda13/strata-inkling \
  --selfcheck --verify-hash --native artifacts/phase5_strata/Inkling-2-Mini-v5-SQ-10.strata

# 3. (Optional max-quality GGUF backup; needs >= 85 GiB free disk during temp BF16/Q8_0 conversion)
/home/jimmy/anaconda3/envs/dl/bin/python src/export_strata_gguf.py \
  --base-dir artifacts/base_inkling2_mini \
  --lora-dir "artifacts/phase5_champion_lora/<downloaded_subdir>" \
  --out-dir artifacts/phase5_gguf \
  --name Inkling-2-Mini-v5 \
  --quants IQ3_XXS \
  --imatrix-chunks 16 --threads 12

# 4. Verify GPU is free (<500 MiB) then run full 7-suite live RTX 2080 benchmark
nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader
/home/jimmy/anaconda3/envs/dl/bin/python src/bench_local_strata.py \
  --label v5_sq10 \
  --strata-config /home/jimmy/.local/share/strata/install/strata-inkling-2-mini-v4-sq10.json \
  --port 18087 --mode inkling \
  --suites speed gsm8k_fast ifeval_fast humaneval_fast math_low swe_hard_local real_swe_local \
  --out-json results/local_bench_v5_sq10.json
```

### E. Regenerate Reports & Static Dashboard
```bash
cd /home/jimmy/Documents/Github/tinker-math-rl
/home/jimmy/anaconda3/envs/dl/bin/python src/build_phase5_report.py
/home/jimmy/anaconda3/envs/dl/bin/python src/build_html_report.py
```

---

## 5. Known Gotchas & Sharp Edges (Already Solved — Don't Re-Hit!)

1. **`tinker checkpoint download` rejects `sampler_weights/`:** Only `weights/<name>` (or `external_weights/<name>`) can be downloaded. Downloading `weights/..._state` automatically exports the clean PEFT `adapter_config.json` + `adapter_model.safetensors` (`1.48 GB`, `r=32`, `217` A/B pairs) at `$0.00`.
2. **`tinker billing usage` max window is 14 days:** Always pass `STARTING_ON ENDING_BEFORE` spanning `<= 14` days (e.g. `tinker -f json billing usage 2026-11-20 2026-11-30`).
3. **SFT trace mining vs RL `run_episode()`:** `src/env.py::run_episode()` returns a token-level `Trajectory` (`segments`) with **no** `.messages` field. When mining verified trajectories for SFT/RFT, always use `run_recorded_episode()` in `src/mine_phase4_hard.py` (or `run_recorded_swe_episode()` in `src/swe_hint_distill.py`), and validate produced JSONL via `sft_data.load_sft_datums(...)` before launching SFT.
4. **SFT config keys (`src/sft_trainer.py`):** Use `datasets: ["local:/abs/path.jsonl"]`, `max_seq_tokens`, `truncate: true`, `allow_no_thinking: true`, `append_boxed_instruction: false`. When `--resume-from` is passed with `kl_anchor_beta > 0`, `sft_trainer.py` computes step-0 reference logprobs *after* loading `--resume-from`, so KL properly anchors to the resumed champion (not base).
5. **Real-World OSS SWE (`src/real_swe_env.py`):**
   - Always pass `-o addopts=''` to `pytest` so upstream `pyproject.toml` flags like `--cov` don't crash in the sandbox.
   - Always strip upstream `.git` and initialize a fresh single-commit buggy repo (`prepare_buggy_repo_copy(..., init_clean_git=True)`) so `git diff` works while `git log`/`git checkout` cannot leak gold fixes.
   - Some upstream repos fail under Python 3.12 (e.g. `mahmoud__boltons`); `src/build_real_swe.py` uses a 3-task fail-fast probe to drop incompatible repos automatically.
6. **Strata `0.1.71` + `DFlash2` on RTX 2080 (`sm_75` Turing) & Native `.strata` Packing (`src/export_strata_sq10.py`):**
   - `strata_pack.py` / `iq_pack.py` target Strata's Qwen/Swift PLE engine, **not** `strata-inkling`. To pack custom Inkling-2-Mini weights into native 6-section `.strata` v1.1 (with embedded DSpark drafter and `1.87 GB` `Q8_ROW`/`S6_K` dense trunk vs `3.93 GB` GGUF BF16 trunk), use **`src/export_strata_sq10.py`**!
   - **CRITICAL NVFP4 Exact-Zero Mid-Riser Bug (ALREADY FIXED in `export_strata_sq10.py` — NEVER regress!):** `6.89%` of NVFP4 base weights (`layers 0..19`) are exact `0.0`, which sits dead on the half-integer tie boundary of mid-riser `S2_K` (`1.5`) and `S3_K` (`3.5`). Naive `round((0.0 + dW_lora)/step + qmax)` sign-amplifies tiny `±0.000027` LoRA updates by **`280×–1,500×`** (`corr(q, sign(dW)) = 1.0000`), destroying multi-turn SWE tool calling! Always keep `apply_unbiased_lora_delta_to_sk()` (Stock-GPTQ-Anchored Unbiased LoRA Merge: preserves 100% of Stock SQ-10 Hessian-GPTQ base codes + exact `1.00×` unbiased stochastic delta -> `KLD = 0.0038`, `Top-1 = 100%`) and near-zero unbiased rounding in `encode_sk_torch()` for bit-width-changing presets (`sq9_fast`).
   - **Optimal RTX 2080 8 GB serving config (`strata-inkling 0.1.71` + `DFlash2` + `32K` 100%-VRAM `k8v4` KV, 100% lossless):**
     - Pass **`--max-context 32768 --kv k8v4 --kv-offload off --vram-experts-gb 2.60 --draft on`** with `"drafting": "off"` in the profile JSON (so `server.py` does not inject `--draft dspark`) and env `STRATA_INK_DFLASH2=/home/jimmy/.local/share/strata/Strata-data/dflash2/Inkling-2-Mini-DFlash2-mix.safetensors`, `STRATA_INK_DFLASH2_FORCE=1`, `STRATA_INK_DEC_PCIE_SHARE=0.35`, `STRATA_INK_EXACT=0`.
     - **CRITICAL GOTCHA (NEVER use `--vram-experts-gb >= 2.90` or `--parallel 2` with `DFlash2` on 8 GB!):** At `4.00 GiB` with auto KV offload, `0.1.71` sets `global KV = 0 VRAM + 16384 host`, collapsing 10K-context chats to **`10.3 tok/s`** over PCIe; at `2.90+ GiB` with `--kv-offload off`, `0.1.71`'s `1.2 GiB` DFlash2 planner tax auto-shrinks `max_ctx` down to `256–10K`; and `--parallel 2` disables `DFlash2` on GPUs `< 24 GiB`. At **`2.60 GiB` + `--kv k8v4 --kv-offload off --parallel 1`**, ALL `32,768` KV tokens stay **100% in VRAM** (`~990 MiB` free VRAM)!
     - **Open WebUI live tuning (already applied):** Both Inkling WebUI cards use `temperature: 0` (unlocking `DFlash2`'s zero-D2H greedy fast path for `34–40 tok/s` even at 10K+ ctx vs `21–25 tok/s` at `temp=0.6`), and Open WebUI's background `task.follow_up.enable` & `task.tags.enable` are `false` (leaving `task.title.enable=true`) so side requests do not evict Slot 0's cached 11K–32K conversation between turns.
     - **Live verified 10K-context (`10,418` tokens) performance via `llm-gateway :8090`:**
       - **`inkling-2-mini-v4-fast` (`SQ-9-Fast`, `8.95 GB`, `1,183` VRAM experts, `32K` VRAM KV):** **`40.2 tok/s`** (`t=0.0`) / **`24.8 tok/s`** (`t=0.6`), **`0.19s`** warm follow-up TTFT, `14/14` `quick14` (`47s`).
       - **`inkling-2-mini-v4` (`SQ-10`, `10.47 GB`, `972` VRAM experts, `32K` VRAM KV):** **`33.7 tok/s`** (`t=0.0`) / **`21.1 tok/s`** (`t=0.6`), **`0.21s`** warm follow-up TTFT, `14/14` `quick14` (`61s`), `62.5%` Live Real-OSS SWE.
     - Note: invoking `server.py` directly in systemd units (`strata-inkling.service`, `strata-inkling-fast.service`) must **not** pass `--quiet` (`--quiet` is a `strata serve` wrapper flag, not a `server.py` arg).
   - Beware synthetic `strata-inkling --bench` alone: greedy token loops inflate synthetic `tok/s` and omit real DFlash2 acceptance; always verify speed on real code/explanation/story prompts (`nonstream_bench.py`) and live HTTP (`src/bench_local_strata.py`).
7. **Protecting Fast Mode (`effort=0.0`) & Local 3-Bit Arithmetic (SOLVED in Phase 5!):**
   - Keep `effort=0.0` sampling probability `>= 0.15–0.22` and `ifeval` weight `>= 0.12–0.15` in unified RL mixes to prevent IFEval drift.
   - Always pass `--length-bonus-min-effort 0.01` (`length_bonus_min_effort: 0.01` in YAML) so `length_bonus` applies **only when `effort > 0.0`** — cutting 16K `effort=0.7` truncation while preserving multi-step `effort=0.0` arithmetic. Track 4A (`v5-FastQuant s40`) proved that 50/50 `"Solve concisely..."` step-by-step arithmetic RL boosts explicit `>=2`-equation density from `50% → 75%` (`+25pp`) at *fewer* tokens (`182.4` vs `196.1`) and `100.0%` GSM8K Fast!
