---
name: tinker-rl-training
description: >-
  Run, resume, configure, or extend $0.00 asynchronous RL and KL-anchored SFT
  training on Thinking Machines Tinker (`thinkingmachines/Inkling-2-Mini:peft:65536:free`)
  inside tinker-math-rl. Use when launching Phase 5+ RL runs, adding new bwrap-verified
  environments (SWE, coding, long-context, tools, data analysis), mining SFT trajectories,
  auditing $0.00 Tinker billing/checkpoints, or monitoring runs.
---

# Tinker Async RL & SFT Training Runbook

## 1. Non-Negotiable Guardrails
- **Free tier only (`$0.00`):** ONLY train/sample on `thinkingmachines/Inkling-2-Mini:peft:65536:free` (up to 2 concurrent free RL jobs, `65,536`-token context). Never use paid endpoints without explicit user approval.
- **Secrets:** Load via `set -a && source /home/jimmy/.secrets && set +a`. Never print or commit keys.
- **Checkpoints & storage:** Keep `keep_last_n_best: 1` in YAML configs; prune obsolete `*_final` / old optimizer states via `tinker checkpoint delete --yes <uri>` so storage stays `$0.00`.
- **Billing audit (`<= 14`-day window required by Tinker CLI):**
  ```bash
  set -a && source /home/jimmy/.secrets && set +a
  tinker -f json billing usage YYYY-MM-DD YYYY-MM-DD
  ```

## 2. Current Phase 5 Champion Starting Points (`$0.00` Free Tier)
- **Generalist #1 (`v5-Apex s100` — `71.80%` 19-bench, `61.43%` 16K `eff=0.7`, `69.00%` 26-bench, `71.81%` 31-bench):**
  - Resumable State URI (`--resume-from`): `tinker://12c9add4-38a8-5fda-82e6-0f144e7f46a4:train:0/weights/phase5_v5_apex_agent_s100_final`
  - Sampler URI (eval only): `tinker://12c9add4-38a8-5fda-82e6-0f144e7f46a4:train:0/sampler_weights/phase5_v5_apex_agent_s100_final_sampler`
  - Complementary `s50` (Phase 5 5-suite #1 `90.33%`): `tinker://12c9add4-38a8-5fda-82e6-0f144e7f46a4:train:0/weights/phase5_v5_apex_agent_s100_best_s50_state`
- **Real-OSS SWE + Fast-Quant Champion (`v5-FastQuant s40` — `84.1%` Real-SWE, `100%` GSM8K Fast, `50.5%/68%/58%` Olympiad 16K `maj@4`, `89.58%` P5-5suite):**
  - Resumable State URI: `tinker://ec7c3806-ca4a-599b-a9be-af9017e01e10:train:0/weights/phase5_fast_quant_closure_s60_best_s40_state`
  - Sampler URI: `tinker://ec7c3806-ca4a-599b-a9be-af9017e01e10:train:0/sampler_weights/phase5_fast_quant_closure_s60_best_s40`
- **Bespoke Local Specialists:**
  - `v5-Pi-Terminal s60` (`89.6%` exact `pi` CLI tools, `90.0%` Real-SWE-v5-Hard): `tinker://2ae6871e-5f57-5d9b-9137-6f2135eb93b5:train:0/weights/phase5_pi_terminal_agent_s80_best_s60_state`
  - `v5-Research-Data s80` (`97.9%` Long-Context, `89.6%` Research/Data, `95.0%` IFEval Fast): `tinker://f1cd1663-8aa2-584f-bef1-483650863265:train:0/weights/phase5_research_data_agent_s80_best_s80_state`
- **Reference Configs:** `configs/phase5_{v5_apex_agent,pi_terminal_agent,research_data_agent,fast_quant_closure}.yaml` (`StableReinforce`, Adam cosine, `length_bonus_min_effort: 0.01`, 11 unified domains including dedicated `bcb_agentic`, `long_context`, `pi_terminal`, `research_data`, `fast_quant`).
- **Python Env:** `/home/jimmy/anaconda3/envs/dl/bin/python`.

## 3. Launch Workflow

### A. Pure Multi-Stage On-Policy RL (Preferred Default)
Empirically verified across Phases 3–5: **pure multi-stage `StableReinforce` + Adam consistently beats `KL-SFT -> RL`** for generalists (even ultra-gentle `kl_anchor_beta=0.05` SFT slightly narrows `IFEval` diversity).
```bash
set -a && source /home/jimmy/.secrets && set +a
cd /home/jimmy/Documents/Github/tinker-math-rl
/home/jimmy/anaconda3/envs/dl/bin/python src/async_trainer.py \
  --config configs/phase5_v5_apex_agent.yaml \
  --resume-from tinker://12c9add4-38a8-5fda-82e6-0f144e7f46a4:train:0/weights/phase5_v5_apex_agent_s100_final
```
- Always pass a `weights/...` state URI to `--resume-from` (never `sampler_weights/...`).
- Leave `--resume-optimizer` unset when starting a new phase/LR schedule.

### B. Optional KL-Anchored SFT / Trajectory Mining
- `src/env.py::run_episode()` returns token-level `Trajectory` (`segments`) with **no** `.messages` field. When mining trajectories for SFT/RFT, always use `run_recorded_episode()` (`src/mine_phase4_hard.py`) or `run_recorded_swe_episode()`, and validate JSONL via `sft_data.load_sft_datums(...)` before training.
- Required `src/sft_trainer.py` keys: `datasets: ["local:/abs/path.jsonl"]`, `max_seq_tokens`, `truncate: true`, `allow_no_thinking: true`, `append_boxed_instruction: false`. With `--resume-from` + `kl_anchor_beta > 0`, step-0 reference logprobs anchor to the resumed champion.

## 4. High-Leverage Training Rules (Hard-Won Empirical Findings)
1. **Effort-Conditional `length_bonus` (`--length-bonus-min-effort 0.01` — IMPLEMENTED in `src/async_trainer.py`):** Applies `length_bonus` ONLY when `effort >= 0.01` so `16K/32K eff=0.7` stays crisp while `effort=0.0` avoids brittle 1-line mental jumps under local 2–3 bit quantization. Pair with Track 4A's step-by-step arithmetic shaping (`+25pp` explicit `>=2`-eq steps on concise prompts!).
2. **Dedicated Domain Keys Prevent Dedup Dilution:** Never rely on duplicating a dataset filename inside a single `code_agentic` list (`load_code_tasks(..., dedup=True)` drops duplicates). Use dedicated domain keys in `src/unified_env.py` (e.g., `bcb_agentic`).
3. **Protect Fast Mode & Instruction Following:** Keep `effort=0.0` sampling probability `>= 0.15–0.22` and `ifeval` weight `>= 0.12–0.15` in unified mixes.
4. **Anti-Cheat Sandbox Discipline (`bwrap`):**
   - Maintain **0% train/test overlap** across all datasets, repos, and task families.
   - Run all code/SWE/terminal/data verifiers inside `bwrap --unshare-net --unshare-pid` with pristine hidden tests copied over after agent edits.
   - Strip upstream `.git` and re-init a clean single-commit buggy repo (`prepare_buggy_repo_copy(..., init_clean_git=True)`) so `git diff` works without leaking gold commits.
   - Pass `-o addopts=''` to `pytest` so upstream `pyproject.toml` flags (e.g. `--cov`) do not crash inside the sandbox.

## 5. Monitoring & Validation
1. **Unit tests (must stay 100% green — `42/42` pass):**
   ```bash
   cd /home/jimmy/Documents/Github/tinker-math-rl
   /home/jimmy/anaconda3/envs/dl/bin/pytest -q tests/test_framework.py tests/test_phase3.py tests/test_phase4.py tests/test_phase5.py
   ```
2. **Live monitoring dashboard:** `./start_dashboard.sh --port 8785` (or sync W&B via `src/sync_wandb.py`).
3. **Delivered Phase 5 milestones & Phase 6 ideas:** See [references/phase5-roadmap.md](./references/phase5-roadmap.md).
