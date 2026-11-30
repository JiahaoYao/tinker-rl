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

## 2. Current Champion Starting Point (`v4-Frontier-Agent`)
- **Resumable State URI (pass to `--resume-from`):**
  `tinker://7b03f531-fd47-570d-9e6e-16890e752984:train:0/weights/phase4_v4a_long_horizon_rl_s100_best_s100_state`
- **Sampler URI (for eval/inference only — CANNOT be resumed or downloaded):**
  `tinker://7b03f531-fd47-570d-9e6e-16890e752984:train:0/sampler_weights/phase4_v4a_long_horizon_rl_s100_best_s100`
- **Reference Config:** `configs/phase4_v4a_long_horizon_rl.yaml` (`StableReinforce`, Adam cosine `2e-5 -> 2e-6`, `16K/32K`, `effort_probs={0.0: 0.15, 0.2: 0.45, 0.7: 0.40}`).
- **Python Env:** `/home/jimmy/anaconda3/envs/dl/bin/python`.

## 3. Launch Workflow

### A. Pure Multi-Stage On-Policy RL (Preferred Default)
Empirically verified across Phases 3 & 4: **pure multi-stage `StableReinforce` + Adam consistently beats `KL-SFT -> RL`** for generalists (even ultra-gentle `kl_anchor_beta=0.05` SFT slightly narrows `IFEval` diversity).
```bash
set -a && source /home/jimmy/.secrets && set +a
cd /home/jimmy/Documents/Github/tinker-math-rl
/home/jimmy/anaconda3/envs/dl/bin/python src/async_trainer.py \
  --config configs/<new_phase_config>.yaml \
  --resume-from tinker://7b03f531-fd47-570d-9e6e-16890e752984:train:0/weights/phase4_v4a_long_horizon_rl_s100_best_s100_state
```
- Always pass a `weights/..._state` URI to `--resume-from` (never `sampler_weights/...`).
- Leave `--resume-optimizer` unset when starting a new phase/LR schedule.

### B. Optional KL-Anchored SFT / Trajectory Mining
- `src/env.py::run_episode()` returns token-level `Trajectory` (`segments`) with **no** `.messages` field. When mining trajectories for SFT/RFT, always use `run_recorded_episode()` (`src/mine_phase4_hard.py`) or `run_recorded_swe_episode()`, and validate JSONL via `sft_data.load_sft_datums(...)` before training.
- Required `src/sft_trainer.py` keys: `datasets: ["local:/abs/path.jsonl"]`, `max_seq_tokens`, `truncate: true`, `allow_no_thinking: true`, `append_boxed_instruction: false`. With `--resume-from` + `kl_anchor_beta > 0`, step-0 reference logprobs anchor to the resumed champion.

## 4. High-Leverage Training Rules (Hard-Won Empirical Findings)
1. **Conditional `length_bonus` ONLY when `effort > 0.0`:** Global `length_bonus=0.05` cut 16K Olympiad truncation (`74% -> 42%`, doubling greedy accuracy `18% -> 36%`), but made `effort=0.0` answers ultra-terse (`~53 tok`), hurting local 2–3 bit `GSM8K Fast`. Gate `length_bonus` to `effort > 0.0` in `src/async_trainer.py` for Phase 5+.
2. **Protect Fast Mode & Instruction Following:** Keep `effort=0.0` sampling probability `>= 0.15–0.22` and `ifeval` weight `>= 0.13–0.15` in unified mixes.
3. **Anti-Cheat Sandbox Discipline (`bwrap`):**
   - Maintain **0% train/test overlap** across all datasets and repos.
   - Run all code/SWE verifiers inside `bwrap --unshare-net --unshare-pid` with pristine hidden tests copied over after agent edits.
   - Strip upstream `.git` and re-init a clean single-commit buggy repo (`prepare_buggy_repo_copy(..., init_clean_git=True)`) so `git diff` works without leaking gold commits.
   - Pass `-o addopts=''` to `pytest` so upstream `pyproject.toml` flags (e.g. `--cov`) do not crash inside the sandbox.

## 5. Monitoring & Validation
1. **Unit tests (must stay 100% green before/after edits):**
   ```bash
   cd /home/jimmy/Documents/Github/tinker-math-rl
   /home/jimmy/anaconda3/envs/dl/bin/pytest -q tests/test_framework.py tests/test_phase3.py tests/test_phase4.py
   ```
2. **Live monitoring dashboard:** `./start_dashboard.sh --port 8785` (or sync W&B via `src/sync_wandb.py`).
3. **Next concrete RL targets:** See [references/phase5-roadmap.md](./references/phase5-roadmap.md).
