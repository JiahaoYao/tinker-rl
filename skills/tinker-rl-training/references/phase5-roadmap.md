# Phase 5+ High-ROI RL Targets (`v5-Apex-Agent` & Specialist Ideas)

Start from **`v4-Frontier-Agent`** (`tinker://7b03f531-fd47-570d-9e6e-16890e752984:train:0/weights/phase4_v4a_long_horizon_rl_s100_best_s100_state`):

1. **Effort-Conditional Length Bonus (Fix Local Fast-Mode Regression):**
   - Modify `src/async_trainer.py` so `length_bonus` applies only when `effort > 0.0`, fixing local `GSM8K Fast` (`45% -> 95%+`) and `IFEval Fast` (`60% -> 85%+`) while keeping 16K/32K `effort=0.7` concise.
2. **Recover `leetcode_1t` (`70% -> 85%+`) & `aime25 @ eff=0.2` (`73.3% -> 86%+`):**
   - Re-include LeetCode explicitly in `code_single_datasets` (`code_single` weight `0.05 -> 0.10`) and balance `effort_probs: {0.0: 0.20, 0.2: 0.45, 0.7: 0.35}`.
3. **Break Through `BigCodeBench-Hard` (`27.5% -> 45%+`):**
   - Mine failing `numpy`/`pandas`/`scipy`/`matplotlib`/`sklearn` tasks with multi-rollout (`G=8`, `eff=0.7`, `6` turns) encouraging docstring/signature inspection and edge-case testing inside `bwrap`.
4. **Scale Real-World OSS SWE (`12 -> 30+` Repos, 500–1,000 Tasks):**
   - Expand `src/build_real_swe.py` beyond the initial 12 `SWE-smith-py` repos to larger multi-file bug-fix repos (add a held-out multi-file `combine_file`/`pr_mirror` split; target `85%+` cloud, `80%+` local RTX 2080).
5. **32K–64K Long-Context & Repo-Scale RL:**
   - Leverage Tinker's free `65,536` context (matching local RTX 2080's `32K` 100%-VRAM `k8v4` KV) for multi-document QA, repo-scale codebase navigation, and strict citation/groundedness verification.
6. **Bespoke Local Workflow Adapters (Fast ~67s `.strata` Packing):**
   - **Pi / OpenCode / Terminal Agent:** Multi-turn RL directly on bash/git/patch tool schemas.
   - **Research / Structured Extraction / Data-Analysis Agent:** Verifiable JSON-schema, grounded-citation, and DuckDB/SQLite/CSV analytics tasks in `bwrap`.
   - **Local Quant Quality Closure:** Test local PEFT LoRA soup (`0.75 * v4 + 0.25 * v3`) and lightweight Hessian/GPTQ error-feedback in `src/export_strata_sq10.py`.
