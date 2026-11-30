# Phase 5 Delivered Milestones & Phase 6 Horizon

## Phase 5 — ALL 4 Tracks Completed (`$0.00` on `Inkling-2-Mini:peft:65536:free`)
1. **Track 1 (`v5-Apex-Agent` — `s100` & `s50`):**
   - Implemented effort-conditional `--length-bonus-min-effort 0.01`, dedicated `bcb_agentic` domain (fixing Phase 4 dedup dilution), `620` train real-OSS SWE tasks across 13 repos (+ 30 held-out tasks across 3 NEW unseen repos `arrow`, `oauthlib`, `pyasn1`), and `300` train / `48` test `11K–34K` Long-Context RL.
   - Results: **`v5-Apex s100`** hit **`71.80%`** 19-bench (`82.5%` SWE-Hard, `86.7%` LC-4t, `80.0%` LC-1t, `90%` AIME24, `86.7%` AIME26, `52%` Minerva), **`61.43%`** 16K `eff=0.7` (`+3.57pp` vs v4; `46%` Olympiad, `90%` AIME25 / `100%` pass@4, `66.7%` CF-1t), **`69.00%`** 26-bench (`+1.45pp`), and **`71.81%`** 31-bench ALL-IN; **`v5-Apex s50`** hit **`90.33%`** on Phase 5 5-suite (`79.5%` Real-SWE, `90%` Real-SWE-v5-Hard).
2. **Track 2 (`v5-Pi-Terminal-Agent` — `s60`):**
   - Trained directly on exact `@earendil-works/pi-coding-agent` schemas (`read`, `bash`, batched `edit(edits:[{oldText,newText}])`, `write`, `grep`, `find`, `ls`) across `380` `bwrap`-verified tasks.
   - Results: **`89.6%`** `pi_terminal` (`real_swe` via exact `pi` tools **`66.7% → 79.2%` (+12.5pp)**, 6/6 terminal archetypes `100%`), **`90.0%`** `real_swe_v5_hard` (`oauthlib 100%`), packed into `Inkling-2-Mini-v5-Pi-Agent-SQ-9-Fast.strata` (`8.95 GB`).
3. **Track 3 (`v5-Research-Data-Agent` — `s80`):**
   - Trained across `360` `bwrap`-verified tasks (`sql_analytics`, `stats_modeling`, `etl_pipeline`, `viz_codegen`, `research_synthesis` with offline DuckDB/SQLite/scipy/statsmodels/sklearn/matplotlib + `[doc_id]` groundedness).
   - Results: **`97.9%` (`47/48`)** `long_context` (`log_agg 8.3% Base → 50% v4 → 91.7%`!), **`89.6%`** `research_data` (`100%` SQL/Stats/Viz/Synthesis), **`95.0%`** `ifeval_eff00` (all-time record!), packed into `Inkling-2-Mini-v5-Research-SQ-10.strata` (`10.47 GB`).
4. **Track 4 (`v5-FastQuant-Closure` + `SQ-11-HQ` + Multi-LoRA Soup):**
   - Targeted `100% eff=0.0` RL (`s40`) hit **`84.1%` (`37/44`) Real-OSS SWE (all-time record, `+6.8pp` vs v4!)**, **`100.0%` GSM8K Fast** (`+25.0pp` explicit `>=2`-eq steps on un-hinted concise prompts!), **`93.3%/95.0%` IFEval**, **`93.8%` Long-Context**, **`50.5%/68.0%/58.0%` Olympiad 16K `maj@4` (all-time record!)**.
   - Added `--lora-soup` (FP32 linear/TIES) + homogeneous **`sq11_hq`** (`3,057 S3_K+S3_K + 15 SF4`, `11.66 GB`) in `src/export_strata_sq10.py`, cutting `down_proj` quant wMSE **`4.68×`** (`corr 0.9111 → 0.9795`).

## Phase 6 High-ROI Horizon
1. **Live Local RTX 2080 Rollout & `llm-gateway` Promotion:** Benchmark the 4 packed Phase 5 `.strata` builds via `src/bench_local_strata.py` once `llama-loop-probe` completes, and promote `v5-Apex-Soup-SQ-11-HQ` / `SQ-10` and `v5-Pi-Agent-SQ-9-Fast` into live `llm-gateway :8090` slots.
2. **BigCodeBench-Hard Dedicated Trajectory RL (`27.5% → 45%+`):** Dedicated 6-turn `effort=0.7` RL with library signature inspection (`inspect.signature`, `help()`) and synthetic scientific-Python edge-case fuzzing.
3. **ETL Pipeline & Harder Multi-File Repo Scaling:** Boost `research_data`'s remaining weak family (`etl_pipeline` `50% → 90%+`) and expand `real_swe` to multi-file PR commits (`combine_file` / `pr_mirror`).
4. **Cross-Specialist 3-Way / 4-Way LoRA Soup Sweep:** Evaluate FP32 linear & TIES soups of `{v5-Apex s100, v5-FastQuant s40, v5-Research s80, v5-Pi s60}` locally on RTX 2080 in `SQ-11-HQ` (~67s per pack, `$0.00`).
