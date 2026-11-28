## Phase 2: Frontier Async RL, KL-Anchored SFT, RFT, Sandboxed Coding & Multi-Turn Agentic RL

This PR delivers the full Phase-2 research platform upgrade and empirical benchmark campaign on `thinkingmachines/Inkling-2-Mini:peft:65536:free` (**`$0.00` verified compute & storage cost** across all 13 runs).

### Summary of Reports (Included in Repo)
- **Executive HTML Report**: [`results/final_report.html`](results/final_report.html)
- **Full Markdown Research Report**: [`results/final_report.md`](results/final_report.md)
- **Interactive All-Run Curve Dashboard**: [`results/dashboard.html`](results/dashboard.html) (and `./start_dashboard.sh --port 8785`)
- **Weights & Biases Project**: https://wandb.ai/jimmy-yao/tinker-math-rl

---

### Headline Benchmark Results (`$0.00` Free Tinker Model)

| Domain / Track | Winner | Base &rarr; Post-Trained | Token Compression |
|---|---|---|---:|
| **Math 6-Benchmark (`pass@1`, 8K)** | `frontier_sr_s150_hard_tok8192_best_s125` | **6-Bench Avg**: `59.1% -> 74.0%` (**+14.9%**) · **AIME24**: `80.0% -> 93.3%` · **AIME26 (unseen)**: `70.0% -> 90.0%` · **OlympiadBench**: `8.0% -> 48.0%` (**6x!**) | **-34%** |
| **Math `maj@4` Self-Consistency** | `frontier_sr_s150_hard_tok8192_best_s125` | **AIME24**: `96.7%` (29/30) · **AIME25**: `83.3%` (`pass@4=90%`) · **AIME26**: `90.0%` (**90.0% AIME Avg!**) | **-29%** |
| **Multi-Turn Agentic Python Math (`bwrap`)** | `agentic_sr_s80_bwrap_4turns` | **AMC23**: `96.7%` (29/30) · **AIME26**: `53.3% -> 86.7%` (**+33.4%**) · **4-Bench Avg**: `82.5%` | **-64%** |
| **Gentle KL-Anchored SFT &rarr; Stage-2 RL** | `sft_gentle_to_rl_sr_s100_tok8192` | Fixed naive SFT's `5%` crash into `77.5%` (effort header + `\boxed{}` norm + `lr=1.5e-5` + KL anchor `beta=0.05`), then Stage-2 RL reached **96.0% AMC23-50 / 80.0% AIME25 & AIME26** | **-23%** |
| **Single-Turn Coding RL (`bwrap`)** | `coding_sr_s60_bwrap_tok4096` | **LeetCode**: `60.0% -> 80.0%` (**+20.0%**) · **Codeforces**: `33.3% -> 50.0%` (**+16.7%**) · `0.0%` syntax/indent err | **-19%** |
| **Multi-Turn Agentic Coding RL (`bwrap`)** | `agentic_coding_sr_s60_bwrap_3turns` | **LeetCode**: `60.0% -> 90.0%` (**+30.0%**) · **Codeforces**: `33.3% -> 60.0%` (**+26.7%**, peak `63.3%`) · `0.0%` syntax/indent err | 3-turn debug |

---

### Major Codebase Upgrades
- `src/sft_data.py` & `src/sft_trainer.py`: Streaming Jackrong HF distillation loader + `Inkling2` effort-aligned SFT + `\boxed{}` normalization + `torch.fx` quadratic Base-Policy KL Trust-Region Anchor (`kl_anchor_beta`).
- `src/rft_generate.py`: On-policy Rejection-Sampling Fine-Tuning generator (shortest-correct trajectory selector).
- `src/curriculum.py` & `src/config.py`: Online difficulty curriculum (retires trivial/hopeless prompts, oversamples goldilocks band) + YAML config loader with CLI overrides (`configs/*.yaml`).
- `src/coding_env.py`, `src/eval_code.py`, upgraded `src/sandbox.py`: `bubblewrap` isolated Python verifier for HumanEval+, LeetCode, KodCode, and Codeforces stdin/stdout with single-turn & multi-turn traceback debugging + syntax/indentation error tracking.
- `src/async_trainer.py` & `src/env.py`: Cosine LR + warmup, `Dimuon` & `Adam`, checkpoint resume, auto-best `save_weights_for_sampler`, and fixed multi-turn provenance spans for `StableReinforce`.
- `tests/test_framework.py`: **22/22 offline unit tests passing**.
