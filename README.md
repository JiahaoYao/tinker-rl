# Tinker Math & Agentic Async RL (`tinker-math-rl`)

> **Latest State (`2026-11-30`, Phase 5 Multi-Track Release — `v5-Apex-Agent`, `v5-Pi-Terminal-Agent`, `v5-Research-Data-Agent`, `v5-FastQuant-Closure` + `SQ-11-HQ` & FP32 LoRA Soup, `$0.00` Tinker RL):**
> See **[results/phase5_report.md](results/phase5_report.md)** (full 31-benchmark Phase 5 report), **[AGENTS.md](AGENTS.md)** (operational handbook, golden commands, local Strata/`llm-gateway` setup & gotchas), **[MEMORY.md](MEMORY.md)** (Phase 5 champion Tinker URIs, full 31-benchmark cloud & local RTX 2080 scoreboards, empirical lessons), and the modular agent runbooks in **[skills/](skills/)** (auto-discovered via **[.agents/skills.json](.agents/skills.json)**).

A modular, reusable **Asynchronous RL & Agentic Post-Training** framework built on top of **Thinking Machines Lab's Tinker SDK (`v0.40.0`)** and **`tml-renderers` (`Inkling2`)**, tested on the free **`thinkingmachines/Inkling-2-Mini:peft:65536:free`** model ($0.00).

Supports both **Tinker's native RL losses** (`grpo`, `ppo`, `cispo`, `gspo`, `stable_reinforce`) and **our own custom Score Centering / Regularized Score Centering (RSC) losses** (`sc`, `sc_tis`, `rsc`, `rsc_tis`, `custom_stable_reinforce`) built with `topk_sample_logprobs` + 2D `target_tokens` + `ServiceClient.create_custom_loss(...)`.

---

## Architecture

```text
tinker-math-rl/
├── src/
│   ├── math_grader.py       # Robust math answer extractor & grader (mathd + sympy + math_verify)
│   ├── eval_math.py         # Async multi-benchmark evaluator (GSM8K, MATH-500, AMC23, AIME24, AIME25)
│   ├── env.py               # Single- & multi-turn AgentEnv protocol + token-exact Segment/Trajectory tracking
│   ├── sandbox.py           # Lightweight bubblewrap (bwrap) isolated Python sandbox (~50ms startup, no net)
│   ├── agentic_math_env.py  # Multi-turn Math + Python tool-use environment using Inkling2.bridge_to_next_turn
│   ├── rsc_losses.py        # Composable torch.fx-traceable SC / RSC / Custom StableReinforce custom losses
│   ├── algorithms.py        # Unified AlgoConfig & Datum builder for all 10 native + custom RL algorithms
│   ├── async_trainer.py     # Async Producer/Consumer RL engine (dynamic filtering, bounded staleness, W&B)
│   ├── dashboard_server.py  # Live auto-refreshing (5s) local monitoring web dashboard (stdlib HTTPServer)
│   ├── build_html_report.py # Self-contained static HTML dashboard exporter -> results/dashboard.html
│   └── sync_wandb.py        # Backfill / live-tail JSONL runs into Weights & Biases
├── start_dashboard.sh       # Launch live dashboard (default port 8765 or --port 8785)
├── .agents/skills.json      # Auto-registers skills/ for Antigravity agent discovery
├── skills/                  # Modular agent skills (RL training, cloud eval, Strata export, RTX 2080 serving)
├── data/                    # Downloaded train/test competition math JSON datasets
└── results/                 # Baseline summaries, per-run JSONL logs, evals, and dashboard.html
```

## Modular Agent Skills (`skills/`)

The repo's operational docs, champion checkpoints, and RTX 2080 serving recipes are summarized into 4 task-focused skills registered via [`.agents/skills.json`](.agents/skills.json):

| Skill | Focus |
|---|---|
| [`tinker-rl-training`](skills/tinker-rl-training/SKILL.md) | Free `$0.00` Tinker RL / KL-SFT guardrails, `v4-Frontier` resume recipe, `bwrap` anti-cheat rules, and [Phase 5 roadmap](skills/tinker-rl-training/references/phase5-roadmap.md) |
| [`tinker-cloud-eval`](skills/tinker-cloud-eval/SKILL.md) | 19-bench 6-axis + 7-bench `16K/32K eff=0.7` + 3-year AIME `maj@4` cloud eval workflows, report/dashboard regen, and verified baselines |
| [`strata-inkling-export`](skills/strata-inkling-export/SKILL.md) | `weights/..._state` LoRA download, Native `.strata` v1.1 `SQ-10` / `SQ-9-Fast` packing, NVFP4 zero-tie invariant, `--selfcheck --verify-hash`, and optional `IQ3_XXS` GGUF |
| [`rtx2080-strata-serving`](skills/rtx2080-strata-serving/SKILL.md) | RTX 2080 8 GB serving map (`llm-gateway :8090`, Strata `0.1.71 + DFlash2 + 32K k8v4`, Qwen `0.1.69`), Open WebUI tuning, gotchas, and live benchmarks |

---

## Supported RL Algorithms (`--algo`)

### 1. Tinker Native RL Losses (`forward_backward`)
| `--algo` | Tinker `loss_fn` | Notes |
|---|---|---|
| `grpo` | `importance_sampling` | Group-relative advantages + IS |
| `ppo` | `ppo` | Token-level clipped surrogate |
| `cispo` | `cispo` | Clipped importance-sampling policy optimization |
| `gspo` | `gspo` | Sequence-level clipped ratio + `sequence_ratio_mask` |
| `stable_reinforce` | `stable_reinforce` | Tinker's built-in stability-corrected RL (`record_stability_info=True` + provenance spans) |

### 2. Custom Score Centering & RSC Losses (`forward_backward_custom` + `topk_sample_logprobs`)
Implements [Score Centering (arXiv:2609.20807)](https://arxiv.org/abs/2609.20807) and [Regularized Score Centering (arXiv:2611.21791)](https://arxiv.org/abs/2611.21791) cleanly on top of Tinker:
| `--algo` | Score Centering | TIS (`--tis-cap`) | Behavior KL (`--kl-coeff`) | Description |
|---|:---:|:---:|---|---|
| `sc` | Yes | No | None | Pure Score Centering (eliminates constant-reward off-policy drift) |
| `sc_tis` | Yes | Yes | None | Score Centering + Truncated Importance Sampling |
| `rsc` | Yes | No | Reverse `KL(pi \|\| mu)` | Regularized Score Centering without IS |
| `rsc_tis` | Yes | Yes | Reverse `KL(pi \|\| mu)` | **Full RSC + TIS** from arXiv:2611.21791 |
| `custom_stable_reinforce` | Yes | Yes | Forward `KL(mu \|\| pi)` | Open-source StableReinforce-style variant (SC + TIS + Forward KL) |

---

## Quick Start

```bash
# 1. Load your Tinker API key
source ~/.secrets

# 2. Run a baseline evaluation
python3 src/eval_math.py \
  --benchmarks amc23 aime24 aime25 \
  --limit 30 --max-tokens 4096 --effort 0.25 --tag baseline_eff025_tok4096

# 3. Train with RSC + TIS (or any of the 10 algorithms)
python3 src/async_trainer.py \
  --run-name rsc_tis_s60_g8_tok4096 \
  --algo rsc_tis \
  --train-datasets aime amc \
  --steps 60 --groups-per-step 8 --group-size 8 \
  --max-tokens 4096 --eval-max-tokens 4096 \
  --lr 5e-5 --rank 32 --kl-coeff 0.05 --tis-cap 2.0 --topk-aux 4 \
  --num-workers 12 --max-staleness 2 --eval-every 15

# 4. Train multi-turn Agentic Python Sandbox RL
python3 src/async_trainer.py \
  --run-name agentic_rsc_tis \
  --env agentic_python --max-turns 4 \
  --algo rsc_tis --steps 60 --max-tokens 2048

# 5. Start the live monitoring dashboard
./start_dashboard.sh --port 8785
```

---

## Experimental Results (`thinkingmachines/Inkling-2-Mini:peft:65536:free`, $0.00)

Evaluated at `effort=0.25`, greedy `temp=0.0`, `n=30` held-out problems per benchmark (`AMC23`, `AIME24`, `AIME25`). All 60-step runs use `groups_per_step=8`, `G=8`, `max_tokens=4096`, `lr=5e-5`, `rank=32`, `max_staleness=2`, `12` async workers.

| Algorithm / Implementation | KL Direction | Best Step | AMC23 | AIME24 | AIME25 | 3-Bench Avg | Avg Eval Tokens |
|---|---|---:|---:|---:|---:|---:|---:|
| **Base (`2048` tok)** | — | 0 | 70.0% | 40.0% | 33.3% | **47.8%** | 1,601 tok |
| **Base (`4096` tok)** | — | 0 | 83.3% | 70.0% | 56.7% | **70.0%** | 2,394 tok |
| *Base (`8192` tok, 2× budget)* | — | 0 | *90.0%* | *80.0%* | *66.7%* | *78.9%* | *3,333 tok* |
| **`GSPO`** *(Tinker native)* | None | 60 | 80.0% | 83.3% (+13.3%) | 63.3% (+6.7%) | **75.6%** (+5.6%) | 2,127 tok (-11%) |
| **`RSC + TIS`** *(Custom, arXiv:2611.21791)* | Reverse `KL(π‖μ)` | **45** | 83.3% | **86.7%** (+16.7%) | **70.0%** (**+13.3%**) | **80.0%** (**+10.0%**) | 2,242 tok (-6%) |
| **`RSC + TIS`** *(Step 60)* | Reverse `KL(π‖μ)` | 60 | **86.7%** | **86.7%** (+16.7%) | 53.3% (-3.3%) | 75.6% (+5.6%) | 2,133 tok (-11%) |
| **`Custom StableReinforce`** *(Custom)* | Forward `KL(μ‖π)` | **60** | 83.3% | **86.7%** (+16.7%) | **66.7%** (+10.0%) | **78.9%** (+8.9%) | 2,070 tok (-14%) |
| **`StableReinforce`** *(Tinker native)* | Forward `KL(μ‖π)` | **60** | 83.3% | **90.0%** (**+20.0%**) | **66.7%** (+10.0%) | **80.0%** (**+10.0%**) | **1,762 tok (-26%)** |

### Key Conclusions
1. **Score Centering + TIS + Behavior KL works — and can be reproduced cleanly in open code**: Our custom `Custom StableReinforce` (`78.9%`) and `RSC + TIS` (`80.0%` peak at step 45) matched or came within 1 problem of Tinker's proprietary `StableReinforce` (`80.0%`), and all three beat `GSPO` (`75.6%`) under async off-policy lag.
2. **Phase 2 Frontier Results (Full Report: [`results/final_report.md`](results/final_report.md))**:
   - **Math (`frontier_sr_s150_hard_tok8192_best_s125`)**: 6-benchmark macro avg jumped **`59.1% → 74.0%` (+14.9%)** with **-34% fewer tokens** — **AIME24 `93.3%` (`96.7% maj@4`)**, **AIME26 (unseen) `90.0%`**, **OlympiadBench `8% → 48%` (+40%, 6×!)**.
   - **Gentle KL-Anchored SFT $\rightarrow$ RL**: Fixing effort-header mismatch, `\boxed{}` normalization, gentle `lr=1.5e-5`, and adding a Base-Policy KL Trust-Region Anchor (`β=0.05`) flipped naive SFT's `5%` crash into **`77.5%`**, and Stage-2 RL lifted it to **`96.0%` AMC23 / `80.0%` AIME25 & AIME26**.
   - **Multi-Turn Agentic Python Math (`bwrap`, `2K`/turn)**: Hit **`96.7%` AMC23** and **`86.7%` AIME26** with **-64% fewer tokens** than Base 8K.
   - **Sandboxed Coding RL (`bwrap`, `0%` syntax/indent error)**: Single-turn Coding RL pushed **LeetCode `60% → 80%`** and **Codeforces `33.3% → 50%`** (`-19%` tok); 3-turn **Agentic Coding RL** jumped to **`90.0%` LeetCode (+30%)** and **`60.0%` Codeforces (+26.7%, peak `63.3%`)**!
3. **Zero-cost, single-process async RL**: Total verified Tinker compute & storage cost across all 13 runs and unified evaluations was **`$0.00 USD`**.


