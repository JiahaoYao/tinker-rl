# Phase 2 Research Plan — Pushing Benchmarks & Reusable Async RL Framework

## Diagnosis of Phase 1 (Why We Can Push Much Further)

In Phase 1 (`60 steps`, `max_tokens=4096`, `effort=0.25`, `train/aime + train/amc`), `StableReinforce` raised 3-benchmark average from **70.0% → 80.0%** (**AIME24: 70.0% → 90.0%**, **AIME25: 56.7% → 66.7%**) while cutting eval tokens by **-26%**.

Auditing the Phase 1 logs revealed **five concrete bottlenecks** holding back peak accuracy and research velocity:

1. **80% of rollout compute was wasted on trivial AMC problems**: `train/amc` has median difficulty `1.5`, so `ok/bad` reached `2,046 / 517` (~80% zero-variance all-correct skips). Meanwhile `train/deepscaler` has **7,442 hard problems (`difficulty >= 4.0`)** with **0/30 contamination** against `AIME24`, `AIME25`, `AIME26`, `AMC23`, `Minerva`, and `OlympiadBench`.
2. **No LR schedule & no checkpoint resumption**: Constant LR caused `RSC + TIS` to peak at Step 45 (`80.0%`, `AIME25=70.0%`) and overshoot by Step 60 (`75.6%`). Adding **warmup + cosine decay**, **grad clipping**, and **auto-save best checkpoint** (`save_state` + `save_weights_for_sampler`) solves this cleanly.
3. **Hard problems still truncated at 4K tokens**: Even at Step 60, `23.3%` of `AIME25` still hit `4096` tokens. Raising training/eval context to **`8192` tokens** on hard `deepscaler >= 4.0 + aime` (and/or offloading heavy algebra to our **`bwrap` Python sandbox**) removes the ceiling.
4. **No online difficulty curriculum**: Sampling uniformly keeps revisiting already-mastered (`8/8`) prompts across epochs. A lightweight **bandit/online curriculum** that tracks per-task solve rates and prioritizes the `0.15–0.85` goldilocks zone dramatically boosts gradient density.
5. **Reusability & Eval rigor**: Adding **YAML experiment configs** (`configs/*.yaml`), **`pass@k` + majority-voting `maj@k`** evaluation, **multi-turn agentic evaluation** (so `agentic_python` runs are evaluated *with* the Python sandbox!), **`Dimuon` optimizer** support (Tinker's native Muon variant), and a **`pytest` test suite** turns this repo into a durable research platform.

---

## Benchmarks Suite (Zero Train/Test Contamination Verified)

| Benchmark | Size | Role |
|---|---:|---|
| **AIME24** | 30 (full) | Core competition math (Phase 1 comparison) |
| **AIME25** | 30 (full) | Core harder competition math (Phase 1 comparison) |
| **AIME26** | 30 (full, brand-new!) | Unseen 2026 AIME generalization test (`MathArena/aime_2026`) |
| **AMC23** | 83 (full) | Speed & breadth regression check |
| **Minerva Math** | 272 (subset 50 / full) | Out-of-domain STEM/college math generalization |
| **OlympiadBench** | 675 (subset 50 / full) | Extreme olympiad-level math ceiling |

---

## Phase 2 Execution Roadmap

1. **Framework Upgrade (Reusable Research Platform)**:
   - `src/config.py`: Dataclass + YAML config loader with CLI override (`--config configs/xxx.yaml`).
   - `src/curriculum.py`: Online difficulty curriculum (`TaskCurriculum`) tracking per-task empirical pass rate, retiring mastered (`p >= 0.95`) and hopeless (`p == 0` after 2 tries) prompts, prioritizing `0.15 <= p <= 0.85`.
   - `src/async_trainer.py`:
     - Cosine LR schedule with linear warmup (`--lr-schedule cosine|constant`, `--warmup-steps`, `--min-lr-ratio`)
     - Optimizer selector (`--optimizer adam|dimuon`, `--grad-clip-norm`)
     - Resume from any Tinker checkpoint (`--resume-from tinker://...`)
     - Best-checkpoint tracking & persistent `save_weights_for_sampler` + `save_state`
     - True multi-turn evaluation when `--env agentic_python` is active (evaluates with the `bwrap` Python sandbox!)
     - Configurable eval `pass@k` / `maj@k` alongside greedy `pass@1`.
   - `src/eval_math.py`: Supports `maj@k` (self-consistency majority vote), `pass@k`, `tinker://` checkpoint evaluation, and `--env agentic_python` sandboxed evaluation.
   - `tests/`: Unit tests covering `math_grader`, `rsc_losses` (zero-drift proof & finite grads), `algorithms` (all 10 algos), `curriculum`, `sandbox`, and `config`.

2. **Diagnostic Benchmark Sweep (Fast, ~4 min)**:
   - Evaluate **Base `Inkling-2-Mini (free)`** at `8192` tokens (`effort=0.25` and `effort=0.5`) on **AIME24, AIME25, AIME26, Minerva(50), OlympiadBench(50)**.
   - Evaluate our **Phase 1 `StableReinforce` Step-60 checkpoint** at `8192` tokens on the exact same suite (instant check: how much does our Phase 1 LoRA generalize to unseen **AIME26**, **Minerva**, and **OlympiadBench** at 8K?!).
   - Evaluate **Base `Inkling-2-Mini` WITH the `bwrap` Python Sandbox (`agentic_python`, 4 turns)** on AIME24/25/26 to establish the agentic baseline!

3. **Flagship Experiment A — Long-Horizon Hard-Curriculum RL (`frontier_sr_s150_hard_tok8192`)**:
   - `train_datasets = [deepscaler (difficulty >= 4.0), aime]` (~8,200 hard problems, 0% contamination) + online curriculum.
   - `StableReinforce`, `150 steps`, `groups_per_step=8`, `G=8`, `max_tokens=8192`, `rank=32`, `lr=5e-5` with **cosine decay**, `max_staleness=3`, eval every `25` steps on **AIME24 + AIME25 + AIME26 + AMC23** (saving best checkpoint automatically!).

4. **Flagship Experiment B — Multi-Turn Agentic Python Sandbox RL (`agentic_sr_s80_bwrap`)**:
   - `--env agentic_python --max-turns 4 --max-tokens 2048` on hard AIME/DeepScaleR problems, teaching `Inkling-2-Mini` to write, execute, debug, and verify Python/SymPy scripts inside `bwrap` to crush hard competition math!

5. **Flagship Experiment C — Optimizer & RSC Frontier (`dimuon` vs `adam` & `rsc_tis` with cosine decay)**:
   - Test whether Tinker's native **`Dimuon`** optimizer or **cosine-decayed `RSC + TIS`** pushes peak AIME25/26 even higher.
