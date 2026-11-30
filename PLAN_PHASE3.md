# Phase 3 Plan: Unified Frontier Math + Native-Tool Agentic Coding + Local Strata Deployment

**Base Model:** `thinkingmachines/Inkling-2-Mini:peft:65536:free` (`$0.00` compute & `$0.00` storage only)  
**Target End Product:** A single strongest general-purpose fine-tuned `Inkling-2-Mini` (`r=32` PEFT LoRA merged and quantized into dynamic `IQ3_XXS` ~11 GB and `IQ4_XS` ~15 GB GGUFs + `mtp.safetensors` DSpark drafter), running natively inside local **`strata-inkling 0.1.69`** on RTX 2080 8 GB + 46 GiB RAM.  
**Strata Parity Targets:**
- **Exact Strata Effort Grid:** `{0.0 ("none"), 0.2 ("low"), 0.7 ("medium")}` (matching `~/.local/share/strata/Strata-data/packs/inkling-2-mini-sq-10/tokenizer/chat_template.jinja`)
- **Exact Native Tool-Calling Dialect:** `tool_declare<|content_xml|>[...]` → `<|message_model|>NAME<|content_invoke_tool_json|>{"name":"NAME","args":{...}}<|end_message|>` → `<|message_tool|>NAME<|content_text|>...<|end_message|>`

---

## Phase 0 — De-Risk Export-to-Strata Pipeline First (Hard Gate)
1. Download our existing Phase-2 Math Champion (`weights/frontier_sr_s150_hard_tok8192_final`) via `tinker checkpoint download` and inspect `adapter_config.json` + `adapter_model.safetensors` tensor keys/shapes/dtypes.
2. Download official `thinkingmachines/Inkling-2-Mini` HF base weights (`model-00001-of-00001.safetensors`, `19.53 GB` + `mtp.safetensors`, `0.64 GB`).
3. Build `src/export_strata_gguf.py`: streaming layer-by-layer CPU merger (`<4 GB` peak RAM) that dequantizes NVFP4/MXFP8 base weights, adds $\frac{\alpha}{r} B A$, converts to GGUF via `llama.cpp` (`b12600`, `inkling2_loop`), computes `imatrix`, quantizes to `IQ3_XXS` / `IQ4_XS` dynamic GGUFs, and cleans up temporary BF16 shards.
4. Boot the merged GGUF directly in `strata-inkling 0.1.69` (`--native <custom.gguf> --dspark mtp.safetensors --max-context 16384`) and run `nonstream_bench` + `quick14` on the RTX 2080.
   - **Hard Gate:** Stop early ONLY if export, merge, quantize, or Strata boot hits an unrecoverable block.

---

## Phase 1 — Native-Tool Agentic Coding, Multi-File SWE & Multi-Effort Envs
1. Verify exact token-level parity between `tml_renderers.Inkling2` and Strata's `chat_template.jinja` for tool declarations, tool calls, tool responses, and effort prefixes `{0.0, 0.2, 0.7}`.
2. Build `src/swe_env.py` + `src/agentic_tools.py`:
   - Native Inkling tool suite (`list_files`, `search_files`, `read_file`, `edit_file`, `write_file`, `run_shell`) inside isolated `bwrap --unshare-net` temp repos (`<1.5s` `pytest`, zero Docker).
   - Pure-Python curated `SWE-smith` / `SWE-Gym` tasks runnable cleanly in our conda env + programmatic **Multi-File Repo Mutation Bug Factory** with visible smoke tests and read-only held-out hidden tests (strict anti-reward-hacking verifier on fresh `git diff`).
3. Upgrade `src/coding_env.py` to support **native Inkling tool calls** across Codeforces + LeetCode + **BigCodeBench-Hard** (3–5 turns).
4. Add `src/ifeval_env.py`: programmatic instruction-following / formatting verifier + fast-mode (`effort=0.0`) anchor tasks.
5. Add comprehensive unit tests in `tests/test_phase3.py` and verify 100% pass.

---

## Phase 2 — Targeted Distillation (Local Qwen3.8-Flash-Next) & On-Policy RFT
1. Mine `0/8` hard failure problems from Math (Olympiad/DeepMath-hard), Coding (Codeforces/BigCodeBench-Hard), and Multi-File SWE-Agent tasks using Inkling-2-Mini.
2. Run **Verifier-Gated Hint-Guided Self-Distillation (STaR-Hint)** via local Strata `Qwen3.8-Flash-Next Q2_0` (`http://127.0.0.1:18081/v1`):
   - Qwen generates candidate fix/solution → strictly gated by `math_verify` / `bwrap` hidden tests → extract concise 3–5 line algorithmic/root-cause hint → Inkling-2-Mini generates its own **on-policy verified trace** (in native tool dialect / effort prefix) conditioned on the hint → strip hint for training.
3. Combine ~70% on-policy Inkling RFT traces (across `effort ∈ {0.0, 0.2, 0.7}`) + ~30% verified rescue & replayed `SWE-smith-trajectories` / `DeepSeek-V4.1-Flash` coding traces (converted to Inkling's native tool dialect).

---

## Phase 3 — Two-Stage Unified Multi-Domain Async RL on Tinker (`$0.00`)
- **Auto-pruning:** Keep only best + latest checkpoints per run so Tinker checkpoint storage stays well under the free quota (~20–45 GiB).
- **Stage 3A — Ultra-Gentle KL-Anchored SFT (25–30 steps):**
  - `lr=1e-5`, `kl_anchor_beta=0.05`, exact effort parity `{0.0, 0.2, 0.7}` + native tool calls.
  - Gate: Match/beat base Inkling on math, coding, tool validity, and `effort=0.0` (`think off`).
- **Stage 3B-0 — Fast Optimizer A/B (40 steps):** Compare `Dimuon` vs `Adam` with `StableReinforce` + cosine LR; pick winner.
- **Stage 3B-1 — Unified Foundation RL (~100 steps, 8K–10K ctx):**
  - 35% Hard Math + 30% Single-Turn Hard Coding + 20% 3-Turn Native-Tool Coding + 15% IFEval / `effort=0.0` anchor.
- **Stage 3B-2 — Full Agentic Scale-Up RL (~120–150 steps, up to 20K–24K multi-turn ctx):**
  - 35% Agentic Coding (20% Multi-File SWE-Agent 6–8 turns + 15% Multi-Turn Algorithm/BigCodeBench 3–5 turns)
  - 20% Single-Turn Hard Coding (Codeforces + LeetCode + BigCodeBench-Hard)
  - 30% Hard Competition Math (DeepMath hard + Olympiad/AIME)
  - 15% General Instruction-Following & Fast-Mode (`effort=0.0`) Anchor
  - Multi-effort sampling: `0.0` (15%), `0.2` (55%), `0.7` (30%).

---

## Phase 4 — 5-Axis Cloud Eval + Local Strata GGUF Builds + RTX 2080 Benchmarks + PR
1. **5-Axis Cloud Eval (0% contamination):**
   - Multi-File Repo SWE-Agent (held-out repos, native tools, up to 10 turns)
   - Multi-Turn Algorithm/Library Coding (LeetCode, Codeforces, BigCodeBench-Hard)
   - Single-Turn Coding (HumanEval+ at `effort=0.2` & `0.0`, BigCodeBench-Hard, LeetCode, Codeforces)
   - Competition Math (AMC23, AIME24/25/26, Minerva, OlympiadBench at `effort=0.2` + `maj@4`)
   - Everyday / Fast Mode (`effort=0.0` HumanEval + GSM8K + IFEval)
2. **Final Export & Local Strata Benchmarks:**
   - Streaming merge final champion LoRA → `imatrix` dynamic `IQ3_XXS` (~11 GB) & `IQ4_XS` (~15 GB) GGUFs.
   - Install Strata config (`~/.local/share/strata/install/strata-inkling-2-mini-v3.json`) + launcher script.
   - Run local RTX 2080 `strata-inkling 0.1.69` benchmarks (`nonstream_bench`, `quick14`, `hard_eval` HumanEval/GSM8K think-off, + live local native tool-calling SWE check) comparing **Stock `SQ-10`** vs **Inkling-2-Mini-v3 GGUFs** vs **Local `Qwen3.8-Flash-Next Q2_0`**.
3. Update live dashboard + `results/phase3_report.md` + `results/phase3_report.html`, sync W&B, push branch `feat/phase3-unified-agentic-strata` over SSH to `git@github.com:JiahaoYao/tinker-rl.git`, and prepare PR.
