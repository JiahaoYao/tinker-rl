---
name: strata-inkling-export
description: >-
  Download a Tinker Inkling-2-Mini PEFT LoRA checkpoint (`weights/..._state`) and pack
  it into native `.strata` v1.1 (`SQ-10` or `SQ-9-Fast`) or optional GGUF (`IQ3_XXS`)
  for local RTX 2080 inference, with SHA-256 and CUDA self-check verification. Use when
  exporting a new fine-tuned Inkling-2-Mini model to Strata or modifying `export_strata_sq10.py`.
---

# Native `.strata` v1.1 & GGUF Export Runbook

## 1. Key Paths & Requirements
- **Exporter (native `.strata` v1.1, ~67s on RTX 2080 CUDA):** `src/export_strata_sq10.py`
  *(Do NOT use `strata_pack.py`/`iq_pack.py` — those are for Strata's Qwen PLE engine, not `strata-inkling`.)*
- **Base HF weights (kept locally):** `artifacts/base_inkling2_mini`
- **Template `.strata`:** `/home/jimmy/.local/share/strata/Strata-data/models/inkling-2-mini/Inkling-2-Mini-SQ-10.strata`
- **Precomputed `.imatrix` (for `sq9_fast`):** `artifacts/phase4_gguf/Inkling-2-Mini-v4-Frontier.imatrix`
- **Verifier binary (`0.1.71`):** `/home/jimmy/.local/share/strata/components/shapes/inkling2/engine/0.1.71-linux-x86_64-cuda-cuda13/strata-inkling`
- **GPU check:** Always check `nvidia-smi` first (needs free RTX 2080 VRAM for `--device cuda`). Write outputs directly to `artifacts/` (never `/tmp`, which has small tmpfs quota).

## 2. Export Procedure

### Step 1: Download Training Weights Checkpoint (NOT `sampler_weights/`!)
`tinker checkpoint download` rejects `sampler_weights/`; always download `weights/..._state` (exports PEFT `adapter_config.json` + `adapter_model.safetensors`, `1.48 GB`, `217/217` pairs, `$0.00`):
```bash
set -a && source /home/jimmy/.secrets && set +a
cd /home/jimmy/Documents/Github/tinker-math-rl
tinker checkpoint download --output artifacts/phase5_champion_lora \
  "tinker://<run_id>:train:0/weights/<best_state_name>"
```

### Step 2: Pack Native `.strata` v1.1 (`SQ-10` and/or `SQ-9-Fast`)
```bash
LORA="artifacts/phase5_champion_lora/<downloaded_subdir>"

# Primary coding-agent tier: SQ-10 (10.47 GB, KLD=0.0038, Top-1=100%, best SWE accuracy)
/home/jimmy/anaconda3/envs/dl/bin/python src/export_strata_sq10.py \
  --lora-dir "$LORA" --preset sq10 --build-name SQ-10 \
  --out-strata artifacts/phase5_strata/Inkling-2-Mini-v5-SQ-10.strata \
  --device cuda

# Fastest daily tier: SQ-9-Fast (8.95 GB, top-512 hot S3_K+S2_K + 15 SF4 + 2,545 imatrix S2_K)
/home/jimmy/anaconda3/envs/dl/bin/python src/export_strata_sq10.py \
  --lora-dir "$LORA" --imatrix artifacts/phase4_gguf/Inkling-2-Mini-v4-Frontier.imatrix \
  --preset sq9_fast --build-name SQ-10 \
  --out-strata artifacts/phase5_strata/Inkling-2-Mini-v5-SQ-9-Fast.strata \
  --device cuda
```
- **Why `SQ-9-Fast` over `SQ-8-Turbo`:** `SQ-8-Turbo` (all `S2_K`) was strictly dominated — lower quality (`61.1%` vs `64.9%`) and slower in live HTTP sessions due to lower drafter acceptance. Do not use `sq8_turbo` for production.

### Step 3: Mandatory Hash & Forward Self-Check
Verify all 6 section SHA-256 digests and CUDA forward sanity before serving:
```bash
ENG=/home/jimmy/.local/share/strata/components/shapes/inkling2/engine/0.1.71-linux-x86_64-cuda-cuda13
LD_LIBRARY_PATH="$ENG" "$ENG/strata-inkling" \
  --selfcheck --verify-hash --native artifacts/phase5_strata/Inkling-2-Mini-v5-SQ-10.strata
```

### Optional: Max-Quality `IQ3_XXS` GGUF Backup
Requires `>= 85 GiB` free disk during temporary BF16/Q8_0 conversion (`12.66 GB` final file; `74.2%` 6-suite avg on `v4`, slower at `16.8 tok/s`):
```bash
/home/jimmy/anaconda3/envs/dl/bin/python src/export_strata_gguf.py \
  --base-dir artifacts/base_inkling2_mini --lora-dir "$LORA" \
  --out-dir artifacts/phase5_gguf --name Inkling-2-Mini-v5 \
  --quants IQ3_XXS --imatrix-chunks 16 --threads 12
```

## 3. Critical Quantization Invariant (NEVER Regress!)
- **NVFP4 Exact-Zero Mid-Riser Bug:** `6.89%` of base NVFP4 weights (`layers 0..19`) are exact `0.0`, which lies dead on the half-integer tie boundary of mid-riser `S2_K` (`1.5`) and `S3_K` (`3.5`). Naive `torch.round((W_base + dW)/step + qmax)` sign-amplifies tiny `±2.7e-5` LoRA deltas by **`280x–1,500x`**, collapsing SWE tool calling to `0/8`!
- Always preserve `apply_unbiased_lora_delta_to_sk()` (Stock-GPTQ-anchored unbiased stochastic delta merge, `KLD=0.0038`) and near-zero unbiased rounding in `encode_sk_torch()` (plus the `w2` `C=1152` `imp_c.unsqueeze(0).expand(R, C).reshape(nb, 4, 64)` broadcast fix).
- Homogeneous expert sizes (`IQ3_XXS`) outperform mixed-quant GGUFs (`LoopCore-UD`) in Strata's tiering (`+24%` faster decode).
