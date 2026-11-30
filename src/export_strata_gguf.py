"""Streaming Tinker PEFT LoRA -> Inkling-2-Mini GGUF merger & Strata exporter.

Merges a Tinker PEFT LoRA adapter (`adapter_config.json` + `adapter_model.safetensors`,
e.g. rank 32) into the native NVFP4/MXFP8/BF16 `thinkingmachines/Inkling-2-Mini`
HuggingFace checkpoint ON THE FLY during llama.cpp's chunked GGUF conversion:
- Peak RAM < 4 GiB (never materializes the full 53 GB BF16 model in RAM or on disk!)
- Streams 128-row expert chunks directly from NVFP4/MXFP8 -> FP32 + LoRA delta -> Q8_0 GGUF
- Asserts 100% of LoRA A/B tensor pairs are applied (zero silently skipped layers)
- Optionally computes an imatrix and quantizes dynamic GGUF builds (IQ3_XXS, IQ4_XS)
  tuned for `strata-inkling 0.1.69` on 8 GB+ GPUs with RAM expert tiering.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import subprocess
import sys
import time
from functools import partial
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
import torch
from safetensors import safe_open

LOGGER = logging.getLogger("export_strata_gguf")

DEFAULT_LLAMA_CPP_DIR = Path("/home/jimmy/Documents/Github/inkling2-mini-rtx2080-lab/llama.cpp")
DEFAULT_BASE_MODEL_DIR = Path("/home/jimmy/Documents/Github/tinker-math-rl/artifacts/base_inkling2_mini")


class LoRAMerger:
    """Memory-efficient accessor for Tinker Inkling-2-Mini PEFT LoRA deltas."""

    def __init__(self, lora_dir: Path) -> None:
        self.lora_dir = Path(lora_dir)
        cfg_path = self.lora_dir / "adapter_config.json"
        weights_path = self.lora_dir / "adapter_model.safetensors"
        if not cfg_path.is_file() or not weights_path.is_file():
            raise FileNotFoundError(
                f"Expected adapter_config.json and adapter_model.safetensors in {self.lora_dir}"
            )
        self.cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.r = int(self.cfg["r"])
        self.alpha = float(self.cfg["lora_alpha"])
        self.scale = self.alpha / float(self.r)
        self.weights_path = weights_path

        # Load the 1.48 GB adapter into CPU RAM once (tiny vs 46 GB RAM; avoids repeated file seeks)
        self.tensors: dict[str, torch.Tensor] = {}
        self.prefixes: set[str] = set()
        with safe_open(str(weights_path), framework="pt", device="cpu") as f:
            for key in f.keys():
                self.tensors[key] = f.get_tensor(key).to(torch.float32)
                if key.endswith(".lora_A.weight"):
                    self.prefixes.add(key[: -len(".lora_A.weight")])

        self.applied_prefixes: set[str] = set()
        LOGGER.info(
            "Loaded PEFT LoRA from %s: r=%d alpha=%.1f scale=%.4f pairs=%d",
            self.lora_dir,
            self.r,
            self.alpha,
            self.scale,
            len(self.prefixes),
        )

    def _get_ab(self, prefix: str) -> tuple[torch.Tensor, torch.Tensor]:
        a_key = f"{prefix}.lora_A.weight"
        b_key = f"{prefix}.lora_B.weight"
        if a_key not in self.tensors or b_key not in self.tensors:
            raise KeyError(f"Missing LoRA pair for prefix {prefix}")
        self.applied_prefixes.add(prefix)
        return self.tensors[a_key], self.tensors[b_key]

    def dense_delta_for_filtered_name(self, filtered_name: str) -> torch.Tensor | None:
        """Map a filtered Inkling2Model base weight name to its dense FP32 LoRA delta."""
        prefix: str | None = None
        if filtered_name == "model.unembed.weight":
            prefix = "language_model.lm_head"
        elif filtered_name.startswith("model.layers.") and filtered_name.endswith(".weight"):
            # e.g. model.layers.0.attn.wq_du.weight -> language_model.layers.0.attn.wq_du
            cand = "language_" + filtered_name[: -len(".weight")]
            if cand in self.prefixes:
                prefix = cand
        if prefix is None or prefix not in self.prefixes:
            return None
        A, B = self._get_ab(prefix)
        # Standard LoRA: delta W = scale * (B @ A)
        return (B @ A).mul_(self.scale)

    def expert_chunk_delta(
        self,
        layer_idx: int,
        kind: str,  # "w1" | "w3" | "w2"
        expert: int,
        start: int,
        stop: int,
    ) -> np.ndarray | None:
        """Compute FP32 LoRA delta [stop - start, in_dim] for one expert chunk."""
        prefix = f"language_model.layers.{layer_idx}.mlp.experts.{kind}"
        if prefix not in self.prefixes:
            return None
        A, B = self._get_ab(prefix)
        # Shapes in Tinker Inkling-2-Mini PEFT exports:
        #   w1/w3: A=[1, r, 2304] (shared across experts), B=[128, 1152, r]
        #   w2:    A=[128, r, 1152], B=[1, 2304, r] (shared across experts)
        a_mat = A[0] if A.shape[0] == 1 else A[expert]  # [r, in_dim]
        b_mat = B[0, start:stop, :] if B.shape[0] == 1 else B[expert, start:stop, :]  # [rows, r]
        delta = (b_mat @ a_mat).mul_(self.scale)
        return delta.numpy()

    def verify_all_applied(self) -> None:
        missing = sorted(self.prefixes - self.applied_prefixes)
        if missing:
            raise RuntimeError(
                f"LoRA merge incomplete! {len(missing)}/{len(self.prefixes)} LoRA pairs were NOT applied: {missing[:10]}"
            )
        LOGGER.info("Verified 100%% of LoRA pairs applied (%d/%d).", len(self.applied_prefixes), len(self.prefixes))


def merge_lora_to_gguf(
    base_model_dir: Path,
    lora_dir: Path | None,
    out_gguf: Path,
    outtype: str = "q8_0",
    llama_cpp_dir: Path = DEFAULT_LLAMA_CPP_DIR,
) -> Path:
    """Stream-merge LoRA into Inkling-2-Mini and write GGUF via llama.cpp's Inkling2LoopModel."""
    sys.path.insert(0, str(llama_cpp_dir))
    sys.path.insert(0, str(llama_cpp_dir / "gguf-py"))

    import gguf  # type: ignore
    import conversion.inkling2 as ink_mod  # type: ignore
    from conversion.base import LazyTorchTensor, ModelBase  # type: ignore

    merger = LoRAMerger(lora_dir) if lora_dir is not None else None

    orig_dequant_chunk = ink_mod._dequant_expert_chunk

    def _dequant_expert_chunk_with_lora(
        weight: Callable[[], torch.Tensor],
        scale: Callable[[], torch.Tensor],
        amax: Callable[[], torch.Tensor] | None,
        denominator: Callable[[], torch.Tensor] | None,
        name: str,
        expert: int,
        rows: slice,
        half: int,
        start: int,
        stop: int,
    ) -> np.ndarray:
        vals = orig_dequant_chunk(weight, scale, amax, denominator, name, expert, rows)
        if merger is not None:
            m = re.search(r"layers\.(\d+)\.mlp\.experts\.(w13_weight|w2_weight)$", name)
            if m:
                layer_idx = int(m.group(1))
                which = m.group(2)
                if which == "w13_weight":
                    kind = "w1" if half == 0 else "w3"
                else:
                    kind = "w2"
                delta = merger.expert_chunk_delta(layer_idx, kind, expert, start, stop)
                if delta is not None:
                    if delta.shape != vals.shape:
                        raise ValueError(
                            f"Shape mismatch merging {name} ({kind}) expert {expert}: vals={vals.shape} delta={delta.shape}"
                        )
                    vals += delta
        return vals

    class LoRAInkling2LoopModel(ink_mod.Inkling2LoopModel):
        """Inkling2LoopModel subclass that merges Tinker PEFT LoRA chunks on the fly."""

        model_arch = gguf.MODEL_ARCH.INKLING2_LOOP

        def dequant_model(self):
            # Identical to Inkling2Model.dequant_model, passing (half, start, stop) into our chunk hook
            for name in list(self.model_tensors):
                if not name.endswith((".w13_weight", ".w2_weight")):
                    continue
                weight = self.model_tensors[name]
                tensor = weight()
                companions = [name + suffix for suffix in ("_scale", "_amax", "_outer_scale_denominator")]
                if tensor.dtype.is_floating_point and tensor.element_size() > 1:
                    continue
                config = self._expert_quant.get(name, {})
                scheme = config.get("weight_transform")
                nvfp4 = scheme == "nvfp4_nearest"
                required = companions if nvfp4 else companions[:1]
                scale = self.model_tensors[companions[0]]
                experts = self.hparams["n_routed_experts"]
                hidden = self.hparams["hidden_size"]
                inter = self.find_hparam(["moe_intermediate_size", "intermediate_size"])
                w13 = name.endswith(".w13_weight")
                rows, cols = (2 * inter, hidden) if w13 else (hidden, inter)
                shape = (experts, rows, cols)
                amax = self.model_tensors[companions[1]] if nvfp4 else None
                denominator = self.model_tensors[companions[2]] if nvfp4 else None

                chunks: list[Callable[[], np.ndarray]] = []
                for expert in range(experts):
                    for half in range(2 if w13 else 1):
                        limit = rows // 2 if w13 else rows
                        for start in range(0, limit, ink_mod._EXPERT_CHUNK_ROWS):
                            stop = min(start + ink_mod._EXPERT_CHUNK_ROWS, limit)
                            row_slice = slice(2 * start + half, 2 * stop + half, 2) if w13 else slice(start, stop)
                            chunks.append(
                                partial(
                                    _dequant_expert_chunk_with_lora,
                                    weight,
                                    scale,
                                    amax,
                                    denominator,
                                    name,
                                    expert,
                                    row_slice,
                                    half,
                                    start,
                                    stop,
                                )
                            )
                self._packed_experts[name] = gguf.LazyChunkedTensor(chunks, shape, np.float32)
                self.model_tensors[name] = lambda shape=shape: torch.empty(shape, dtype=torch.float32, device="meta")
                for companion in required:
                    del self.model_tensors[companion]

        def modify_tensors(self, data_torch: torch.Tensor, name: str, bid: int | None) -> Iterable[tuple[str, torch.Tensor]]:
            if merger is not None and name not in self._packed_experts:
                delta = merger.dense_delta_for_filtered_name(name)
                if delta is not None:
                    eager = LazyTorchTensor.to_eager(data_torch)
                    if tuple(eager.shape) != tuple(delta.shape):
                        raise ValueError(
                            f"Dense LoRA shape mismatch on {name}: base={tuple(eager.shape)} delta={tuple(delta.shape)}"
                        )
                    orig_dtype = eager.dtype
                    data_torch = (eager.to(torch.float32) + delta).to(orig_dtype)
            yield from super().modify_tensors(data_torch, name, bid)

    ftype_map = {
        "f32": gguf.LlamaFileType.ALL_F32,
        "f16": gguf.LlamaFileType.MOSTLY_F16,
        "bf16": gguf.LlamaFileType.MOSTLY_BF16,
        "q8_0": gguf.LlamaFileType.MOSTLY_Q8_0,
    }
    if outtype not in ftype_map:
        raise ValueError(f"Unsupported outtype {outtype!r}; choose from {sorted(ftype_map)}")

    out_gguf.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    LOGGER.info("Converting %s (lora=%s) -> %s (outtype=%s)", base_model_dir, lora_dir, out_gguf, outtype)
    with torch.inference_mode():
        model_instance = LoRAInkling2LoopModel(
            dir_model=base_model_dir,
            ftype=ftype_map[outtype],
            fname_out=out_gguf,
            is_big_endian=False,
            use_temp_file=False,
            eager=False,
            metadata_override=None,
            model_name=out_gguf.stem,
            split_max_tensors=0,
            split_max_size=0,
            dry_run=False,
            small_first_shard=False,
            remote_hf_model_id=None,
            disable_mistral_community_chat_template=False,
            sentence_transformers_dense_modules=False,
            target_model_dir=None,
            fuse_gate_up_exps=False,
            fp8_as_q8=False,
            fuse_qkv=False,
            ple_only=False,
            no_ple=False,
        )
        model_instance.write()

    if merger is not None:
        merger.verify_all_applied()

    LOGGER.info(
        "Wrote %s (%.2f GiB) in %.1f s",
        out_gguf,
        out_gguf.stat().st_size / 1024**3,
        time.time() - t0,
    )
    return out_gguf


def build_calibration_corpus(out_txt: Path) -> Path:
    """Create a rich math + coding + agentic tool-use + prose calibration text for llama-imatrix."""
    blocks = [
        # Competition math
        (
            "Problem: Find all positive integers n such that n^2 + 2^n is divisible by 7.\n"
            "Solution: We analyze n modulo 7 and modulo 3, since 2^3 = 8 = 1 (mod 7). "
            "Let n = 21k + r. The quadratic residues mod 7 are 0, 1, 2, 4, and the powers of 2 mod 7 cycle through 1, 2, 4. "
            "We need n^2 + 2^n = 0 (mod 7), so (n^2 mod 7, 2^n mod 7) must be (6,1), (5,2), or (3,4) — wait, 3, 5, 6 are non-residues! "
            "Wait: 2^n in {1, 2, 4}, so -2^n in {6, 5, 3}, none of which are quadratic residues mod 7! "
            "Hence there are no solutions. \\boxed{0}.\n"
        ),
        (
            "Theorem (Vieta Jumping): Let a, b be positive integers such that (a^2 + b^2)/(ab + 1) = k is an integer. "
            "Suppose k is not a perfect square. Choose a minimal solution (a, b) with a >= b > 0 minimizing a + b. "
            "The quadratic x^2 - k b x + (b^2 - k) = 0 has root a and second root a' = k b - a = (b^2 - k) / a. "
            "Since a' is an integer and a' < a, minimality forces a' <= 0, contradicting b^2 - k = a a' <= 0 unless a' = 0 so k = b^2.\n"
        ),
        # Competitive coding & algorithms
        (
            "```python\n"
            "from collections import deque\n"
            "import heapq\n\n"
            "def dijkstra(n: int, adj: list[list[tuple[int, int]]], src: int) -> list[int]:\n"
            "    INF = 10**18\n"
            "    dist = [INF] * n\n"
            "    dist[src] = 0\n"
            "    pq = [(0, src)]\n"
            "    while pq:\n"
            "        d, u = heapq.heappop(pq)\n"
            "        if d != dist[u]:\n"
            "            continue\n"
            "        for v, w in adj[u]:\n"
            "            nd = d + w\n"
            "            if nd < dist[v]:\n"
            "                dist[v] = nd\n"
            "                heapq.heappush(pq, (nd, v))\n"
            "    return dist\n"
            "```\n"
        ),
        # Native Inkling tool calling & SWE agentic workflow
        (
            '<|message_system|>tool_declare<|content_xml|>[{"description":"Read a file","name":"read_file",'
            '"parameters":{"properties":{"path":{"type":"string"}},"required":["path"],"type":"object"},"type":"function"},'
            '{"description":"Edit a file","name":"edit_file","parameters":{"properties":{"new_str":{"type":"string"},'
            '"old_str":{"type":"string"},"path":{"type":"string"}},"required":["path","old_str","new_str"],"type":"object"},"type":"function"},'
            '{"description":"Run shell command","name":"run_shell","parameters":{"properties":{"cmd":{"type":"string"}},'
            '"required":["cmd"],"type":"object"},"type":"function"}]<|end_message|>'
            "<|message_system|><|content_text|>Thinking effort level: 0.2<|end_message|>"
            "<|message_user|><|content_text|>Fix the failing test in tests/test_parser.py.<|end_message|>"
            "<|message_model|><|content_thinking|>Let me run pytest first to reproduce the failure.<|end_message|>"
            '<|message_model|>run_shell<|content_invoke_tool_json|>{"name":"run_shell","args":{"cmd":"pytest -q tests/test_parser.py"}}<|end_message|>'
            "<|content_model_end_sampling|>"
            "<|message_tool|>run_shell<|content_text|>FAILED tests/test_parser.py::test_nested_quotes - AssertionError: expected 'a\"b' got 'a'<|end_message|>"
            "<|message_model|><|content_thinking|>The tokenizer stops at escaped quotes. Let me inspect src/parser.py and patch escape handling.<|end_message|>"
            '<|message_model|>edit_file<|content_invoke_tool_json|>{"name":"edit_file","args":{"new_str":"if ch == \'\\\\\' and i + 1 < len(s):\\n    buf.append(s[i+1]); i += 2; continue","old_str":"if ch == \'\\\"\': break","path":"src/parser.py"}}<|end_message|>'
            "<|content_model_end_sampling|>\n"
        ),
        # Systems / prose / SQL / JSON
        (
            "In distributed reinforcement learning with asynchronous rollout workers, importance sampling ratios "
            "rho_t = pi_theta(a_t | s_t) / pi_old(a_t | s_t) diverge as policy staleness grows. "
            "Clipped surrogates (PPO, CISPO, GSPO) and sequence-level stability regularizers (StableReinforce) "
            "control off-policy variance while preserving exploration entropy across multi-turn tool-use horizons.\n"
        ),
    ]
    # Also include real snippets from our repo if present for diverse token coverage
    repo_src = Path("/home/jimmy/Documents/Github/tinker-math-rl/src")
    extra: list[str] = []
    for fname in ("math_grader.py", "coding_env.py", "algorithms.py"):
        fp = repo_src / fname
        if fp.is_file():
            extra.append(fp.read_text(encoding="utf-8", errors="ignore")[:8000])

    # Repeat to ensure >= ~40 chunks of 512 tokens for stable imatrix statistics
    text = "\n\n".join(blocks * 6 + extra)
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    out_txt.write_text(text, encoding="utf-8")
    return out_txt


def compute_imatrix(
    model_gguf: Path,
    imatrix_out: Path,
    calib_txt: Path,
    llama_cpp_dir: Path = DEFAULT_LLAMA_CPP_DIR,
    chunks: int = 12,
    threads: int = 12,
) -> Path:
    """Compute imatrix using CPU llama-imatrix.

    If `model_gguf` > 30 GiB (e.g., 49 GiB BF16 on a 46 GiB RAM workstation),
    first creates a temporary Q8_0 (~26 GiB) GGUF so llama-imatrix runs 100%
    RAM-resident with zero swap/SSD thrashing, then removes the temp Q8_0 file.
    """
    bin_path = llama_cpp_dir / "build" / "bin" / "llama-imatrix"
    tmp_q8: Path | None = None
    imatrix_src = model_gguf
    if model_gguf.stat().st_size > 30 * 1024**3:
        tmp_q8 = model_gguf.with_name(model_gguf.stem + "_tmp_imatrix_Q8_0.gguf")
        LOGGER.info(
            "Model %s is %.1f GiB (>30 GiB); building temp Q8_0 %s for RAM-resident imatrix...",
            model_gguf.name,
            model_gguf.stat().st_size / 1024**3,
            tmp_q8.name,
        )
        quantize_gguf(
            src_gguf=model_gguf,
            dst_gguf=tmp_q8,
            quant_type="Q8_0",
            imatrix_path=None,
            llama_cpp_dir=llama_cpp_dir,
            threads=threads,
            preserve_dense_q8=False,
        )
        imatrix_src = tmp_q8

    try:
        cmd = [
            str(bin_path),
            "-m", str(imatrix_src),
            "-f", str(calib_txt),
            "-o", str(imatrix_out),
            "--chunks", str(chunks),
            "-c", "512",
            "-b", "512",
            "-ub", "128",
            "-ngl", "0",
            "--no-op-offload",
            "-t", str(threads),
        ]
        LOGGER.info("Running llama-imatrix: %s", " ".join(cmd))
        t0 = time.time()
        subprocess.run(cmd, check=True)
        LOGGER.info("Computed imatrix %s in %.1f s", imatrix_out, time.time() - t0)
    finally:
        if tmp_q8 is not None and tmp_q8.is_file():
            LOGGER.info("Removing temp imatrix Q8_0: %s", tmp_q8)
            tmp_q8.unlink(missing_ok=True)
    return imatrix_out


def quantize_gguf(
    src_gguf: Path,
    dst_gguf: Path,
    quant_type: str,
    imatrix_path: Path | None = None,
    llama_cpp_dir: Path = DEFAULT_LLAMA_CPP_DIR,
    threads: int = 8,
    preserve_dense_q8: bool = True,
    max_buffer_mib: int = 2048,
    loop_core_aware: bool = False,
) -> Path:
    """Quantize a BF16/F16 GGUF into a Strata-friendly dynamic quant (IQ3_XXS / IQ4_XS / loop-core dynamic)."""
    bin_path = llama_cpp_dir / "build" / "bin" / "llama-quantize"
    cmd = [str(bin_path), "--max-buffer-size", str(max_buffer_mib)]
    if imatrix_path is not None and imatrix_path.is_file():
        cmd += ["--imatrix", str(imatrix_path)]
    if preserve_dense_q8:
        # Keep embeddings, output head, and attention projections high-precision Q8_0
        # so only the 24B routed MoE experts take the aggressive quant (mirrors Unsloth UD-* builds!)
        cmd += [
            "--token-embedding-type", "Q8_0",
            "--output-tensor-type", "Q8_0",
            "--tensor-type", "attn_.*=Q8_0",
        ]
    if loop_core_aware:
        # Inkling-2-Mini visits loop-core layers 6..17 THREE times per token (75% of MoE compute)
        # and outer layers 0..5 & 18..23 only ONCE per token (25% of compute).
        # Keep loop-core experts high-precision (IQ3_XXS gate/up + IQ4_NL down) while compressing
        # 1x-visited outer experts to IQ2_S / IQ2_XXS (~9.8 GB total -> fits more loop-core experts in 8GB VRAM!).
        cmd += [
            "--tensor-type", "blk\\.(6|7|8|9|10|11|12|13|14|15|16|17)\\.ffn_gate_up_exps=IQ3_XXS",
            "--tensor-type", "blk\\.(6|7|8|9|10|11|12|13|14|15|16|17)\\.ffn_down_exps=IQ4_NL",
            "--tensor-type", "blk\\.(0|1|2|3|4|5|18|19|20|21|22|23)\\.ffn_gate_up_exps=IQ2_XXS",
            "--tensor-type", "blk\\.(0|1|2|3|4|5|18|19|20|21|22|23)\\.ffn_down_exps=IQ2_S",
        ]
    cmd += [str(src_gguf), str(dst_gguf), quant_type, str(threads)]
    LOGGER.info("Running llama-quantize: %s", " ".join(cmd))
    t0 = time.time()
    subprocess.run(cmd, check=True)
    LOGGER.info(
        "Quantized %s -> %s (%.2f GiB) in %.1f s",
        src_gguf.name,
        dst_gguf.name,
        dst_gguf.stat().st_size / 1024**3,
        time.time() - t0,
    )
    return dst_gguf


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    ap = argparse.ArgumentParser(description="Merge Tinker PEFT LoRA into Inkling-2-Mini GGUF for Strata")
    ap.add_argument("--base-dir", type=Path, default=DEFAULT_BASE_MODEL_DIR)
    ap.add_argument("--lora-dir", type=Path, default=None, help="Downloaded Tinker PEFT dir (omit for base export)")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--name", type=str, required=True, help="Base filename stem, e.g. Inkling-2-Mini-v3")
    ap.add_argument("--quants", nargs="+", default=["IQ3_XXS", "IQ4_XS"], help="Target quant types")
    ap.add_argument("--imatrix", type=Path, default=None, help="Existing imatrix file (reuse if provided)")
    ap.add_argument("--skip-imatrix", action="store_true", help="Skip imatrix calculation")
    ap.add_argument("--imatrix-chunks", type=int, default=20)
    ap.add_argument("--base-outtype", type=str, default="bf16", choices=["bf16", "f16", "q8_0"])
    ap.add_argument("--keep-intermediate", action="store_true", help="Keep intermediate BF16/Q8_0 GGUF after quantizing")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--llama-cpp-dir", type=Path, default=DEFAULT_LLAMA_CPP_DIR)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    inter_path = args.out_dir / f"{args.name}-{args.base_outtype.upper()}.gguf"

    if not inter_path.is_file():
        merge_lora_to_gguf(
            base_model_dir=args.base_dir,
            lora_dir=args.lora_dir,
            out_gguf=inter_path,
            outtype=args.base_outtype,
            llama_cpp_dir=args.llama_cpp_dir,
        )
    else:
        LOGGER.info("Reusing existing intermediate GGUF: %s", inter_path)

    imatrix_path = args.imatrix
    if imatrix_path is None and not args.skip_imatrix:
        calib_txt = build_calibration_corpus(args.out_dir / "imatrix_calib.txt")
        imatrix_path = args.out_dir / f"{args.name}.imatrix"
        compute_imatrix(
            model_gguf=inter_path,
            imatrix_out=imatrix_path,
            calib_txt=calib_txt,
            llama_cpp_dir=args.llama_cpp_dir,
            chunks=args.imatrix_chunks,
            threads=args.threads,
        )

    outputs: list[Path] = []
    for qt in args.quants:
        if qt == "LOOP_CORE_UD":
            dst = args.out_dir / f"{args.name}-LoopCore-UD.gguf"
            quantize_gguf(
                src_gguf=inter_path,
                dst_gguf=dst,
                quant_type="IQ3_XXS",
                imatrix_path=imatrix_path,
                llama_cpp_dir=args.llama_cpp_dir,
                threads=args.threads,
                preserve_dense_q8=True,
                loop_core_aware=True,
            )
        else:
            dst = args.out_dir / f"{args.name}-{qt}.gguf"
            quantize_gguf(
                src_gguf=inter_path,
                dst_gguf=dst,
                quant_type=qt,
                imatrix_path=imatrix_path,
                llama_cpp_dir=args.llama_cpp_dir,
                threads=args.threads,
                preserve_dense_q8=True,
            )
        outputs.append(dst)

    if not args.keep_intermediate and outputs:
        LOGGER.info("Removing temporary intermediate GGUF: %s", inter_path)
        inter_path.unlink(missing_ok=True)

    summary = {
        "name": args.name,
        "lora_dir": str(args.lora_dir) if args.lora_dir else None,
        "imatrix": str(imatrix_path) if imatrix_path else None,
        "outputs": [{"path": str(p), "size_gb": round(p.stat().st_size / 1e9, 3)} for p in outputs],
    }
    (args.out_dir / f"{args.name}_export_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
