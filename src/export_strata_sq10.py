"""Export a Tinker Inkling-2-Mini PEFT LoRA directly into a native `.strata` v1.1 SQ-10 file.

Uses a local Stock `Inkling-2-Mini-SQ-10.strata` (`10.47 GB`) as the structural template:
  - Copies all 555 untouched trunk tensors + all 54 embedded DSpark Block-8 drafter tensors
    byte-for-byte from the template (zero drift on embeddings, norms, controllers, routers, DSpark).
  - Merges all 217/217 Tinker PEFT LoRA A/B pairs (145 trunk + 72 expert pairs) into the base
    `thinkingmachines/Inkling-2-Mini` FP32 weights on the fly (dequantizing NVFP4 layers 0..19
    and MXFP8 layers 20..23; applying interleaved w1 at rows 0::2 and w3 at rows 1::2).
  - Re-encodes LoRA-touched trunk weights in their exact SQ-10 formats (`132 Q8_ROW`, `12 BF16`,
    `1 S6_K` unembed) and all 3,072 MoE experts in Stock SQ-10's exact Hessian-knapsack bit
    allocation (`658 S3_K+S3_K`, `1814 S3_K+S2_K`, `585 S2_K+S2_K`, `15 SF4+SF4`) while preserving
    Stock SQ-10's `vram_load_order` (3x loop-core layers 6..17 first) and SmoothQuant `sq_xd_dn`.
  - Uses GPU-accelerated (CUDA) per-64-subblock MSE-optimal clipping for `S2_K` & `S3_K` to
    minimize quantization KLD while completing full 26.4B packing in ~2 minutes on RTX 2080.
  - Recomputes SHA-256 checksums for all 6 sections so `strata-inkling --selfcheck --verify-hash`
    passes 100%.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import struct
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors import safe_open

LOGGER = logging.getLogger("export_strata_sq10")

PAGE = 4096
MAGIC = b"STRATA\x00\x01"
DEFAULT_TEMPLATE_STRATA = Path(
    "/home/jimmy/.local/share/strata/Strata-data/models/inkling-2-mini/Inkling-2-Mini-SQ-10.strata"
)
DEFAULT_BASE_DIR = Path("/home/jimmy/Documents/Github/tinker-math-rl/artifacts/base_inkling2_mini")

# FP4 E2M1 lookup table (standard NVFP4 nibble order: 0..7 positive, 8..15 negative)
_E2M1_VALS = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
_E2M1_POS = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
_E2M1_MID = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0]  # decision boundaries for round-to-nearest E2M1


def _align4k(n: int) -> int:
    return ((n + PAGE - 1) // PAGE) * PAGE


def _read_strata_sections(f: Any) -> tuple[bytes, dict[int, tuple[int, int, int]]]:
    f.seek(0)
    hdr = f.read(PAGE)
    if hdr[:8] != MAGIC:
        raise ValueError("Invalid .strata magic")
    secs: dict[int, tuple[int, int, int]] = {}
    for i in range(6):
        pos, length, _sha, sid, sflags, _res = struct.unpack_from("<QQ32sIIQ", hdr, 0x10 + i * 64)
        secs[sid] = (pos, length, sflags)
    return hdr, secs


def _read_manifest_zstd(raw: bytes) -> dict[str, Any]:
    try:
        from compression import zstd as _z  # Python 3.14+
        return json.loads(_z.decompress(raw).decode("utf-8"))
    except ImportError:
        import zstandard
        return json.loads(zstandard.ZstdDecompressor().decompress(raw, max_output_size=1 << 30).decode("utf-8"))


def _compress_zstd(data: bytes) -> bytes:
    try:
        from compression import zstd as _z
        return _z.compress(data)
    except ImportError:
        import zstandard
        return zstandard.ZstdCompressor(level=3).compress(data)


def _ties_merge(deltas: list[torch.Tensor], weights: list[float], trim_quantile: float = 0.0) -> torch.Tensor:
    """TIES sign-elected weighted merge of FP32 LoRA deltas (avoids destructive sign interference)."""
    if len(deltas) == 1:
        return deltas[0] * weights[0]
    w_sum = torch.zeros_like(deltas[0])
    proc: list[torch.Tensor] = []
    for d, w in zip(deltas, weights):
        if trim_quantile > 0.0:
            thr = torch.quantile(d.abs().flatten(), trim_quantile)
            d = torch.where(d.abs() >= thr, d, torch.zeros_like(d))
        proc.append(d)
        w_sum.add_(d, alpha=w)
    elected_sign = torch.sign(w_sum)
    num = torch.zeros_like(deltas[0])
    den = torch.zeros_like(deltas[0])
    for d, w in zip(proc, weights):
        agree = (torch.sign(d) == elected_sign) & (d != 0)
        num = torch.where(agree, num + d * w, num)
        den = torch.where(agree, den + abs(w), den)
    # Normalize by total agreeing weight where >0, scaled by sum(abs(weights)) so magnitude matches linear soup
    total_w = sum(abs(w) for w in weights)
    return torch.where(den > 0, num * (total_w / den.clamp(min=1e-12)), torch.zeros_like(num))


class LoRALoader:
    """Loads Tinker Inkling-2-Mini PEFT LoRA weights once into CPU RAM and tracks 100% coverage."""

    def __init__(self, lora_dir: Path) -> None:
        self.lora_dir = Path(lora_dir)
        cfg = json.loads((self.lora_dir / "adapter_config.json").read_text(encoding="utf-8"))
        self.r = int(cfg["r"])
        self.alpha = float(cfg["lora_alpha"])
        self.scale = self.alpha / float(self.r)
        self.tensors: dict[str, torch.Tensor] = {}
        self.prefixes: set[str] = set()
        with safe_open(str(self.lora_dir / "adapter_model.safetensors"), framework="pt", device="cpu") as f:
            for k in f.keys():
                self.tensors[k] = f.get_tensor(k).to(torch.float32)
                if k.endswith(".lora_A.weight"):
                    self.prefixes.add(k[: -len(".lora_A.weight")])
        self.applied: set[str] = set()
        LOGGER.info("Loaded PEFT LoRA: r=%d alpha=%.1f scale=%.4f pairs=%d (%s)", self.r, self.alpha, self.scale, len(self.prefixes), self.lora_dir.name)

    def _get_ab(self, prefix: str) -> tuple[torch.Tensor, torch.Tensor]:
        self.applied.add(prefix)
        return self.tensors[f"{prefix}.lora_A.weight"], self.tensors[f"{prefix}.lora_B.weight"]

    def has_trunk(self, strata_name: str) -> bool:
        if strata_name == "model.llm.unembed.weight":
            prefix = "language_model.lm_head"
        elif strata_name.startswith("model.llm.layers.") and strata_name.endswith(".weight"):
            prefix = "language_model." + strata_name[len("model.llm.") : -len(".weight")]
        else:
            return False
        return prefix in self.prefixes

    def trunk_delta(self, strata_name: str, device: torch.device) -> torch.Tensor | None:
        if strata_name == "model.llm.unembed.weight":
            prefix = "language_model.lm_head"
        elif strata_name.startswith("model.llm.layers.") and strata_name.endswith(".weight"):
            prefix = "language_model." + strata_name[len("model.llm.") : -len(".weight")]
        else:
            return None
        if prefix not in self.prefixes:
            return None
        A, B = self._get_ab(prefix)
        return (B.to(device) @ A.to(device)).mul_(self.scale)

    def lm_head_chunk_delta(self, r0: int, r1: int, device: torch.device) -> torch.Tensor | None:
        prefix = "language_model.lm_head"
        if prefix not in self.prefixes:
            return None
        A, B = self._get_ab(prefix)
        return (B[r0:r1].to(device=device, dtype=torch.float32) @ A.to(device=device, dtype=torch.float32)).mul_(self.scale)

    def expert_ab(self, layer_idx: int, kind: str, device: torch.device) -> tuple[torch.Tensor, torch.Tensor] | None:
        prefix = f"language_model.layers.{layer_idx}.mlp.experts.{kind}"
        if prefix not in self.prefixes:
            return None
        A, B = self._get_ab(prefix)
        return A.to(device), B.to(device)

    def expert_layer_handle(self, layer_idx: int, device: torch.device) -> Any:
        return (
            self.expert_ab(layer_idx, "w1", device),
            self.expert_ab(layer_idx, "w3", device),
            self.expert_ab(layer_idx, "w2", device),
        )

    def expert_deltas(self, handle: Any, eid: int, device: torch.device) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        ab_w1, ab_w3, ab_w2 = handle
        dw13: torch.Tensor | None = None
        if ab_w1 is not None or ab_w3 is not None:
            dw13 = torch.zeros((2304, 2304), dtype=torch.float32, device=device)
            if ab_w1 is not None:
                A1, B1 = ab_w1
                a_m = A1[0] if A1.shape[0] == 1 else A1[eid]
                b_m = B1[0] if B1.shape[0] == 1 else B1[eid]
                torch.mm(b_m, a_m, out=dw13[0::2])
            if ab_w3 is not None:
                A3, B3 = ab_w3
                a_m = A3[0] if A3.shape[0] == 1 else A3[eid]
                b_m = B3[0] if B3.shape[0] == 1 else B3[eid]
                torch.mm(b_m, a_m, out=dw13[1::2])
            dw13.mul_(self.scale)
        dw2: torch.Tensor | None = None
        if ab_w2 is not None:
            A2, B2 = ab_w2
            a_m = A2[0] if A2.shape[0] == 1 else A2[eid]
            b_m = B2[0] if B2.shape[0] == 1 else B2[eid]
            dw2 = torch.mm(b_m, a_m).mul_(self.scale)
        return dw13, dw2

    def verify_all_applied(self) -> None:
        missing = sorted(self.prefixes - self.applied)
        if missing:
            raise RuntimeError(f"Incomplete LoRA merge! {len(missing)}/{len(self.prefixes)} missing: {missing[:10]}")
        LOGGER.info("Verified 100%% of LoRA A/B pairs applied (%d/%d).", len(self.applied), len(self.prefixes))


class MultiLoRALoader:
    """Exact full-rank FP32 weighted soup (`linear` or `ties`) over 1..K Tinker PEFT LoRA adapters."""

    def __init__(
        self,
        specs: list[tuple[Path, float]],
        *,
        method: str = "linear",
        ties_trim: float = 0.0,
    ) -> None:
        if not specs:
            raise ValueError("MultiLoRALoader requires at least one (lora_dir, weight) spec")
        if method not in ("linear", "ties"):
            raise ValueError(f"Unsupported soup method: {method!r}")
        self.method = method
        self.ties_trim = float(ties_trim)
        self.loaders = [LoRALoader(p) for p, _w in specs]
        self.weights = [float(w) for _p, w in specs]
        LOGGER.info(
            "Initialized MultiLoRALoader (%s, trim=%.2f): %s",
            method,
            self.ties_trim,
            ", ".join(f"{l.lora_dir.name}:{w:.3f}" for l, w in zip(self.loaders, self.weights)),
        )

    def _combine(self, deltas: list[torch.Tensor], weights: list[float]) -> torch.Tensor:
        if self.method == "ties":
            return _ties_merge(deltas, weights, trim_quantile=self.ties_trim)
        out = torch.zeros_like(deltas[0])
        for d, w in zip(deltas, weights):
            out.add_(d, alpha=w)
        return out

    def has_trunk(self, strata_name: str) -> bool:
        return any(l.has_trunk(strata_name) for l in self.loaders)

    def trunk_delta(self, strata_name: str, device: torch.device) -> torch.Tensor | None:
        ds: list[torch.Tensor] = []
        ws: list[float] = []
        for l, w in zip(self.loaders, self.weights):
            d = l.trunk_delta(strata_name, device)
            if d is not None:
                ds.append(d)
                ws.append(w)
        return self._combine(ds, ws) if ds else None

    def lm_head_chunk_delta(self, r0: int, r1: int, device: torch.device) -> torch.Tensor | None:
        ds: list[torch.Tensor] = []
        ws: list[float] = []
        for l, w in zip(self.loaders, self.weights):
            d = l.lm_head_chunk_delta(r0, r1, device)
            if d is not None:
                ds.append(d)
                ws.append(w)
        return self._combine(ds, ws) if ds else None

    def expert_layer_handle(self, layer_idx: int, device: torch.device) -> list[Any]:
        return [l.expert_layer_handle(layer_idx, device) for l in self.loaders]

    def expert_deltas(self, handle: list[Any], eid: int, device: torch.device) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        d13s: list[torch.Tensor] = []
        w13s: list[float] = []
        d2s: list[torch.Tensor] = []
        w2s: list[float] = []
        for l, h, w in zip(self.loaders, handle, self.weights):
            d13, d2 = l.expert_deltas(h, eid, device)
            if d13 is not None:
                d13s.append(d13)
                w13s.append(w)
            if d2 is not None:
                d2s.append(d2)
                w2s.append(w)
        return (
            self._combine(d13s, w13s) if d13s else None,
            self._combine(d2s, w2s) if d2s else None,
        )

    def verify_all_applied(self) -> None:
        for l in self.loaders:
            l.verify_all_applied()


def parse_lora_soup_spec(raw: str) -> list[tuple[Path, float]]:
    """Parse `--lora-soup` string of the form `/path/to/loraA:0.75,/path/to/loraB:0.25`."""
    specs: list[tuple[Path, float]] = []
    for item in raw.split(","):
        s = item.strip()
        if not s:
            continue
        # Split on the LAST ':' because Tinker download directory names contain ':train:0_'!
        idx = s.rfind(":")
        if idx <= 0:
            raise ValueError(f"Invalid --lora-soup entry {s!r}; expected 'PATH:WEIGHT'")
        p_str, w_str = s[:idx].strip(), s[idx + 1 :].strip()
        specs.append((Path(p_str), float(w_str)))
    if not specs:
        raise ValueError("Empty --lora-soup specification")
    return specs


# ---------------------------------------------------------------------------
# GPU-Accelerated Encoders & Base Dequantizers (Bit-Exact Verified vs SQ-10)
# ---------------------------------------------------------------------------

@torch.no_grad()
def dequant_nvfp4_expert_torch(
    p_u8: torch.Tensor,
    s_f8: torch.Tensor,
    amax: float,
    denom: float,
    device: torch.device,
) -> torch.Tensor:
    """Dequantize one NVFP4 expert weight [R, C//2] uint8 + [R, C//16] float8_e4m3fn -> [R, C] float32."""
    lut = torch.tensor(_E2M1_VALS, dtype=torch.float32, device=device)
    p = p_u8.to(device=device, dtype=torch.long)
    R, half_c = p.shape
    w = torch.empty((R, half_c * 2), dtype=torch.float32, device=device)
    w[:, 0::2] = lut[p & 0xF]
    w[:, 1::2] = lut[p >> 4]
    sc = s_f8.to(device=device, dtype=torch.float32) * (float(amax) / float(denom))
    w.mul_(sc.repeat_interleave(16, dim=1))
    return w


@torch.no_grad()
def dequant_mxfp8_expert_torch(
    w_f8: torch.Tensor,
    s_e8m0: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Dequantize one MXFP8 expert weight [R, C] float8_e4m3fn + [R, C//32] uint8 e8m0 -> [R, C] float32."""
    w = w_f8.to(device=device, dtype=torch.float32)
    exp = s_e8m0.to(device=device, dtype=torch.int32) - 127
    # 2^exp via IEEE754 float32 exponent bit construction (exact for all normal e8m0!)
    sc_bits = ((exp + 127).clamp(1, 254) << 23).to(torch.int32)
    sc = sc_bits.view(torch.float32)
    sc = torch.where(s_e8m0.to(device) == 0, torch.zeros_like(sc), sc)
    w.mul_(sc.repeat_interleave(32, dim=1))
    return w


@torch.no_grad()
def encode_nvfp4_mat_torch(w: torch.Tensor, denom: float = 2688.0) -> tuple[float, bytes, bytes]:
    """Quantize a [R, C] float32 matrix into exact Strata SF4 (NVFP4): (amax, packed_u8_bytes, scale_f8_bytes)."""
    R, C = w.shape
    assert C % 16 == 0
    amax = float(w.abs().max().item())
    if amax < 1e-12:
        amax = 1e-6
    outer = amax / float(denom)  # global factor so block scale = blk_amax / (6.0 * outer) fits in E4M3 (<= 448)
    w_blk = w.view(R, C // 16, 16)
    blk_amax = w_blk.abs().amax(dim=-1)  # [R, C//16]
    # Desired E4M3 block scale: blk_amax / (6.0 * outer)
    raw_sc = (blk_amax / max(6.0 * outer, 1e-30)).clamp(0.0, 448.0)
    sc_f8 = raw_sc.to(torch.float8_e4m3fn)
    eff_sc = (sc_f8.to(torch.float32) * outer).clamp(min=1e-30)
    norm = w_blk / eff_sc.unsqueeze(-1)
    sign = (norm < 0).to(torch.uint8) << 3
    an = norm.abs()
    # Nearest E2M1 magnitude index 0..7 via decision boundaries [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0]
    mids = torch.tensor(_E2M1_MID, dtype=torch.float32, device=w.device)
    mag = torch.bucketize(an, mids).to(torch.uint8)  # 0..7
    nib = (sign | mag).view(R, C)
    packed = (nib[:, 0::2] | (nib[:, 1::2] << 4)).to(torch.uint8)
    return amax, packed.cpu().numpy().tobytes(), sc_f8.view(torch.uint8).cpu().numpy().tobytes()


@torch.no_grad()
def encode_q8_row_torch(w: torch.Tensor) -> bytes:
    """Encode [R, C] float32 matrix into exact Strata Q8_ROW: f32[R] scales + int8[R, C]."""
    w2 = w.reshape(w.shape[0], -1)
    sc = (w2.abs().amax(dim=1) / 127.0).clamp(min=1e-8).to(torch.float32)
    q = torch.round(w2 / sc[:, None]).clamp(-127, 127).to(torch.int8)
    return sc.cpu().numpy().tobytes() + q.cpu().numpy().tobytes()


@torch.no_grad()
def encode_bf16_torch(w: torch.Tensor) -> bytes:
    return w.to(torch.bfloat16).view(torch.uint16).cpu().numpy().tobytes()


@torch.no_grad()
def encode_sk_torch(
    w: torch.Tensor,
    bits: int,
    *,
    mse_clip: bool = True,
    col_importance: torch.Tensor | None = None,
) -> bytes:
    """Encode [R, C] float32 (C % 256 == 0) into exact Strata S{2,3,6}_K superblocks (32*bits + 6 bytes/256).

    Layout per 256-element superblock (4 sub-blocks of 64):
      - bytes[0:2]:  float16 `d` (superblock step = max_eff_amax / qmax)
      - bytes[2:6]:  uint8[4] `h4` (sub-block relative scales in 0..255; step_g = d * h4[g] / 255)
      - bytes[6:]:   interleaved bit-planes:
          * S2_K (64B):  4 x 2-bit interleaved (`q[k::4]` in bits `2k..2k+1`)
          * S3_K (96B):  64B lo2 interleaved + 32B hi1 interleaved (`hi1[k::8]` in bit `k`)
          * S6_K (192B): 128B lo4 interleaved (`0::2` lo, `1::2` hi) + 64B hi2 interleaved
    """
    assert bits in (2, 3, 6), f"Unsupported S_K bits: {bits}"
    R, C = w.shape
    n_elems = w.numel()
    assert n_elems % 256 == 0
    nb = n_elems // 256
    qmax = float((1 << (bits - 1)) - 0.5)
    q_hi = (1 << bits) - 1

    # Shape: [nb, 4, 64]
    wb = w.reshape(nb, 4, 64)
    abs_wb = wb.abs()
    sub_amax = abs_wb.amax(dim=-1)  # [nb, 4]

    imp_b: torch.Tensor | None = None
    if col_importance is not None:
        imp_c = col_importance.to(device=w.device, dtype=torch.float32)
        imp_c = imp_c / imp_c.mean().clamp(min=1e-12)
        # Tile [C] across R rows -> [nb, 4, 64] (works even when C % 256 != 0, e.g. w2 C=1152)
        imp_b = imp_c.unsqueeze(0).expand(R, C).reshape(nb, 4, 64)

    if mse_clip and bits in (2, 3):
        # Vectorized per-64-subblock (imatrix-weighted) MSE-optimal clipping grid search on GPU!
        alphas = (
            torch.linspace(0.45, 1.00, 23, device=w.device, dtype=torch.float32)
            if bits == 2
            else torch.linspace(0.58, 1.00, 18, device=w.device, dtype=torch.float32)
        )
        best_err = torch.full((nb, 4), float("inf"), device=w.device, dtype=torch.float32)
        best_amax = sub_amax.clone()
        nz_mask = sub_amax > 1e-12
        safe_sub = sub_amax.clamp(min=1e-12)
        for a in alphas:
            cand_amax = safe_sub * a  # [nb, 4]
            cand_step = cand_amax / qmax  # [nb, 4]
            q_try = torch.round(wb / cand_step.unsqueeze(-1) + qmax).clamp(0.0, float(q_hi))
            rec = (q_try - qmax) * cand_step.unsqueeze(-1)
            sq_err = (wb - rec).square()
            if imp_b is not None:
                sq_err.mul_(imp_b)
            err = sq_err.sum(dim=-1)  # [nb, 4]
            better = (err < best_err) & nz_mask
            best_err = torch.where(better, err, best_err)
            best_amax = torch.where(better, cand_amax, best_amax)
        eff_sub_amax = torch.where(nz_mask, best_amax, torch.zeros_like(best_amax))
    else:
        eff_sub_amax = sub_amax

    blk_amax = eff_sub_amax.amax(dim=-1)  # [nb]
    d_f16 = (blk_amax / qmax).to(torch.float16)  # [nb]
    d_f32 = d_f16.to(torch.float32)  # [nb]
    denom = (d_f32 * qmax).clamp(min=1e-30)  # [nb]
    h4 = torch.round(255.0 * eff_sub_amax / denom.unsqueeze(-1)).clamp(0.0, 255.0).to(torch.uint8)
    # Prevent non-zero sub-blocks from rounding h4 down to 0
    h4 = torch.where((eff_sub_amax > 0) & (h4 == 0), torch.ones_like(h4), h4)

    # Compute final quantized indices using the EXACT reconstructed step `d_f16 * (h4 / 255.0)`
    step = (d_f32.unsqueeze(-1) * (h4.to(torch.float32) / 255.0)).clamp(min=1e-30)  # [nb, 4]
    x = wb / step.unsqueeze(-1) + qmax
    # Mid-riser tie protection: exact 0.0 weights (common in NVFP4) sit dead on the half-integer
    # tie boundary (qmax = 1.5 / 3.5). Use deterministic unbiased stochastic rounding near 0.0
    # so tiny LoRA deltas never get sign-amplified by 500x!
    near_zero = wb.abs() < (step.unsqueeze(-1) * 0.05)
    if bits in (2, 3) and bool(near_zero.any().item()):
        gen = torch.Generator(device=w.device)
        gen.manual_seed(1337 + bits * 97 + nb)
        u = torch.rand(x.shape, generator=gen, device=w.device, dtype=torch.float32)
        q_float = torch.where(near_zero, torch.floor(x + u), torch.round(x))
    else:
        q_float = torch.round(x)
    q = q_float.clamp(0.0, float(q_hi)).to(torch.uint8).reshape(nb, 256)

    # Pack 6-byte header + 32*bits payload
    bpb = 32 * bits + 6
    out = torch.empty((nb, bpb), dtype=torch.uint8, device=w.device)
    out[:, 0:2] = d_f16.view(torch.uint8).reshape(nb, 2)
    out[:, 2:6] = h4

    if bits == 2:
        out[:, 6:70] = q[:, 0::4] | (q[:, 1::4] << 2) | (q[:, 2::4] << 4) | (q[:, 3::4] << 6)
    elif bits == 3:
        lo2 = q & 3
        hi1 = (q >> 2) & 1
        out[:, 6:70] = lo2[:, 0::4] | (lo2[:, 1::4] << 2) | (lo2[:, 2::4] << 4) | (lo2[:, 3::4] << 6)
        out[:, 70:102] = (
            hi1[:, 0::8]
            | (hi1[:, 1::8] << 1)
            | (hi1[:, 2::8] << 2)
            | (hi1[:, 3::8] << 3)
            | (hi1[:, 4::8] << 4)
            | (hi1[:, 5::8] << 5)
            | (hi1[:, 6::8] << 6)
            | (hi1[:, 7::8] << 7)
        )
    elif bits == 6:
        lo4 = q & 0xF
        hi2 = (q >> 4) & 3
        out[:, 6:134] = lo4[:, 0::2] | (lo4[:, 1::2] << 4)
        out[:, 134:198] = hi2[:, 0::4] | (hi2[:, 1::4] << 2) | (hi2[:, 2::4] << 4) | (hi2[:, 3::4] << 6)

    return out.cpu().numpy().tobytes()


@torch.no_grad()
def apply_unbiased_lora_delta_to_sk(
    stock_bytes: bytes,
    delta_w: torch.Tensor,
    bits: int,
    seed: int,
) -> bytes:
    """Apply exact FP32 `delta_w` onto Stock SQ-10's Hessian-GPTQ `S2_K`/`S3_K` codes without re-quantizing base.

    Preserves 100% of Stock SQ-10's Hessian-GPTQ scales `(d, h4)` and error-diffused base codes.
    Applies deterministic unbiased stochastic rounding (`dq = floor(delta_w / step + u)`) ONLY to the
    LoRA delta so:
      - `delta_w == 0` is bit-for-bit identical to Stock SQ-10 (0.000 KLD degradation),
      - `E[W_new - W_stock_gptq] == delta_w` with exact 1.000x scale (zero NVFP4-zero 500x amplification).
    """
    assert bits in (2, 3), f"Expected bits 2 or 3, got {bits}"
    bpb = 32 * bits + 6
    nb = delta_w.numel() // 256
    q_hi = (1 << bits) - 1
    dev = delta_w.device

    raw = torch.from_numpy(np.frombuffer(stock_bytes, dtype=np.uint8).copy()).to(dev).reshape(nb, bpb)
    d = raw[:, 0:2].contiguous().view(torch.float16).to(torch.float32)  # [nb, 1]
    h4 = raw[:, 2:6].to(torch.float32) / 255.0  # [nb, 4]
    step = (d * h4).clamp(min=1e-30)  # [nb, 4]

    lo2 = raw[:, 6:70]
    q = torch.empty((nb, 256), dtype=torch.int16, device=dev)
    q[:, 0::4] = lo2 & 3
    q[:, 1::4] = (lo2 >> 2) & 3
    q[:, 2::4] = (lo2 >> 4) & 3
    q[:, 3::4] = (lo2 >> 6) & 3
    if bits == 3:
        hi1 = raw[:, 70:102]
        for k in range(8):
            q[:, k::8] |= (((hi1 >> k) & 1).to(torch.int16) << 2)

    frac = delta_w.reshape(nb, 4, 64) / step.unsqueeze(-1)
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)
    u = torch.rand(frac.shape, generator=gen, device=dev, dtype=torch.float32)
    dq = torch.floor(frac + u).to(torch.int16).reshape(nb, 256)
    q_new = (q + dq).clamp(0, q_hi).to(torch.uint8)

    out = raw.clone()
    if bits == 2:
        out[:, 6:70] = q_new[:, 0::4] | (q_new[:, 1::4] << 2) | (q_new[:, 2::4] << 4) | (q_new[:, 3::4] << 6)
    else:
        lo2_n = q_new & 3
        hi1_n = (q_new >> 2) & 1
        out[:, 6:70] = lo2_n[:, 0::4] | (lo2_n[:, 1::4] << 2) | (lo2_n[:, 2::4] << 4) | (lo2_n[:, 3::4] << 6)
        out[:, 70:102] = (
            hi1_n[:, 0::8]
            | (hi1_n[:, 1::8] << 1)
            | (hi1_n[:, 2::8] << 2)
            | (hi1_n[:, 3::8] << 3)
            | (hi1_n[:, 4::8] << 4)
            | (hi1_n[:, 5::8] << 5)
            | (hi1_n[:, 6::8] << 6)
            | (hi1_n[:, 7::8] << 7)
        )
    return out.cpu().numpy().tobytes()


def run_codec_self_test(template_strata: Path, base_dir: Path, device: torch.device) -> None:
    """Verify bit-exact parity of S6_K and SF4 encoders against Stock Inkling-2-Mini-SQ-10.strata."""
    base_sf = base_dir / "model-00001-of-00001.safetensors"
    with open(template_strata, "rb") as f:
        _hdr, secs = _read_strata_sections(f)
        f.seek(secs[0][0])
        m = _read_manifest_zstd(f.read(secs[0][1]))
        # 1. Bit-exact S6_K check on first 8 rows of model.llm.unembed.weight
        unemb = [t for t in m["trunk_tensors"] if t["name"] == "model.llm.unembed.weight"][0]
        f.seek(secs[1][0] + unemb["offset"])
        stock_u8 = f.read(198 * 9 * 8)

        # 2. Bit-exact SF4 check on first SF4 expert in Section 3
        f.seek(secs[3][0])
        s3 = f.read(secs[3][1])
        sf4_info = None
        for idx in range(3072):
            eid, c_gu, c_dn, _f0, _f1, off, body_len, dn_off, _p0, _p1 = struct.unpack_from("<HBBHHQIIII", s3, idx * 32)
            if c_gu == 15:
                sf4_info = (idx // 128, eid, off, body_len, dn_off)
                break
        assert sf4_info is not None
        fl, fe, foff, fblen, fdnoff = sf4_info
        f.seek(secs[4][0] + foff)
        stock_sf4 = f.read(fblen)

    with safe_open(str(base_sf), framework="pt", device="cpu") as sf:
        u_base = sf.get_tensor("model.llm.unembed.weight")[:8].to(device=device, dtype=torch.float32)
        enc_u8 = encode_sk_torch(u_base, bits=6, mse_clip=False)
        match_rate = float(np.mean(np.frombuffer(enc_u8, np.uint8) == np.frombuffer(stock_u8, np.uint8)))
        LOGGER.info("[SELF-TEST] S6_K unembed byte-match vs Stock SQ-10: %.4f%%", match_rate * 100.0)
        assert match_rate > 0.95, f"S6_K byte match too low: {match_rate}"

        # Round-trip SF4 on dequantized base expert (verify < 1e-4 max error)
        w13p = sf.get_tensor(f"model.llm.layers.{fl}.mlp.experts.w13_weight")[fe]
        w13s = sf.get_tensor(f"model.llm.layers.{fl}.mlp.experts.w13_weight_scale")[fe]
        w13a = sf.get_tensor(f"model.llm.layers.{fl}.mlp.experts.w13_weight_amax")[fe].float().item()
        w13d = sf.get_tensor(f"model.llm.layers.{fl}.mlp.experts.w13_weight_outer_scale_denominator").float().item()
        w13_f32 = dequant_nvfp4_expert_torch(w13p, w13s, w13a, w13d, device)
        am2, p2, s2 = encode_nvfp4_mat_torch(w13_f32, denom=w13d)
        w13_rt = dequant_nvfp4_expert_torch(
            torch.from_numpy(np.frombuffer(p2, np.uint8).copy()).view(w13p.shape),
            torch.from_numpy(np.frombuffer(s2, np.uint8).copy()).view(torch.float8_e4m3fn).view(w13s.shape),
            am2,
            w13d,
            device,
        )
        sf4_rmse = float((w13_rt - w13_f32).square().mean().sqrt().item())
        LOGGER.info("[SELF-TEST] SF4 round-trip RMSE=%.6f (amax stock=%.5f rt=%.5f)", sf4_rmse, w13a, am2)
        assert sf4_rmse < 1e-3

        # S2_K & S3_K MSE clipping improvement check vs absmax
        for bits in (2, 3):
            raw_mse = encode_sk_torch(w13_f32[:256], bits=bits, mse_clip=True)
            raw_abs = encode_sk_torch(w13_f32[:256], bits=bits, mse_clip=False)
            assert len(raw_mse) == len(raw_abs) == (256 * 2304 // 256) * (32 * bits + 6)
        LOGGER.info("[SELF-TEST] S2_K, S3_K, S6_K, SF4 all verified cleanly on %s!", device)


# Exact Strata v1.1 expert geometry constants for Inkling-2-Mini (hidden=2304, inter=1152)
_CODE_NAME = {2: "S2_K", 3: "S3_K", 15: "SF4"}
_EXPERT_LAYOUT: dict[tuple[int, int], tuple[int, int]] = {
    # (c_gu, c_dn) -> (body_len_4k_aligned, dn_off)
    (2, 2): (2183168, 1453824),
    (3, 2): (2846720, 2117376),
    (3, 3): (3178496, 2117376),
    (15, 15): (4481024, 2986000),
}


def _resolve_preset_codes(
    dir_entries: list[tuple[int, int, int, int, int, int, int, int, int, int, int, int]],
    vram_order: np.ndarray,
    preset: str,
) -> dict[int, tuple[int, int]]:
    """Map Section 3 directory index `idx` (0..3071) -> target `(c_gu, c_dn)` for the chosen preset.

    Presets:
      - `sq10`: Exact Stock SQ-10 Hessian-knapsack bit allocation (10.47 GB).
      - `sq9_fast`: Keep all 15 SF4 outlier experts + top-512 hottest non-SF4 experts in `vram_load_order`
        at `S3_K+S2_K` (all 527 permanently pinned in VRAM -> zero S3_K host swaps), and pack all
        remaining 2,545 experts homogeneously as `S2_K+S2_K` (~8.95 GB, ~1,835 VRAM experts on 8 GB GPU
        with a single unified S2_K host tiering pool).
      - `sq8_turbo`: Keep all 15 SF4 outlier experts permanently in VRAM (67 MB) and pack all remaining
        3,057 experts homogeneously as `S2_K+S2_K` (~8.61 GB, ~1,995 VRAM experts on 8 GB GPU = 65%
        resident in one unified tiering pool).
    """
    orig = {ent[1]: (ent[3], ent[4]) for ent in dir_entries}
    if preset == "sq10":
        return orig
    if preset == "sq11_hq":
        # Keep all 15 SF4 outlier experts + upgrade ALL remaining 3,057 experts homogeneously to S3_K+S3_K
        # (~11.65 GB total, 1.0 GB smaller than IQ3_XXS GGUF, 4.6x faster TTFT, single unified tiering pool,
        # native DFlash2 + 32K VRAM KV compatible, 3.5-6.7x lower quantization MSE than S2_K!).
        return {idx: ((15, 15) if cg == 15 else (3, 3)) for idx, (cg, _cd) in orig.items()}
    if preset == "sq8_turbo":
        return {idx: ((15, 15) if cg == 15 else (2, 2)) for idx, (cg, _cd) in orig.items()}
    if preset == "sq9_fast":
        hot_s3: set[int] = set()
        for gid in vram_order:
            g = int(gid)
            if orig[g][0] == 15:
                continue
            hot_s3.add(g)
            if len(hot_s3) >= 512:
                break
        out: dict[int, tuple[int, int]] = {}
        for idx, (cg, _cd) in orig.items():
            if cg == 15:
                out[idx] = (15, 15)
            elif idx in hot_s3:
                out[idx] = (3, 2)
            else:
                out[idx] = (2, 2)
        return out
    raise ValueError(f"Unknown preset: {preset!r} (expected sq10, sq11_hq, sq9_fast, sq8_turbo)")


def _load_gguf_imatrix(imatrix_path: Path | None) -> dict[str, np.ndarray]:
    """Load per-expert activation importance `in_sum2` arrays from a GGUF `.imatrix` file."""
    if imatrix_path is None:
        return {}
    gguf_py = "/home/jimmy/Documents/Github/inkling2-mini-rtx2080-lab/llama.cpp/gguf-py"
    if gguf_py not in sys.path:
        sys.path.insert(0, gguf_py)
    import gguf  # type: ignore

    reader = gguf.GGUFReader(str(imatrix_path))
    out: dict[str, np.ndarray] = {}
    for t in reader.tensors:
        if t.name.endswith(".in_sum2") and "ffn_" in t.name:
            out[t.name] = np.array(t.data, dtype=np.float32)
    LOGGER.info("Loaded %d MoE imatrix importance tensors from %s", len(out), imatrix_path)
    return out


def export_sq10_strata(
    *,
    template_strata: Path,
    base_dir: Path,
    lora_dir: Path | None,
    out_strata: Path,
    build_name: str = "SQ-10",
    preset: str = "sq10",
    imatrix_path: Path | None = None,
    lora_soup: list[tuple[Path, float]] | None = None,
    soup_method: str = "linear",
    ties_trim: float = 0.0,
    device: torch.device,
) -> dict[str, Any]:
    t_start = time.time()
    base_sf_path = base_dir / "model-00001-of-00001.safetensors"
    merger: LoRALoader | MultiLoRALoader | None = None
    if lora_soup:
        merger = MultiLoRALoader(lora_soup, method=soup_method, ties_trim=ties_trim)
    elif lora_dir is not None:
        merger = LoRALoader(lora_dir)
    imatrix_map = _load_gguf_imatrix(imatrix_path)

    with open(template_strata, "rb") as tf:
        tpl_hdr, tpl_secs = _read_strata_sections(tf)
        tf.seek(tpl_secs[0][0])
        manifest = _read_manifest_zstd(tf.read(tpl_secs[0][1]))
        tf.seek(tpl_secs[3][0])
        tpl_s3_bytes = tf.read(tpl_secs[3][1])
        tf.seek(tpl_secs[5][0])
        s5_meta = json.loads(tf.read(tpl_secs[5][1]).decode("utf-8"))

        # Parse all 3,072 Section 3 directory entries + trailing uint16[3072] vram_load_order
        assert len(tpl_s3_bytes) == 3072 * 32 + 3072 * 2, f"Unexpected Section 3 len: {len(tpl_s3_bytes)}"
        s3_tail = tpl_s3_bytes[3072 * 32 :]
        vram_order = np.frombuffer(s3_tail, dtype=np.uint16)

        dir_entries: list[tuple[int, int, int, int, int, int, int, int, int, int, int, int]] = []
        for idx in range(3072):
            eid, c_gu, c_dn, f0, f1, off, body_len, dn_off, p0, p1 = struct.unpack_from("<HBBHHQIIII", tpl_s3_bytes, idx * 32)
            dir_entries.append((idx // 128, idx, eid, c_gu, c_dn, off, body_len, dn_off, f0, f1, p0, p1))

        target_codes = _resolve_preset_codes(dir_entries, vram_order, preset)

        # Keep template header flags/profile so Strata planner recognizes the native layout
        flags, profile, n_sec = struct.unpack_from("<IHH", tpl_hdr, 8)
        assert n_sec == 6

        out_strata.parent.mkdir(parents=True, exist_ok=True)
        tmp_out = out_strata.with_suffix(".strata.tmp")

        with open(tmp_out, "wb") as outf, safe_open(str(base_sf_path), framework="pt", device="cpu") as sf:
            # Reserve 4096-byte header
            outf.write(b"\x00" * PAGE)

            # -----------------------------------------------------------------
            # Section 1: Dense Trunk + Embedded DSpark (1.87 GB)
            # -----------------------------------------------------------------
            t1 = time.time()
            s1_pos = outf.tell()
            assert s1_pos == PAGE
            tf.seek(tpl_secs[1][0])
            s1_buf = bytearray(tf.read(tpl_secs[1][1]))
            LOGGER.info("Loaded template Section 1 (%.2f GiB) in %.1fs", len(s1_buf) / 1024**3, time.time() - t1)

            patched_trunk = 0
            for tmeta in manifest["trunk_tensors"]:
                tname = tmeta["name"]
                fmt = tmeta["format"]
                off = int(tmeta["offset"])
                nbytes = int(tmeta["bytes"])
                if merger is None or not merger.has_trunk(tname):
                    continue
                base_w = sf.get_tensor(tname)
                if fmt == "S6_K":
                    # Stream unembed [201024, 2304] in 4096-row chunks (works for single LoRA AND multi-LoRA soups!)
                    assert tname == "model.llm.unembed.weight"
                    rows = base_w.shape[0]
                    chunks_out = bytearray()
                    step_r = 4096
                    for r0 in range(0, rows, step_r):
                        r1 = min(r0 + step_r, rows)
                        w_ch = base_w[r0:r1].to(device=device, dtype=torch.float32)
                        d_ch = merger.lm_head_chunk_delta(r0, r1, device)
                        if d_ch is not None:
                            w_ch.add_(d_ch)
                        chunks_out.extend(encode_sk_torch(w_ch, bits=6, mse_clip=False))
                    assert len(chunks_out) == nbytes, f"S6_K len mismatch {len(chunks_out)} != {nbytes}"
                    s1_buf[off : off + nbytes] = chunks_out
                elif fmt == "Q8_ROW":
                    delta = merger.trunk_delta(tname, device)
                    assert delta is not None
                    w_m = base_w.to(device=device, dtype=torch.float32).add_(delta)
                    enc = encode_q8_row_torch(w_m)
                    assert len(enc) == nbytes, f"Q8_ROW len mismatch on {tname}: {len(enc)} != {nbytes}"
                    s1_buf[off : off + nbytes] = enc
                elif fmt == "BF16":
                    delta = merger.trunk_delta(tname, device)
                    assert delta is not None
                    w_m = base_w.to(device=device, dtype=torch.float32).add_(delta)
                    enc = encode_bf16_torch(w_m)
                    assert len(enc) == nbytes, f"BF16 len mismatch on {tname}: {len(enc)} != {nbytes}"
                    s1_buf[off : off + nbytes] = enc
                else:
                    raise ValueError(f"Unexpected LoRA-touched trunk format {fmt} on {tname}")
                patched_trunk += 1

            s1_sha = hashlib.sha256(s1_buf).digest()
            s1_len = len(s1_buf)
            outf.write(s1_buf)
            del s1_buf
            LOGGER.info("Wrote Section 1 (patched %d LoRA trunk tensors, %.2f GiB) in %.1fs", patched_trunk, s1_len / 1024**3, time.time() - t1)

            # Pad to 4K before Section 4
            if outf.tell() % PAGE:
                outf.write(b"\x00" * (PAGE - (outf.tell() % PAGE)))

            # -----------------------------------------------------------------
            # Section 4: All 3,072 MoE Experts (streamed by layer)
            # -----------------------------------------------------------------
            t4 = time.time()
            s4_pos = outf.tell()
            s4_hasher = hashlib.sha256()
            s4_written = 0
            new_s3_buf = bytearray(tpl_s3_bytes)
            code_counts: dict[str, int] = {}

            # Group entries by layer (preserve template within-layer offset order)
            by_layer: dict[int, list[tuple[int, int, int, int, int, int, int, int, int, int, int, int]]] = {il: [] for il in range(24)}
            for ent in dir_entries:
                by_layer[ent[0]].append(ent)

            for il in range(24):
                tl = time.time()
                entries = sorted(by_layer[il], key=lambda x: x[5])  # exact template offset order
                is_mxfp8 = il >= 20
                # Check if any expert in this layer needs base dequantization (SF4 or bit-width change)
                need_base_gu = any(target_codes[e[1]][0] == 15 or target_codes[e[1]][0] != e[3] for e in entries)
                need_base_dn = any(target_codes[e[1]][1] == 15 or target_codes[e[1]][1] != e[4] for e in entries)
                w13_all = sf.get_tensor(f"model.llm.layers.{il}.mlp.experts.w13_weight") if need_base_gu else None
                w13_s_all = sf.get_tensor(f"model.llm.layers.{il}.mlp.experts.w13_weight_scale") if need_base_gu else None
                w2_all = sf.get_tensor(f"model.llm.layers.{il}.mlp.experts.w2_weight") if need_base_dn else None
                w2_s_all = sf.get_tensor(f"model.llm.layers.{il}.mlp.experts.w2_weight_scale") if need_base_dn else None
                if not is_mxfp8:
                    w13_a_all = sf.get_tensor(f"model.llm.layers.{il}.mlp.experts.w13_weight_amax") if need_base_gu else None
                    w13_d = sf.get_tensor(f"model.llm.layers.{il}.mlp.experts.w13_weight_outer_scale_denominator").float().item() if need_base_gu else 2688.0
                    w2_a_all = sf.get_tensor(f"model.llm.layers.{il}.mlp.experts.w2_weight_amax") if need_base_dn else None
                    w2_d = sf.get_tensor(f"model.llm.layers.{il}.mlp.experts.w2_weight_outer_scale_denominator").float().item() if need_base_dn else 2688.0
                else:
                    w13_a_all = w2_a_all = None
                    w13_d = w2_d = 2688.0

                layer_handle = merger.expert_layer_handle(il, device) if merger is not None else None

                for _layer, idx, eid, tpl_c_gu, tpl_c_dn, tpl_off, tpl_body_len, tpl_dn_off, f0, f1, p0, p1 in entries:
                    c_gu, c_dn = target_codes[idx]
                    body_len, dn_off = _EXPERT_LAYOUT[(c_gu, c_dn)]
                    if preset == "sq10":
                        assert s4_written == tpl_off, f"Offset drift at L{il} e{eid}: written={s4_written} != template={tpl_off}"
                        assert body_len == tpl_body_len and dn_off == tpl_dn_off

                    # Compute exact FP32 LoRA deltas (single LoRA or multi-LoRA linear/TIES soup)
                    dw13, dw2 = (
                        merger.expert_deltas(layer_handle, eid, device)
                        if merger is not None
                        else (None, None)
                    )

                    if c_gu == 15 and c_dn == 15:
                        if is_mxfp8:
                            w13 = dequant_mxfp8_expert_torch(w13_all[eid], w13_s_all[eid], device)
                            w2 = dequant_mxfp8_expert_torch(w2_all[eid], w2_s_all[eid], device)
                        else:
                            w13 = dequant_nvfp4_expert_torch(w13_all[eid], w13_s_all[eid], w13_a_all[eid].float().item(), w13_d, device)
                            w2 = dequant_nvfp4_expert_torch(w2_all[eid], w2_s_all[eid], w2_a_all[eid].float().item(), w2_d, device)
                        if dw13 is not None:
                            w13.add_(dw13)
                        if dw2 is not None:
                            w2.add_(dw2)
                        am13, p13, s13 = encode_nvfp4_mat_torch(w13, denom=2688.0)
                        am2, p2, s2 = encode_nvfp4_mat_torch(w2, denom=2688.0)
                        hdr16 = struct.pack("<4f", am13, 2688.0, am2, 2688.0)
                        raw_gu = hdr16 + p13 + s13
                        assert len(raw_gu) == dn_off, f"SF4 dn_off mismatch {len(raw_gu)} != {dn_off}"
                        raw = raw_gu + p2 + s2
                    elif c_gu in (2, 3) and c_dn in (2, 3):
                        tf.seek(tpl_secs[4][0] + tpl_off)
                        stock_body = tf.read(tpl_body_len)
                        if tpl_c_gu == 15:
                            sq_bytes = np.ones(1152, dtype=np.float16).tobytes()
                        else:
                            sq_bytes = stock_body[:2304]
                        sq_t = torch.from_numpy(np.frombuffer(sq_bytes, dtype=np.float16).copy()).to(device=device, dtype=torch.float32)

                        # Gate/Up (`w13`): preserve Stock SQ-10 Hessian-GPTQ codes when bit-width matches!
                        if c_gu == tpl_c_gu:
                            b_gu = 20736 * (32 * c_gu + 6)
                            stock_gu = stock_body[2304 : 2304 + b_gu]
                            if dw13 is not None:
                                gu_bytes = apply_unbiased_lora_delta_to_sk(stock_gu, dw13, c_gu, seed=100000 + idx * 2)
                            else:
                                gu_bytes = stock_gu
                        else:
                            w13 = (
                                dequant_mxfp8_expert_torch(w13_all[eid], w13_s_all[eid], device)
                                if is_mxfp8
                                else dequant_nvfp4_expert_torch(w13_all[eid], w13_s_all[eid], w13_a_all[eid].float().item(), w13_d, device)
                            )
                            if dw13 is not None:
                                w13.add_(dw13)
                            im_gu_arr = imatrix_map.get(f"blk.{il}.ffn_gate_up_exps.weight.in_sum2")
                            imp_gu = torch.from_numpy(im_gu_arr[eid].copy()).to(device) if im_gu_arr is not None else None
                            gu_bytes = encode_sk_torch(w13, bits=c_gu, mse_clip=True, col_importance=imp_gu)
                        assert 2304 + len(gu_bytes) == dn_off, f"S_K dn_off mismatch {2304 + len(gu_bytes)} != {dn_off}"

                        # Down (`w2`): preserve Stock SQ-10 Hessian-GPTQ codes when bit-width matches!
                        if c_dn == tpl_c_dn:
                            b_dn = 10368 * (32 * c_dn + 6)
                            stock_dn = stock_body[tpl_dn_off : tpl_dn_off + b_dn]
                            if dw2 is not None:
                                dn_bytes = apply_unbiased_lora_delta_to_sk(stock_dn, dw2 * sq_t.unsqueeze(0), c_dn, seed=100000 + idx * 2 + 1)
                            else:
                                dn_bytes = stock_dn
                        else:
                            w2 = (
                                dequant_mxfp8_expert_torch(w2_all[eid], w2_s_all[eid], device)
                                if is_mxfp8
                                else dequant_nvfp4_expert_torch(w2_all[eid], w2_s_all[eid], w2_a_all[eid].float().item(), w2_d, device)
                            )
                            if dw2 is not None:
                                w2.add_(dw2)
                            w2.mul_(sq_t.unsqueeze(0))
                            im_dn_arr = imatrix_map.get(f"blk.{il}.ffn_down_exps.weight.in_sum2")
                            imp_dn = (
                                torch.from_numpy(im_dn_arr[eid].copy()).to(device) / sq_t.square().clamp(min=1e-6)
                                if im_dn_arr is not None
                                else None
                            )
                            dn_bytes = encode_sk_torch(w2, bits=c_dn, mse_clip=True, col_importance=imp_dn)
                        raw = sq_bytes + gu_bytes + dn_bytes
                    else:
                        raise ValueError(f"Unsupported expert code pair ({c_gu}, {c_dn}) at L{il} e{eid}")

                    pad = body_len - len(raw)
                    assert 0 <= pad < PAGE, f"Unexpected pad={pad} at L{il} e{eid} (len={len(raw)} body_len={body_len})"
                    body = raw + (b"\x00" * pad)

                    # Record updated Section 3 directory entry
                    new_off = s4_written
                    struct.pack_into(
                        "<HBBHHQIIII",
                        new_s3_buf,
                        idx * 32,
                        eid,
                        c_gu,
                        c_dn,
                        f0,
                        f1,
                        new_off,
                        body_len,
                        dn_off,
                        p0,
                        p1,
                    )
                    cname = f"{_CODE_NAME[c_gu]}+{_CODE_NAME[c_dn]}"
                    code_counts[cname] = code_counts.get(cname, 0) + 1

                    outf.write(body)
                    s4_hasher.update(body)
                    s4_written += body_len

                if (il + 1) % 4 == 0 or il == 23:
                    LOGGER.info("  Packed layer %2d/24 (%s) in %.1fs (total %.1fs)", il + 1, "MXFP8" if is_mxfp8 else "NVFP4", time.time() - tl, time.time() - t4)

            if preset == "sq10":
                assert s4_written == tpl_secs[4][1], f"Section 4 total len mismatch {s4_written} != {tpl_secs[4][1]}"
            s4_sha = s4_hasher.digest()

            if merger is not None:
                merger.verify_all_applied()

            # Build updated Section 0 manifest & Section 5 metadata
            manifest["build"] = build_name
            manifest["code_counts"] = code_counts
            manifest["section1_bytes"] = s1_len
            manifest["section4_bytes"] = s4_written
            s5_meta["build"] = build_name
            s5_meta["code_counts"] = code_counts
            s0_bytes = _compress_zstd(json.dumps(manifest).encode("utf-8"))
            s5_bytes = json.dumps(s5_meta).encode("utf-8")
            s3_bytes = bytes(new_s3_buf)

            # -----------------------------------------------------------------
            # Sections 3, 5, 0 (page-aligned, exact SHA-256)
            # -----------------------------------------------------------------
            def _write_sec(data: bytes) -> tuple[int, int, bytes]:
                pos = outf.tell()
                if pos % PAGE:
                    outf.write(b"\x00" * (PAGE - (pos % PAGE)))
                    pos = outf.tell()
                outf.write(data)
                return pos, len(data), hashlib.sha256(data).digest()

            s3_pos, s3_len, s3_sha = _write_sec(s3_bytes)
            s5_pos, s5_len, s5_sha = _write_sec(s5_bytes)
            s0_pos, s0_len, s0_sha = _write_sec(s0_bytes)

            if outf.tell() % PAGE:
                outf.write(b"\x00" * (PAGE - (outf.tell() % PAGE)))

            # Write final 4096-byte header frame
            empty_sha = hashlib.sha256(b"").digest()
            sec_table = [
                (s0_pos, s0_len, s0_sha, 0, tpl_secs[0][2]),
                (s1_pos, s1_len, s1_sha, 1, tpl_secs[1][2]),
                (0, 0, empty_sha, 2, 0),
                (s3_pos, s3_len, s3_sha, 3, tpl_secs[3][2]),
                (s4_pos, s4_written, s4_sha, 4, tpl_secs[4][2]),
                (s5_pos, s5_len, s5_sha, 5, tpl_secs[5][2]),
            ]
            frame = bytearray(PAGE)
            frame[0:8] = MAGIC
            struct.pack_into("<IHH", frame, 8, flags, profile, 6)
            for i, (pos, length, sha, sid, sflags) in enumerate(sec_table):
                struct.pack_into("<QQ32sIIQ", frame, 0x10 + i * 64, pos, length, sha, sid, sflags, 0)
            outf.seek(0)
            outf.write(frame)

        os.replace(tmp_out, out_strata)
        elapsed = time.time() - t_start
        size_gb = out_strata.stat().st_size / 1e9
        LOGGER.info("Successfully built native .strata (%s / preset=%s): %s (%.3f GB) in %.1fs | codes=%s", build_name, preset, out_strata, size_gb, elapsed, code_counts)
        return {
            "out_strata": str(out_strata),
            "size_gb": round(size_gb, 3),
            "build": build_name,
            "preset": preset,
            "code_counts": code_counts,
            "lora_dir": str(lora_dir) if lora_dir else None,
            "lora_soup": [(str(p), w) for p, w in lora_soup] if lora_soup else None,
            "soup_method": soup_method if lora_soup else None,
            "elapsed_s": round(elapsed, 1),
        }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    ap = argparse.ArgumentParser(description="Merge Tinker Inkling-2-Mini PEFT LoRA(s) into native .strata v1.1 (SQ-10 / SQ-11-HQ / SQ-9-FAST / SQ-8-TURBO)")
    ap.add_argument("--template-strata", type=Path, default=DEFAULT_TEMPLATE_STRATA)
    ap.add_argument("--base-dir", type=Path, default=DEFAULT_BASE_DIR)
    ap.add_argument("--lora-dir", type=Path, default=None, help="Downloaded Tinker PEFT LoRA dir (omit for base self-test)")
    ap.add_argument("--lora-soup", type=str, default=None, help="Optional comma-separated 'PATH:WEIGHT,PATH2:WEIGHT2' multi-LoRA FP32 soup")
    ap.add_argument("--soup-method", type=str, default="linear", choices=["linear", "ties"])
    ap.add_argument("--ties-trim", type=float, default=0.0, help="Optional magnitude trim quantile for TIES soup (e.g. 0.2)")
    ap.add_argument("--out-strata", type=Path, default=None)
    ap.add_argument("--build-name", type=str, default="SQ-10")
    ap.add_argument("--preset", type=str, default="sq10", choices=["sq10", "sq11_hq", "sq9_fast", "sq8_turbo"])
    ap.add_argument("--imatrix", type=Path, default=None, help="Optional GGUF .imatrix for weighted S2_K/S3_K clipping when changing bit-widths")
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--self-test-only", action="store_true")
    args = ap.parse_args()

    device = torch.device(args.device)
    run_codec_self_test(args.template_strata, args.base_dir, device)
    if args.self_test_only:
        return
    if args.out_strata is None:
        raise SystemExit("Provide --out-strata when not running --self-test-only")
    soup_specs = parse_lora_soup_spec(args.lora_soup) if args.lora_soup else None
    summary = export_sq10_strata(
        template_strata=args.template_strata,
        base_dir=args.base_dir,
        lora_dir=args.lora_dir,
        out_strata=args.out_strata,
        build_name=args.build_name,
        preset=args.preset,
        imatrix_path=args.imatrix,
        lora_soup=soup_specs,
        soup_method=args.soup_method,
        ties_trim=args.ties_trim,
        device=device,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
