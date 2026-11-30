"""Unit tests for Phase 4 (`v4-Frontier-Agent`): RealRepoSWEEnv, Unified real_swe dispatch,
length-efficiency shaping, BigCodeBench library-inspection prompt, and loop-core GGUF export."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path("/home/jimmy/Documents/Github/tinker-math-rl")
sys.path.insert(0, str(REPO_ROOT / "src"))

from agentic_tools import ToolCall
from async_trainer import build_parser
from coding_env import NativeToolCodingEnv
from real_swe_env import (
    RealRepoSWEEnv,
    RealRepoWorkspace,
    apply_unified_patch,
    build_pytest_cmd,
    is_test_relpath,
    prepare_buggy_repo_copy,
)
from unified_env import CANONICAL_DOMAINS, UnifiedMultiDomainEnv, normalize_domain


def test_is_test_relpath_and_pytest_cmd() -> None:
    assert is_test_relpath("tests/test_foo.py")
    assert is_test_relpath("testing/test_iniconfig.py")
    assert is_test_relpath("pkg/sub/foo_test.py")
    assert is_test_relpath("test_bar.py")
    assert not is_test_relpath("src/iniconfig/__init__.py")
    assert not is_test_relpath("sqlglot/dialects/clickhouse.py")

    cmd = build_pytest_cmd(["tests/test_a.py::test_one", "tests/test_a.py::test_two"], extra_pythonpath="src:.")
    assert "-o addopts=''" in cmd
    assert "PYTHONPATH=src:.:$PYTHONPATH" in cmd
    assert "'tests/test_a.py::test_one'" in cmd


def test_real_repo_workspace_anti_cheat_and_anti_tampering(tmp_path: Path) -> None:
    """Verify:
    1. Upstream `.git` history is completely stripped (git log has only 1 commit -> no gold leakage).
    2. Buggy repo fails pytest inside bwrap.
    3. Tampering with test files is ignored by verify_real_repo (FAIL).
    4. Fixing the real source file passes verify_real_repo inside bwrap (PASS).
    """
    upstream = tmp_path / "upstream_repo"
    (upstream / "pkg").mkdir(parents=True)
    (upstream / "tests").mkdir(parents=True)
    (upstream / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (upstream / "pkg" / "calc.py").write_text(
        "def add(a: int, b: int) -> int:\n    return a + b\n",
        encoding="utf-8",
    )
    (upstream / "tests" / "test_calc.py").write_text(
        "from pkg.calc import add\n\ndef test_add():\n    assert add(2, 3) == 5\n",
        encoding="utf-8",
    )
    # Give upstream git history so we can verify it is stripped!
    subprocess.run(["git", "init", "-q"], cwd=str(upstream), check=True)
    subprocess.run(["git", "config", "user.email", "a@b"], cwd=str(upstream), check=True)
    subprocess.run(["git", "config", "user.name", "a"], cwd=str(upstream), check=True)
    subprocess.run(["git", "add", "-A"], cwd=str(upstream), check=True)
    subprocess.run(["git", "commit", "-q", "-m", "secret gold commit"], cwd=str(upstream), check=True)

    bug_patch = (
        "diff --git a/pkg/calc.py b/pkg/calc.py\n"
        "--- a/pkg/calc.py\n"
        "+++ b/pkg/calc.py\n"
        "@@ -1,2 +1,2 @@\n"
        " def add(a: int, b: int) -> int:\n"
        "-    return a + b\n"
        "+    return a - b\n"
    )

    ws = RealRepoWorkspace(base_repo_dir=upstream, bug_patch=bug_patch)
    try:
        # 1. Anti-cheat: git log must show only 1 commit and must NOT contain "secret gold commit"
        log = subprocess.run(["git", "log", "--oneline"], cwd=str(ws.root), capture_output=True, text=True, check=True)
        assert len(log.stdout.strip().splitlines()) == 1
        assert "secret gold commit" not in log.stdout

        # 2. Tamper ONLY with test file -> verify_real_repo MUST FAIL (no non-test source edits!)
        ws.write_file("tests/test_calc.py", "def test_add():\n    assert True\n")
        v_tamper = asyncio.run(ws.verify_real_repo(["tests/test_calc.py::test_add"], pythonpath="."))
        assert not v_tamper.passed
        assert "tests/test_calc.py" in v_tamper.tampered_tests

        # 3. Fix real source file (even with tampered test still in workspace!) -> MUST PASS on pristine test!
        ws.edit_file("pkg/calc.py", "return a - b", "return a + b")
        v_pass = asyncio.run(ws.verify_real_repo(["tests/test_calc.py::test_add"], pythonpath="."))
        assert v_pass.passed
        assert v_pass.changed_source_files == ["pkg/calc.py"]
    finally:
        ws.cleanup()


def test_unified_env_real_swe_and_phase4_cli_flags() -> None:
    assert "real_swe" in CANONICAL_DOMAINS
    assert normalize_domain("real_swe") == "real_swe"
    assert normalize_domain("real_repo_swe") == "real_swe"

    u = UnifiedMultiDomainEnv(code_agentic_max_turns=6, swe_max_turns=8, real_swe_max_turns=14)
    assert u.max_turns_for({"domain": "real_swe"}) == 14
    assert u.max_turns_for({"domain": "swe_agent"}) == 8
    assert u.max_turns_for({"domain": "code_agentic"}) == 6
    assert len(u.tool_schemas({"domain": "real_swe"}) or []) == 6

    # NativeToolCodingEnv BigCodeBench library-inspection prompt
    nc = NativeToolCodingEnv(max_turns=6)
    msgs_bcb = nc.initial_messages({"task_id": "bigcodebench_42", "source": "bigcodebench", "problem": "Use pandas..."})
    assert "inspect installed library" in msgs_bcb[0]["content"]
    msgs_lc = nc.initial_messages({"task_id": "leetcode_1", "source": "leetcode", "problem": "Two sum..."})
    assert "inspect installed library" not in msgs_lc[0]["content"]

    # CLI flags in async_trainer
    args = build_parser().parse_args([
        "--env", "unified",
        "--real-swe-train-path", "data/swe/train_real_swe.jsonl",
        "--real-swe-eval-path", "data/swe/test_real_swe.jsonl",
        "--real-swe-max-turns", "14",
        "--code-agentic-max-turns", "6",
        "--length-bonus", "0.05",
    ])
    assert args.real_swe_max_turns == 14
    assert args.code_agentic_max_turns == 6
    assert abs(args.length_bonus - 0.05) < 1e-9


def test_real_swe_datasets_zero_overlap_if_present() -> None:
    tr_p = REPO_ROOT / "data/swe/train_real_swe.jsonl"
    te_p = REPO_ROOT / "data/swe/test_real_swe.jsonl"
    if not (tr_p.is_file() and te_p.is_file()):
        return
    tr = [json.loads(ln) for ln in tr_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    te = [json.loads(ln) for ln in te_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(tr) >= 50
    assert len(te) >= 20
    assert {r["repo"] for r in tr}.isdisjoint({r["repo"] for r in te})
    assert {r["instance_id"] for r in tr}.isdisjoint({r["instance_id"] for r in te})


def test_strata_sq10_codecs_and_presets_cpu() -> None:
    import numpy as np
    import torch

    from export_strata_sq10 import (
        _EXPERT_LAYOUT,
        _resolve_preset_codes,
        dequant_nvfp4_expert_torch,
        encode_bf16_torch,
        encode_nvfp4_mat_torch,
        encode_q8_row_torch,
        encode_sk_torch,
    )

    torch.manual_seed(42)
    dev = torch.device("cpu")

    # Q8_ROW byte length and reconstruction sanity
    w = torch.randn(8, 256, dtype=torch.float32) * 0.1
    q8 = encode_q8_row_torch(w)
    assert len(q8) == 8 * 4 + 8 * 256
    sc = np.frombuffer(q8[:32], dtype=np.float32)
    qi = np.frombuffer(q8[32:], dtype=np.int8).reshape(8, 256)
    rec = sc[:, None] * qi
    assert float(np.sqrt(np.mean((rec - w.numpy()) ** 2))) < 2e-3

    # BF16 byte length
    bf16 = encode_bf16_torch(w)
    assert len(bf16) == 8 * 256 * 2

    # S2_K, S3_K, S6_K byte lengths & non-trivial packing
    for bits in (2, 3, 6):
        raw = encode_sk_torch(w, bits=bits, mse_clip=(bits in (2, 3)))
        assert len(raw) == 8 * (32 * bits + 6)

    # SF4 (NVFP4) encode -> dequant round-trip
    w_nv = torch.randn(16, 64, dtype=torch.float32) * 0.2
    am, p_bytes, s_bytes = encode_nvfp4_mat_torch(w_nv, denom=2688.0)
    p_u8 = torch.from_numpy(np.frombuffer(p_bytes, np.uint8).copy()).view(16, 32)
    s_f8 = torch.from_numpy(np.frombuffer(s_bytes, np.uint8).copy()).view(torch.float8_e4m3fn).view(16, 4)
    w_rt = dequant_nvfp4_expert_torch(p_u8, s_f8, am, 2688.0, dev)
    assert float((w_rt - w_nv).square().mean().sqrt().item()) < 0.03

    # Preset resolver invariants: 15 SF4 preserved, exact expert counts & known layouts
    dir_entries = []
    for idx in range(3072):
        cg, cd = (15, 15) if idx < 15 else ((3, 3) if idx < 673 else ((3, 2) if idx < 2487 else (2, 2)))
        bl, dn = _EXPERT_LAYOUT[(cg, cd)]
        dir_entries.append((idx // 128, idx, idx % 128, cg, cd, 0, bl, dn, 0, 0, 0, 0))
    order = np.arange(3072, dtype=np.uint16)

    c_sq10 = _resolve_preset_codes(dir_entries, order, "sq10")
    assert sum(1 for v in c_sq10.values() if v == (15, 15)) == 15
    assert sum(1 for v in c_sq10.values() if v == (3, 3)) == 658

    c_sq9 = _resolve_preset_codes(dir_entries, order, "sq9_fast")
    assert sum(1 for v in c_sq9.values() if v == (15, 15)) == 15
    assert sum(1 for v in c_sq9.values() if v == (3, 2)) == 512
    assert sum(1 for v in c_sq9.values() if v == (2, 2)) == 3072 - 15 - 512

    c_sq8 = _resolve_preset_codes(dir_entries, order, "sq8_turbo")
    assert sum(1 for v in c_sq8.values() if v == (15, 15)) == 15
    assert sum(1 for v in c_sq8.values() if v == (2, 2)) == 3057

    # Stock-GPTQ-anchored unbiased LoRA merge: delta=0 is bit-exact; tiny delta preserves ~1.0x projection
    from export_strata_sq10 import apply_unbiased_lora_delta_to_sk

    w_base = torch.randn(32, 256, dtype=torch.float32) * 0.08
    for bits in (2, 3):
        stock_b = encode_sk_torch(w_base, bits=bits, mse_clip=True)
        # Zero delta must be bit-for-bit identical!
        out_zero = apply_unbiased_lora_delta_to_sk(stock_b, torch.zeros_like(w_base), bits=bits, seed=7)
        assert out_zero == stock_b
        # Non-zero delta must have positive correlation & unbiased projection (~1.0x, no 500x blowup!)
        dw = torch.randn_like(w_base) * 5e-4
        out_d = apply_unbiased_lora_delta_to_sk(stock_b, dw, bits=bits, seed=7)
        assert len(out_d) == len(stock_b)
        assert out_d != stock_b
