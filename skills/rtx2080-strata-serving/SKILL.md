---
name: rtx2080-strata-serving
description: >-
  Deploy, tune, benchmark, or troubleshoot local Inkling-2-Mini (`strata-inkling 0.1.71`
  + `DFlash2` + `32K` VRAM `k8v4` KV), Qwen3.8-Flash-Next Q2_0 (`strata 0.1.69` tuned),
  `llm-gateway` (`127.0.0.1:8090`), and Open WebUI (`127.0.0.1:9000`) on jimmy-desktop's
  RTX 2080 8 GB (`sm_75`). Use when updating local model profiles, debugging slow `tok/s`
  or OOMs, running local RTX 2080 benchmarks, or changing `llm-gateway`/WebUI routing.
---

# RTX 2080 8 GB Local Strata, `llm-gateway` & Open WebUI Runbook

## 1. Hardware & Operational Safety Rules
- **Hardware:** RTX 2080 8 GB (`sm_75` Turing, `448 GB/s` GDDR6, `12.5 GB/s` PCIe 3.0 x16), `i7-8700K` (6 physical / 12 logical AVX2 cores), `46 GiB` RAM.
- **GPU respect:** Always run `nvidia-smi` before local GPU tests. Never kill active user GPU processes (e.g., Ollama, `flux3-klein`, WebUI chats).
- **systemd user DBus prefix:** Always invoke user systemd commands with:
  ```bash
  XDG_RUNTIME_DIR=/run/user/$(id -u) DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/$(id -u)/bus systemctl --user <cmd>
  ```
- **OOMD safety for Qwen (`38 GB` RAM):** Never start two Qwen loads back-to-back within 20s; stop cleanly and wait `25s` until `MemAvailable > 38 GiB` before reloading. Never `git pull` `~/Strata` (upstream restructured; `~/Strata/serve/server.py` serves `strata-q2_0.service`).

## 2. Deployed 5-Backend `llm-gateway` Map (`127.0.0.1:8090`)
Arbitrated by `/home/jimmy/Documents/GitHub/llm-gateway/gateway.py` (unit tests: `cd ~/Documents/GitHub/llm-gateway && python3 -m unittest -v test_gateway`, `23/23` pass):

| Side | Endpoint / Unit | Model IDs | Engine & Key Settings | Verified Speed |
|---|---|---|---|---|
| `inkling` | `:18084` / `strata-inkling.service` | `inkling-2-mini-v4`, `inkling-2-mini` | `strata-inkling 0.1.71` + `DFlash2`, **`32K` `k8v4` VRAM KV** (`SQ-10`) | `33.7` (`t=0`) / `21.1` (`t=0.6`) @10K ctx; `14/14` `quick14` (`61s`) |
| `inkling_fast` | `:18085` / `strata-inkling-fast.service` | `inkling-2-mini-v4-fast` | `strata-inkling 0.1.71` + `DFlash2`, **`32K` `k8v4` VRAM KV** (`SQ-9-Fast`) | **`40.2`** (`t=0`) / `24.8` (`t=0.6`) @10K ctx; `14/14` `quick14` (`47s`) |
| `strata` | `:18081` / `strata-q2_0.service` | `qwen3.8-flash-next-q2_0` | `strata 0.1.69` tuned (`16K` `int8` KV, `DFlash2`) | **`48.3` geomean**, `8.47s` 8K TTFT; `14/14` `quick14` (`45s`) |
| `lfm` | `:18082` / `lfm3-spec.service` | `lfm3-1.7b` | `llama-server` QAD-Q4_0 + ngram-mod (`32K`) | `~176–300 tok/s` |
| `ollama` | `:8080` / `ollama.service` | `ornith-9b:*`, embeddings | Ollama (`OLLAMA_FLASH_ATTENTION=1`, `q8_0` KV) | `ornith-9b:dflash` fastest |

- Health: `curl -sf http://127.0.0.1:8090/gateway/health`
- Models: `curl -sf http://127.0.0.1:8090/v1/models`

## 3. Exact Proven Serving Configs & Critical Gotchas

### A. `strata-inkling 0.1.71` + Official `DFlash2` (`~/.config/strata/inkling-2-mini{,-fast}.json`)
- **Engine:** `/home/jimmy/.local/share/strata/components/shapes/inkling2/engine/0.1.71-linux-x86_64-cuda-cuda13/strata-inkling` (`0.1.69` kept as backup).
- **Drafter (`552 MB`, `540 MiB` VRAM with mapped host codebooks):** `/home/jimmy/.local/share/strata/Strata-data/dflash2/Inkling-2-Mini-DFlash2-mix.safetensors`.
- **Required args:** `--max-context 32768 --kv k8v4 --kv-offload off --vram-experts-gb 2.60 --draft on` with `"drafting": "off"` in JSON (so `server.py` does not inject `--draft dspark`).
- **Required env:** `STRATA_INK_DFLASH2=<path>`, `STRATA_INK_DFLASH2_FORCE=1`, `STRATA_INK_DEC_PCIE_SHARE=0.35`, `STRATA_INK_EXACT=0`.
- **DO NOT re-hit these 5 gotchas:**
  1. **Never set `--vram-experts-gb >= 2.90` with `DFlash2` on 8 GB:** At `4.00` + auto-offload, `0.1.71` sets `global KV = 0 VRAM`, collapsing 10K-context chats to `10.3 tok/s` over PCIe. At `2.90+` + `--kv-offload off`, its `1.2 GiB` DFlash2 planner tax auto-shrinks `max_ctx` down to `256–10K`. At **`2.60` + `k8v4` + `--kv-offload off`**, all `32,768` KV tokens fit 100% in VRAM (`~990 MiB` free).
  2. **Never use `--parallel 2` on `< 24 GiB` GPUs:** It disables `DFlash2` and halves per-slot KV. Keep `--parallel 1` and disable Open WebUI's background `task.follow_up.enable` & `task.tags.enable` instead.
  3. **Use `temperature: 0` for max `DFlash2` speed (`34–40 tok/s`):** Greedy mode uses zero-D2H GPU argmax verification; `temperature: 0.6` triggers stochastic rejection sampling (`21–25 tok/s`).
  4. **No `--quiet` on `server.py`:** `--quiet` is a `strata serve` CLI flag, not a `serve/server.py` arg.
  5. **Background Ollama callers:** Cron jobs (`scirate`/`slack-hub`) calling `ornith-9b:agentic` through `llm-gateway` will cleanly evict Inkling between turns.

### B. `Qwen3.8-Flash-Next Q2_0` (`~/Strata/strata-q2_0-webui.json`, `strata 0.1.69`)
- **Engine:** `/home/jimmy/.local/share/strata/components/engine/0.1.69-linux-x86_64-cuda-cuda13/strata` (`~/Strata/engine/strata` `0.1.59.1` kept as backup).
- **Required env:** `STRATA_BF16_TC=1`, `STRATA_ROUTE_TAIL_SKIP=7` (turned OFF by default in `0.1.63+` — omitting it causes `-14.5%` decode regression!), `STRATA_SM75_PERF=1`, `STRATA_PREFILL_WARM=0` (prevents cuBLAS warmup from stealing 96 VRAM cache slots), `STRATA_ARENA_THP=1`.

### C. Open WebUI Live DB (`127.0.0.1:9000`)
- Active SQLite DB: `/home/jimmy/Downloads/webui/.venv/lib/python3.12/site-packages/open_webui/data/webui.db` (reads live without restart; always take a WAL-safe `sqlite3.backup()` to `/home/jimmy/Downloads/webui/backups/` before editing!).
- Connection `"3"` (`http://127.0.0.1:8090/v1`) exposes `qwen3.8-flash-next-q2_0`, `inkling-2-mini-v4`, `inkling-2-mini-v4-fast`. Both Inkling cards use `temperature: 0`, `reasoning_effort: "low"`, `max_tokens: 8192`, `function_calling: "native"`. `task.follow_up.enable=false`, `task.tags.enable=false`, `task.title.enable=true`.

## 4. Phase 5 Ready-to-Serve `.strata` Profiles (`configs/strata/`)
All 4 Phase 5 builds (`strata-inkling 0.1.71 + DFlash2 + 32K k8v4`, `--selfcheck --verify-hash` PASS) live in `artifacts/phase5_strata/` with drop-in `server.py` configs:
- `configs/strata/strata-inkling-2-mini-v5-apex-sq11-hq.json` (`11.66 GB`, `0.55 v5-Apex + 0.45 v5-FastQuant`, homogeneous `SQ-11-HQ`)
- `configs/strata/strata-inkling-2-mini-v5-apex-sq10.json` (`10.47 GB`, same soup in `SQ-10`)
- `configs/strata/strata-inkling-2-mini-v5-pi-sq9-fast.json` (`8.95 GB`, `v5-Pi-Terminal s60` trained on exact `@earendil-works/pi-coding-agent` schemas)
- `configs/strata/strata-inkling-2-mini-v5-research-sq10.json` (`10.47 GB`, `v5-Research-Data s80`, `97.9%` Long-Context + `89.6%` Data/Research)

## 5. Verification Benchmarks
- **Fast sanity + accuracy via gateway:** `python3 ~/.claude/skills/benchmarking-local-llms/scripts/quick14.py http://127.0.0.1:8090/v1/chat/completions <model_id>` (expect `14/14`).
- **Real 3-workload HTTP speed + TTFT:** `python3 ~/strata-rtx2080-investigation/update-0.1.65-20261122/nonstream_bench.py <url> <model_id>` (plus always test a `10K`-token prompt to verify `0` host-KV cliff!).
- **Full 11-suite local quality eval (incl. SWE-Hard, Real-OSS SWE, `pi_terminal_local`, `research_data_local`, `long_context_local`, `fast_quant_local`):** `src/bench_local_strata.py`.
- Always stop idle `strata-inkling*.service` units after scripted benchmarks so VRAM returns to `~75 MiB` free.
