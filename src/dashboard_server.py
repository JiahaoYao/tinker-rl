"""Live auto-refreshing web dashboard server for Tinker Async RL Math Post-Training.

Serves:
  - GET /         -> Dark-mode responsive Chart.js dashboard (auto-polls /api/data every 5s)
  - GET /api/data -> Live JSON from results/baseline_*_summary.json,
                     results/runs/*/train_metrics.jsonl,
                     results/runs/*/run_summary.json,
                     and optional cached `tinker -f json run list` output.

Zero third-party Python dependencies (uses stdlib ThreadingHTTPServer).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import threading
import time
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

DEFAULT_ROOT = Path("/home/jimmy/Documents/Github/tinker-math-rl")
SECRETS_PATH = Path("/home/jimmy/.secrets")
RUNNING_MTIME_WINDOW_S = 300.0  # 5 minutes

_TINKER_CACHE_LOCK = threading.Lock()
_TINKER_CACHE: dict[str, Any] = {
    "fetched_at": 0.0,
    "available": False,
    "error": None,
    "runs": [],
}


def load_json_safe(path: Path) -> Any:
    if not path.exists():
        return None
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _parse_secrets_env() -> dict[str, str]:
    env = os.environ.copy()
    if env.get("TINKER_API_KEY"):
        return env
    if not SECRETS_PATH.exists():
        return env
    try:
        for raw_line in SECRETS_PATH.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export ") :].strip()
            if "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and key not in env:
                env[key] = val
    except Exception:
        pass
    return env


def get_tinker_runs(cache_ttl: float = 15.0, force: bool = False) -> dict[str, Any]:
    """Fetch `tinker -f json run list --limit 20` with thread-safe TTL caching."""
    now = time.time()
    with _TINKER_CACHE_LOCK:
        if not force and (now - _TINKER_CACHE["fetched_at"]) < cache_ttl:
            return {
                "available": _TINKER_CACHE["available"],
                "error": _TINKER_CACHE["error"],
                "fetched_at": _TINKER_CACHE["fetched_at"],
                "runs": list(_TINKER_CACHE["runs"]),
            }

    env = _parse_secrets_env()
    tinker_bin = "tinker"
    candidate_bin = Path("/home/jimmy/anaconda3/envs/dl/bin/tinker")
    if candidate_bin.exists():
        tinker_bin = str(candidate_bin)

    result: dict[str, Any] = {
        "fetched_at": time.time(),
        "available": False,
        "error": None,
        "runs": [],
    }
    try:
        proc = subprocess.run(
            [tinker_bin, "-f", "json", "run", "list", "--limit", "20"],
            capture_output=True,
            text=True,
            timeout=8,
            env=env,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            parsed = json.loads(proc.stdout)
            runs = parsed.get("runs", []) if isinstance(parsed, dict) else []
            result["available"] = True
            result["runs"] = runs
        else:
            err = (proc.stderr or proc.stdout or f"exit code {proc.returncode}").strip()
            result["error"] = err[:300]
    except FileNotFoundError:
        result["error"] = "tinker CLI not found in PATH"
    except subprocess.TimeoutExpired:
        result["error"] = "tinker CLI timed out"
    except Exception as exc:
        result["error"] = str(exc)[:300]

    with _TINKER_CACHE_LOCK:
        _TINKER_CACHE.update(result)

    return result


def _infer_total_steps(run_name: str, summary: dict[str, Any]) -> int | None:
    args = summary.get("args") or {}
    if isinstance(args.get("steps"), int) and args["steps"] > 0:
        return args["steps"]
    m = re.search(r"(?:^|_)s(\d+)(?:_|$)", run_name)
    if m:
        return int(m.group(1))
    return None


def _parse_iso_ts(ts_str: str | None) -> float | None:
    if not ts_str:
        return None
    try:
        dt = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
        return dt.timestamp()
    except Exception:
        return None


def collect_dashboard_data(
    root: Path = DEFAULT_ROOT,
    include_tinker: bool = True,
    tinker_cache_ttl: float = 15.0,
) -> dict[str, Any]:
    now = time.time()
    results_dir = root / "results"

    baselines: list[dict[str, Any]] = []
    if results_dir.exists():
        for p in sorted(results_dir.glob("baseline_*_summary.json")):
            d = load_json_safe(p)
            if isinstance(d, dict):
                baselines.append(d)

    tinker_info = (
        get_tinker_runs(cache_ttl=tinker_cache_ttl)
        if include_tinker
        else {"available": False, "error": "disabled (static snapshot)", "fetched_at": now, "runs": []}
    )

    # Index server-side tinker runs by user_metadata.run_name (newest first)
    tinker_by_name: dict[str, dict[str, Any]] = {}
    for tr in tinker_info.get("runs", []):
        meta = tr.get("user_metadata") or {}
        rname = meta.get("run_name")
        if rname and rname not in tinker_by_name:
            tinker_by_name[rname] = tr

    runs: list[dict[str, Any]] = []
    runs_dir = results_dir / "runs"
    if runs_dir.exists():
        for run_dir in sorted(runs_dir.iterdir()):
            if not run_dir.is_dir():
                continue
            metrics_path = run_dir / "train_metrics.jsonl"
            if not metrics_path.exists():
                continue
            steps: list[dict[str, Any]] = []
            try:
                for line in metrics_path.read_text(encoding="utf-8").splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        steps.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
            except Exception:
                continue
            if not steps:
                continue

            summary_path = run_dir / "run_summary.json"
            summary = load_json_safe(summary_path) or {}
            has_summary = summary_path.exists() and bool(summary)
            mtime = metrics_path.stat().st_mtime
            age_s = max(0.0, now - mtime)

            tinker_match = tinker_by_name.get(run_dir.name)
            tinker_recent = False
            if tinker_match:
                last_req_ts = _parse_iso_ts(tinker_match.get("last_request_time"))
                if last_req_ts is not None and (now - last_req_ts) <= RUNNING_MTIME_WINDOW_S:
                    tinker_recent = True

            total_steps = _infer_total_steps(run_dir.name, summary)
            last = steps[-1]
            current_step = int(last.get("step", len(steps)))

            if has_summary:
                status = "DONE"
            elif age_s <= RUNNING_MTIME_WINDOW_S or tinker_recent:
                status = "RUNNING"
            elif total_steps is not None and current_step >= total_steps:
                status = "DONE"
            else:
                status = "IDLE"

            # Find latest eval across steps (in case eval ran on an earlier step)
            latest_eval: list[dict[str, Any]] = []
            latest_eval_step: int | None = None
            for s in reversed(steps):
                ev = s.get("eval")
                if isinstance(ev, list) and ev:
                    latest_eval = ev
                    latest_eval_step = s.get("step")
                    break

            avg_lag = sum(float(s.get("mean_policy_lag", 0.0)) for s in steps) / len(steps)
            avg_tokens = sum(float(s.get("mean_tokens", 0.0)) for s in steps) / len(steps)
            avg_step_time = sum(float(s.get("step_time_s", 0.0)) for s in steps) / len(steps)
            groups_sampled = int(last.get("groups_sampled", 0) or 0)
            groups_zero_var = int(last.get("groups_zero_var", 0) or 0)
            skip0_ratio = (groups_zero_var / groups_sampled) if groups_sampled > 0 else 0.0

            runs.append(
                {
                    "run_name": run_dir.name,
                    "algo": summary.get("algo") or last.get("algo", "unknown"),
                    "status": status,
                    "current_step": current_step,
                    "total_steps": total_steps,
                    "last_updated_ts": mtime,
                    "age_seconds": round(age_s, 1),
                    "latest_reward": float(last.get("mean_reward", 0.0)),
                    "latest_tokens": float(last.get("mean_tokens", 0.0)),
                    "avg_tokens": round(avg_tokens, 1),
                    "latest_trunc_rate": float(last.get("trunc_rate", 0.0)),
                    "avg_policy_lag": round(avg_lag, 2),
                    "avg_step_time_s": round(avg_step_time, 2),
                    "groups_sampled": groups_sampled,
                    "groups_zero_var": groups_zero_var,
                    "skip0_ratio": round(skip0_ratio, 4),
                    "latest_eval": latest_eval,
                    "latest_eval_step": latest_eval_step,
                    "console_url": summary.get("console_url", ""),
                    "checkpoint": summary.get("checkpoint", ""),
                    "tinker_run_id": (tinker_match or {}).get("training_run_id", ""),
                    "args": summary.get("args", {}),
                    "steps": steps,
                }
            )

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "server_time_epoch": now,
        "baselines": baselines,
        "runs": runs,
        "tinker": tinker_info,
    }


DASHBOARD_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Tinker Async RL — Math Post-Training Dashboard</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.3/dist/chart.umd.min.js"></script>
<style>
  :root {
    --bg: #080d1a;
    --bg-grad: radial-gradient(circle at 12% 8%, rgba(59, 130, 246, 0.14), transparent 38%),
               radial-gradient(circle at 88% 12%, rgba(52, 211, 153, 0.10), transparent 36%);
    --panel: #101729;
    --panel-alt: #151e34;
    --border: #222e4d;
    --border-bright: #334570;
    --text: #e6ecff;
    --muted: #8ea0c6;
    --accent: #60a5fa;
    --green: #34d399;
    --amber: #fbbf24;
    --rose: #fb7185;
    --purple: #a78bfa;
    --cyan: #38bdf8;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    padding: 24px 24px 48px;
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
    background-color: var(--bg);
    background-image: var(--bg-grad);
    background-attachment: fixed;
    color: var(--text);
    line-height: 1.45;
  }
  .container { max-width: 1400px; margin: 0 auto; }

  /* Header */
  .topbar {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: flex-start;
    gap: 16px;
    margin-bottom: 22px;
    padding-bottom: 18px;
    border-bottom: 1px solid var(--border);
  }
  .title-block h1 {
    margin: 0 0 6px;
    font-size: 25px;
    font-weight: 700;
    letter-spacing: -0.02em;
    display: flex;
    align-items: center;
    gap: 10px;
  }
  .subtitle {
    color: var(--muted);
    font-size: 13px;
  }
  .subtitle code {
    color: #bfdbfe;
    background: rgba(96, 165, 250, 0.12);
    padding: 2px 6px;
    border-radius: 5px;
    font-size: 12px;
  }
  .controls {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 10px;
  }
  .live-pill {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 6px 12px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
    background: rgba(52, 211, 153, 0.12);
    border: 1px solid rgba(52, 211, 153, 0.3);
    color: var(--green);
  }
  .live-pill.paused {
    background: rgba(251, 191, 36, 0.12);
    border-color: rgba(251, 191, 36, 0.3);
    color: var(--amber);
  }
  .live-pill.error {
    background: rgba(251, 113, 133, 0.12);
    border-color: rgba(251, 113, 133, 0.35);
    color: var(--rose);
  }
  .live-pill.static {
    background: rgba(148, 163, 184, 0.14);
    border-color: rgba(148, 163, 184, 0.3);
    color: #cbd5e1;
  }
  .dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: currentColor;
  }
  .dot.pulse {
    animation: pulse 1.8s infinite;
  }
  @keyframes pulse {
    0% { box-shadow: 0 0 0 0 rgba(52, 211, 153, 0.7); }
    70% { box-shadow: 0 0 0 8px rgba(52, 211, 153, 0); }
    100% { box-shadow: 0 0 0 0 rgba(52, 211, 153, 0); }
  }
  .btn {
    background: var(--panel-alt);
    color: var(--text);
    border: 1px solid var(--border-bright);
    border-radius: 8px;
    padding: 6px 12px;
    font-size: 12.5px;
    font-weight: 600;
    cursor: pointer;
    transition: background 0.15s, border-color 0.15s;
  }
  .btn:hover {
    background: #1d2945;
    border-color: var(--accent);
  }
  .last-updated {
    font-size: 12px;
    color: var(--muted);
    font-variant-numeric: tabular-nums;
  }

  /* KPI Grid */
  .kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(215px, 1fr));
    gap: 14px;
    margin-bottom: 20px;
  }
  .kpi-card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px 18px;
    position: relative;
    overflow: hidden;
  }
  .kpi-card::before {
    content: "";
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    background: linear-gradient(90deg, var(--accent), var(--cyan));
    opacity: 0.75;
  }
  .kpi-card.green::before { background: linear-gradient(90deg, var(--green), #10b981); }
  .kpi-card.amber::before { background: linear-gradient(90deg, var(--amber), #f59e0b); }
  .kpi-card.purple::before { background: linear-gradient(90deg, var(--purple), #6366f1); }
  .kpi-label {
    font-size: 11.5px;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--muted);
    font-weight: 600;
    margin-bottom: 8px;
  }
  .kpi-value {
    font-size: 28px;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
    letter-spacing: -0.02em;
    display: flex;
    align-items: baseline;
    gap: 8px;
  }
  .kpi-sub {
    margin-top: 6px;
    font-size: 12px;
    color: var(--muted);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }

  /* Cards & Layout */
  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 18px 20px;
    margin-bottom: 18px;
  }
  .card-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    margin-bottom: 14px;
  }
  .card h2 {
    margin: 0;
    font-size: 15.5px;
    font-weight: 600;
    color: #dbeafe;
  }
  .card-meta {
    font-size: 12px;
    color: var(--muted);
  }
  .grid-2 {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(460px, 1fr));
    gap: 18px;
    margin-bottom: 18px;
  }
  .grid-2 .card { margin-bottom: 0; }
  .chart-wrap { position: relative; height: 295px; }
  .chart-wrap.tall { height: 320px; }

  /* Tables */
  .table-scroll { overflow-x: auto; }
  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 13px;
  }
  th, td {
    padding: 10px 11px;
    text-align: left;
    border-bottom: 1px solid var(--border);
    vertical-align: middle;
  }
  th {
    color: var(--muted);
    font-weight: 600;
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    white-space: nowrap;
  }
  tbody tr:hover td { background: rgba(96, 165, 250, 0.06); }
  .num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
  .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; font-size: 12px; }
  .muted { color: var(--muted); font-size: 11.5px; }
  .delta-pos { color: var(--green); font-weight: 600; }
  .delta-neg { color: var(--rose); font-weight: 600; }
  a { color: var(--accent); text-decoration: none; }
  a:hover { text-decoration: underline; }

  /* Badges */
  .badge {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 2px 9px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.02em;
    white-space: nowrap;
  }
  .algo-grpo { background: rgba(96, 165, 250, 0.16); color: #93c5fd; border: 1px solid rgba(96, 165, 250, 0.3); }
  .algo-ppo { background: rgba(167, 139, 250, 0.16); color: #c4b5fd; border: 1px solid rgba(167, 139, 250, 0.3); }
  .algo-cispo { background: rgba(251, 191, 36, 0.16); color: #fcd34d; border: 1px solid rgba(251, 191, 36, 0.3); }
  .algo-gspo { background: rgba(52, 211, 153, 0.16); color: #6ee7b7; border: 1px solid rgba(52, 211, 153, 0.3); }
  .algo-stable_reinforce { background: rgba(244, 114, 182, 0.16); color: #f9a8d4; border: 1px solid rgba(244, 114, 182, 0.3); }
  .algo-default { background: rgba(148, 163, 184, 0.16); color: #cbd5e1; border: 1px solid rgba(148, 163, 184, 0.3); }

  .status-running {
    background: rgba(52, 211, 153, 0.15);
    color: var(--green);
    border: 1px solid rgba(52, 211, 153, 0.35);
  }
  .status-done {
    background: rgba(96, 165, 250, 0.15);
    color: #93c5fd;
    border: 1px solid rgba(96, 165, 250, 0.35);
  }
  .status-idle {
    background: rgba(251, 191, 36, 0.14);
    color: var(--amber);
    border: 1px solid rgba(251, 191, 36, 0.3);
  }
  .status-failed {
    background: rgba(251, 113, 133, 0.15);
    color: var(--rose);
    border: 1px solid rgba(251, 113, 133, 0.35);
  }

  /* Progress bar */
  .prog-wrap {
    display: inline-flex;
    flex-direction: column;
    align-items: flex-end;
    gap: 4px;
    min-width: 74px;
  }
  .prog-bar {
    width: 74px;
    height: 5px;
    background: #1e2945;
    border-radius: 999px;
    overflow: hidden;
  }
  .prog-fill {
    height: 100%;
    background: linear-gradient(90deg, var(--accent), var(--green));
    border-radius: 999px;
    transition: width 0.3s ease;
  }

  .empty-state {
    text-align: center;
    padding: 22px;
    color: var(--muted);
    font-size: 13px;
  }

  @media (max-width: 720px) {
    body { padding: 14px; }
    .grid-2 { grid-template-columns: 1fr; }
  }
</style>
</head>
<body>
<div class="container">
  <div class="topbar">
    <div class="title-block">
      <h1>Tinker Async RL &mdash; Math Post-Training Dashboard</h1>
      <div class="subtitle">
        Model: <code>thinkingmachines/Inkling-2-Mini:peft:65536:free</code> &middot;
        Algorithms: GRPO, PPO, CISPO, GSPO, StableReinforce &middot;
        Benchmarks: AMC23, AIME24, AIME25
      </div>
    </div>
    <div class="controls">
      <span id="live-pill" class="live-pill">
        <span id="live-dot" class="dot pulse"></span>
        <span id="live-label">LIVE &middot; 5s</span>
      </span>
      <button id="toggle-btn" class="btn" type="button">Pause</button>
      <button id="refresh-btn" class="btn" type="button">Refresh Now</button>
      <span id="last-updated" class="last-updated">Loading...</span>
    </div>
  </div>

  <!-- KPI Summary Cards -->
  <div class="kpi-grid">
    <div class="kpi-card green">
      <div class="kpi-label">Active Runs</div>
      <div class="kpi-value" id="kpi-active">&mdash;</div>
      <div class="kpi-sub" id="kpi-active-sub">Scanning local runs...</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Completed Steps</div>
      <div class="kpi-value" id="kpi-steps">&mdash;</div>
      <div class="kpi-sub" id="kpi-steps-sub">Across all RL runs</div>
    </div>
    <div class="kpi-card purple">
      <div class="kpi-label">Best AMC23</div>
      <div class="kpi-value" id="kpi-amc23">&mdash;</div>
      <div class="kpi-sub" id="kpi-amc23-sub">vs 2K baseline</div>
    </div>
    <div class="kpi-card amber">
      <div class="kpi-label">Best AIME24</div>
      <div class="kpi-value" id="kpi-aime24">&mdash;</div>
      <div class="kpi-sub" id="kpi-aime24-sub">vs 2K baseline</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Best AIME25</div>
      <div class="kpi-value" id="kpi-aime25">&mdash;</div>
      <div class="kpi-sub" id="kpi-aime25-sub">vs 2K baseline</div>
    </div>
  </div>

  <!-- Baselines Table -->
  <div class="card">
    <div class="card-header">
      <h2>1. Baseline Evaluations (Base Model)</h2>
      <span class="card-meta">Token budgets: 2K vs 8K (effort=0.25)</span>
    </div>
    <div class="table-scroll">
      <table id="baseline-table">
        <thead>
          <tr>
            <th>Baseline Tag</th>
            <th class="num">Budget</th>
            <th class="num">GSM8K</th>
            <th class="num">MATH-500</th>
            <th class="num">AMC23</th>
            <th class="num">AIME24</th>
            <th class="num">AIME25</th>
          </tr>
        </thead>
        <tbody></tbody>
      </table>
    </div>
  </div>

  <!-- Live RL Runs Table -->
  <div class="card">
    <div class="card-header">
      <h2>2. Live RL Post-Training Runs</h2>
      <span class="card-meta" id="runs-table-meta">Deltas shown vs 2K Base</span>
    </div>
    <div class="table-scroll">
      <table id="runs-table">
        <thead>
          <tr>
            <th>Run Name</th>
            <th>Algo</th>
            <th>Status</th>
            <th class="num">Progress</th>
            <th class="num">Latest R</th>
            <th class="num">Avg Tok</th>
            <th class="num">Trunc %</th>
            <th class="num">Avg Lag</th>
            <th class="num">Skip0 Ratio</th>
            <th class="num">AMC23</th>
            <th class="num">AIME24</th>
            <th class="num">AIME25</th>
          </tr>
        </thead>
        <tbody></tbody>
      </table>
    </div>
  </div>

  <!-- Charts Row 1 -->
  <div class="grid-2">
    <div class="card">
      <div class="card-header">
        <h2>3. Held-Out Eval Accuracy (%)</h2>
        <span class="card-meta">Base 2K, Base 8K, &amp; RL Runs</span>
      </div>
      <div class="chart-wrap"><canvas id="evalChart"></canvas></div>
    </div>
    <div class="card">
      <div class="card-header">
        <h2>4. Training Reward vs Step</h2>
        <span class="card-meta">Mean batch reward (0.0 &ndash; 1.0)</span>
      </div>
      <div class="chart-wrap"><canvas id="rewardChart"></canvas></div>
    </div>
  </div>

  <!-- Charts Row 2 -->
  <div class="grid-2">
    <div class="card">
      <div class="card-header">
        <h2>5. Mean Response Tokens vs Step</h2>
        <span class="card-meta">Rollout token length trajectory</span>
      </div>
      <div class="chart-wrap"><canvas id="tokensChart"></canvas></div>
    </div>
    <div class="card">
      <div class="card-header">
        <h2>6. Truncation Rate (%) vs Step</h2>
        <span class="card-meta">Fraction hitting max_tokens</span>
      </div>
      <div class="chart-wrap"><canvas id="truncChart"></canvas></div>
    </div>
  </div>

  <!-- Charts Row 3: Async Pipeline Health -->
  <div class="card">
    <div class="card-header">
      <h2>7. Async Pipeline Health &mdash; Policy Lag &amp; Step Time vs Step</h2>
      <span class="card-meta">Solid: Mean Policy Lag (left axis) &middot; Dashed: Step Time in seconds (right axis)</span>
    </div>
    <div class="chart-wrap tall"><canvas id="healthChart"></canvas></div>
  </div>

  <!-- Tinker Server-Side Runs -->
  <div class="card">
    <div class="card-header">
      <h2>8. Tinker Server-Side Runs (Live API)</h2>
      <span class="card-meta" id="tinker-meta">Cached 15s</span>
    </div>
    <div class="table-scroll">
      <table id="tinker-table">
        <thead>
          <tr>
            <th>Training Run ID</th>
            <th>Metadata / Run Name</th>
            <th>Base Model</th>
            <th class="num">LoRA</th>
            <th>Health</th>
            <th>Last Request (UTC)</th>
            <th>Checkpoint</th>
          </tr>
        </thead>
        <tbody></tbody>
      </table>
    </div>
  </div>
</div>

<script>
const STATIC_DATA = __STATIC_DATA_JSON__;
const POLL_INTERVAL_MS = 5000;
const PALETTE = [
  "#60a5fa", "#34d399", "#fbbf24", "#f472b6", "#a78bfa",
  "#38bdf8", "#fb923c", "#4ade80", "#f87171", "#c084fc"
];

let autoRefresh = !STATIC_DATA;
let pollTimer = null;
const charts = {};

function esc(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function algoClass(algo) {
  const k = String(algo || "").toLowerCase();
  return ["grpo", "ppo", "cispo", "gspo", "stable_reinforce"].includes(k)
    ? `algo-${k}`
    : "algo-default";
}

function fmtDeltaHtml(acc, baseAcc) {
  if (typeof acc !== "number" || typeof baseAcc !== "number") return "";
  const d = (acc - baseAcc) * 100;
  const sign = d >= 0 ? "+" : "";
  const cls = d > 0.05 ? "delta-pos" : (d < -0.05 ? "delta-neg" : "muted");
  return ` <span class="${cls}">(${sign}${d.toFixed(1)})</span>`;
}

function fmtEvalCell(s, baseAcc) {
  if (!s) return '<span class="muted">&mdash;</span>';
  const pct = (s.mean_acc * 100).toFixed(1);
  const delta = fmtDeltaHtml(s.mean_acc, baseAcc);
  return `<strong>${pct}%</strong>${delta}<div class="muted">${Math.round(s.avg_tokens)} tok &middot; ${Math.round(s.truncated_rate * 100)}% trunc</div>`;
}

function fmtAge(seconds) {
  if (typeof seconds !== "number" || !isFinite(seconds)) return "";
  if (seconds < 60) return `${Math.round(seconds)}s ago`;
  if (seconds < 3600) return `${Math.round(seconds / 60)}m ago`;
  return `${(seconds / 3600).toFixed(1)}h ago`;
}

function statusBadge(status, ageS) {
  if (status === "RUNNING") {
    return `<span class="badge status-running"><span class="dot pulse" style="width:6px;height:6px;"></span>RUNNING</span><div class="muted">${fmtAge(ageS)}</div>`;
  }
  if (status === "DONE") {
    return `<span class="badge status-done">DONE</span>`;
  }
  return `<span class="badge status-idle">${esc(status)}</span><div class="muted">${fmtAge(ageS)}</div>`;
}

function baseCommonOpts() {
  return {
    responsive: true,
    maintainAspectRatio: false,
    animation: false,
    interaction: { mode: "index", intersect: false },
    plugins: {
      legend: {
        labels: { color: "#cbd5e1", font: { size: 11 }, boxWidth: 12, usePointStyle: true }
      },
      tooltip: {
        backgroundColor: "#0f172a",
        borderColor: "#334155",
        borderWidth: 1,
        titleColor: "#f8fafc",
        bodyColor: "#cbd5e1",
      }
    },
    scales: {
      x: { ticks: { color: "#94a3b8", font: { size: 11 } }, grid: { color: "rgba(148,163,184,0.09)" } },
      y: { ticks: { color: "#94a3b8", font: { size: 11 } }, grid: { color: "rgba(148,163,184,0.09)" } },
    },
  };
}

function upsertChart(id, type, data, options) {
  if (charts[id]) {
    charts[id].data = data;
    charts[id].options = options;
    charts[id].update("none");
  } else {
    charts[id] = new Chart(document.getElementById(id), { type, data, options });
  }
}

function renderDashboard(DATA) {
  const baselines = DATA.baselines || [];
  const runs = DATA.runs || [];

  // 1. Parse baselines
  const base2kMap = {};
  const base8kMap = {};
  const baseTbody = document.querySelector("#baseline-table tbody");
  baseTbody.innerHTML = "";

  if (!baselines.length) {
    baseTbody.innerHTML = '<tr><td colspan="7" class="empty-state">No baseline summary files found yet.</td></tr>';
  } else {
    baselines.forEach(b => {
      const m = {};
      (b.summaries || []).forEach(s => { m[s.benchmark] = s; });
      const tag = b.tag || "";
      if (tag.includes("2048")) Object.assign(base2kMap, m);
      if (tag.includes("8192")) Object.assign(base8kMap, m);
      const budget = tag.includes("8192") ? "8K" : (tag.includes("2048") ? "2K" : "—");
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td class="mono">${esc(tag)}</td>
        <td class="num"><span class="badge algo-default">${budget}</span></td>
        <td class="num">${fmtEvalCell(m.gsm8k)}</td>
        <td class="num">${fmtEvalCell(m.math)}</td>
        <td class="num">${fmtEvalCell(m.amc23)}</td>
        <td class="num">${fmtEvalCell(m.aime24)}</td>
        <td class="num">${fmtEvalCell(m.aime25)}</td>
      `;
      baseTbody.appendChild(tr);
    });
  }

  // 2. KPI Summary Cards
  const activeRuns = runs.filter(r => r.status === "RUNNING").length;
  const doneRuns = runs.filter(r => r.status === "DONE").length;
  const totalStepsDone = runs.reduce((acc, r) => acc + (r.steps ? r.steps.length : 0), 0);
  const totalGroups = runs.reduce((acc, r) => acc + (r.groups_sampled || 0), 0);

  document.getElementById("kpi-active").textContent = `${activeRuns} / ${runs.length}`;
  document.getElementById("kpi-active-sub").textContent =
    `${doneRuns} completed · ${runs.length - activeRuns - doneRuns} idle`;

  document.getElementById("kpi-steps").textContent = String(totalStepsDone);
  document.getElementById("kpi-steps-sub").textContent =
    `${totalGroups.toLocaleString()} rollout groups sampled`;

  ["amc23", "aime24", "aime25"].forEach(bench => {
    const baseAcc = base2kMap[bench]?.mean_acc;
    let bestAcc = null;
    let bestName = null;
    runs.forEach(r => {
      const ev = (r.latest_eval || []).find(e => e.benchmark === bench);
      if (ev && (bestAcc === null || ev.mean_acc > bestAcc)) {
        bestAcc = ev.mean_acc;
        bestName = r.run_name;
      }
    });
    const valEl = document.getElementById(`kpi-${bench}`);
    const subEl = document.getElementById(`kpi-${bench}-sub`);
    if (bestAcc !== null) {
      valEl.innerHTML = `${(bestAcc * 100).toFixed(1)}% <span style="font-size:14px;">${fmtDeltaHtml(bestAcc, baseAcc)}</span>`;
      subEl.textContent = `Best RL: ${bestName}`;
    } else if (typeof baseAcc === "number") {
      valEl.innerHTML = `${(baseAcc * 100).toFixed(1)}%`;
      subEl.textContent = `2K Base (awaiting RL eval)`;
    } else {
      valEl.textContent = "—";
      subEl.textContent = "No eval data yet";
    }
  });

  // 3. Live RL Runs Table
  const runsTbody = document.querySelector("#runs-table tbody");
  runsTbody.innerHTML = "";
  const evalDatasets = [];

  if (Object.keys(base2kMap).length) {
    evalDatasets.push({
      label: "Base (2K)",
      data: ["amc23", "aime24", "aime25"].map(k => base2kMap[k] ? +(base2kMap[k].mean_acc * 100).toFixed(1) : 0),
      backgroundColor: "rgba(148, 163, 184, 0.55)",
      borderColor: "#94a3b8",
      borderWidth: 1,
    });
  }
  if (Object.keys(base8kMap).length) {
    evalDatasets.push({
      label: "Base (8K)",
      data: ["amc23", "aime24", "aime25"].map(k => base8kMap[k] ? +(base8kMap[k].mean_acc * 100).toFixed(1) : 0),
      backgroundColor: "rgba(56, 189, 248, 0.40)",
      borderColor: "#38bdf8",
      borderWidth: 1,
    });
  }

  if (!runs.length) {
    runsTbody.innerHTML = '<tr><td colspan="12" class="empty-state">No RL runs found in <code>results/runs/</code> yet.</td></tr>';
  } else {
    runs.forEach((run, idx) => {
      const evalMap = {};
      (run.latest_eval || []).forEach(e => { evalMap[e.benchmark] = e; });

      const totalStr = run.total_steps ? `${run.current_step} / ${run.total_steps}` : `${run.current_step}`;
      const pct = run.total_steps ? Math.min(100, Math.round((run.current_step / run.total_steps) * 100)) : 100;

      const consoleHref = run.console_url || (run.tinker_run_id ? `https://tinker-console.thinkingmachines.ai/training-runs/${encodeURIComponent(run.tinker_run_id)}` : "");
      const nameHtml = consoleHref
        ? `<a href="${esc(consoleHref)}" target="_blank" rel="noopener" class="mono">${esc(run.run_name)} &#8599;</a>`
        : `<span class="mono">${esc(run.run_name)}</span>`;

      const skipPct = (run.skip0_ratio * 100).toFixed(0);
      const skipDetail = run.groups_sampled ? `${run.groups_zero_var}/${run.groups_sampled}` : "—";

      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td>${nameHtml}${run.tinker_run_id ? `<div class="muted mono">${esc(run.tinker_run_id.slice(0, 18))}…</div>` : ""}</td>
        <td><span class="badge ${algoClass(run.algo)}">${esc(run.algo)}</span></td>
        <td>${statusBadge(run.status, run.age_seconds)}</td>
        <td class="num">
          <div class="prog-wrap">
            <span>${totalStr}</span>
            <div class="prog-bar"><div class="prog-fill" style="width:${pct}%"></div></div>
          </div>
        </td>
        <td class="num"><strong>${run.latest_reward.toFixed(3)}</strong></td>
        <td class="num">${Math.round(run.avg_tokens)}<div class="muted">last ${Math.round(run.latest_tokens)}</div></td>
        <td class="num">${(run.latest_trunc_rate * 100).toFixed(1)}%</td>
        <td class="num">${run.avg_policy_lag.toFixed(2)}</td>
        <td class="num">${skipPct}%<div class="muted">${skipDetail}</div></td>
        <td class="num">${fmtEvalCell(evalMap.amc23, base2kMap.amc23?.mean_acc)}</td>
        <td class="num">${fmtEvalCell(evalMap.aime24, base2kMap.aime24?.mean_acc)}</td>
        <td class="num">${fmtEvalCell(evalMap.aime25, base2kMap.aime25?.mean_acc)}</td>
      `;
      runsTbody.appendChild(tr);

      if (Object.keys(evalMap).length) {
        const c = PALETTE[idx % PALETTE.length];
        evalDatasets.push({
          label: run.run_name,
          data: ["amc23", "aime24", "aime25"].map(k => evalMap[k] ? +(evalMap[k].mean_acc * 100).toFixed(1) : 0),
          backgroundColor: c + "bb",
          borderColor: c,
          borderWidth: 1,
        });
      }
    });
  }

  // 4. Held-out Eval Bar Chart
  const evalOpts = baseCommonOpts();
  evalOpts.scales.y = { ...evalOpts.scales.y, min: 0, max: 100, title: { display: true, text: "Accuracy (%)", color: "#94a3b8" } };
  upsertChart("evalChart", "bar", { labels: ["AMC23", "AIME24", "AIME25"], datasets: evalDatasets }, evalOpts);

  // 5. Line charts over steps
  const maxStep = Math.max(1, ...runs.flatMap(r => (r.steps || []).map(s => s.step || 0)));
  const stepLabels = Array.from({ length: maxStep }, (_, i) => `S${i + 1}`);

  function updateLineChart(id, extractor, yMax, yTitle) {
    const datasets = runs.map((run, idx) => {
      const c = PALETTE[idx % PALETTE.length];
      const byStep = Object.fromEntries((run.steps || []).map(s => [s.step, extractor(s)]));
      return {
        label: run.run_name,
        data: Array.from({ length: maxStep }, (_, i) => byStep[i + 1] ?? null),
        borderColor: c,
        backgroundColor: c + "28",
        borderWidth: 2,
        pointRadius: 3,
        tension: 0.25,
        spanGaps: true,
      };
    });
    const opts = baseCommonOpts();
    opts.scales.y = { ...opts.scales.y, min: 0, title: { display: Boolean(yTitle), text: yTitle || "", color: "#94a3b8" } };
    if (yMax !== undefined) opts.scales.y.max = yMax;
    upsertChart(id, "line", { labels: stepLabels, datasets }, opts);
  }

  updateLineChart("rewardChart", s => +(s.mean_reward ?? 0).toFixed(3), 1.0, "Reward");
  updateLineChart("tokensChart", s => Math.round(s.mean_tokens ?? 0), undefined, "Tokens");
  updateLineChart("truncChart", s => +((s.trunc_rate ?? 0) * 100).toFixed(1), 100, "Truncated (%)");

  // 6. Async Pipeline Health Chart (Dual Axis: Policy Lag & Step Time)
  const healthDatasets = [];
  runs.forEach((run, idx) => {
    const c = PALETTE[idx % PALETTE.length];
    const lagByStep = Object.fromEntries((run.steps || []).map(s => [s.step, +(s.mean_policy_lag ?? 0).toFixed(2)]));
    const dtByStep = Object.fromEntries((run.steps || []).map(s => [s.step, +(s.step_time_s ?? 0).toFixed(1)]));
    healthDatasets.push({
      label: `${run.run_name} (lag)`,
      data: Array.from({ length: maxStep }, (_, i) => lagByStep[i + 1] ?? null),
      borderColor: c,
      backgroundColor: c + "22",
      borderWidth: 2,
      pointRadius: 3,
      tension: 0.25,
      spanGaps: true,
      yAxisID: "y",
    });
    healthDatasets.push({
      label: `${run.run_name} (step s)`,
      data: Array.from({ length: maxStep }, (_, i) => dtByStep[i + 1] ?? null),
      borderColor: c,
      backgroundColor: "transparent",
      borderWidth: 1.8,
      borderDash: [5, 4],
      pointRadius: 2.5,
      tension: 0.25,
      spanGaps: true,
      yAxisID: "y1",
    });
  });
  const healthOpts = baseCommonOpts();
  healthOpts.scales = {
    x: healthOpts.scales.x,
    y: {
      type: "linear",
      position: "left",
      min: 0,
      ticks: { color: "#94a3b8", font: { size: 11 } },
      grid: { color: "rgba(148,163,184,0.09)" },
      title: { display: true, text: "Policy Lag (versions)", color: "#93c5fd" },
    },
    y1: {
      type: "linear",
      position: "right",
      min: 0,
      ticks: { color: "#94a3b8", font: { size: 11 } },
      grid: { drawOnChartArea: false },
      title: { display: true, text: "Step Time (s)", color: "#fcd34d" },
    },
  };
  upsertChart("healthChart", "line", { labels: stepLabels, datasets: healthDatasets }, healthOpts);

  // 7. Tinker Server-Side Runs Table
  const tinker = DATA.tinker || {};
  const tinkerMeta = document.getElementById("tinker-meta");
  const tinkerTbody = document.querySelector("#tinker-table tbody");
  tinkerTbody.innerHTML = "";

  if (!tinker.available) {
    tinkerMeta.textContent = tinker.error ? `Unavailable: ${tinker.error}` : "Unavailable";
    tinkerTbody.innerHTML = `<tr><td colspan="7" class="empty-state">Tinker server-side run list unavailable (${esc(tinker.error || "offline")}). Local metrics continue updating normally.</td></tr>`;
  } else {
    const truns = tinker.runs || [];
    tinkerMeta.textContent = `${truns.length} recent server runs · cached 15s`;
    if (!truns.length) {
      tinkerTbody.innerHTML = '<tr><td colspan="7" class="empty-state">No Tinker server runs returned.</td></tr>';
    } else {
      truns.slice(0, 12).forEach(tr => {
        const meta = tr.user_metadata || {};
        const metaLabel = meta.run_name
          ? `<span class="mono">${esc(meta.run_name)}</span> ${meta.algo ? `<span class="badge ${algoClass(meta.algo)}">${esc(meta.algo)}</span>` : ""}`
          : '<span class="muted">&mdash;</span>';
        const health = tr.corrupted
          ? '<span class="badge status-failed">FAILED</span>'
          : '<span class="badge status-running">OK</span>';
        const ckpt = tr.last_checkpoint
          ? `<span class="mono">${esc(typeof tr.last_checkpoint === "object" ? (tr.last_checkpoint.checkpoint_id || JSON.stringify(tr.last_checkpoint)) : tr.last_checkpoint)}</span>`
          : '<span class="muted">&mdash;</span>';
        const reqTime = (tr.last_request_time || "").replace("+00:00", "Z").slice(0, 19);
        const row = document.createElement("tr");
        row.innerHTML = `
          <td class="mono">${esc(tr.training_run_id)}</td>
          <td>${metaLabel}</td>
          <td class="mono">${esc(tr.base_model || "—")}</td>
          <td class="num">${tr.is_lora ? `r=${esc(tr.lora_rank)}` : "Full"}</td>
          <td>${health}</td>
          <td class="mono muted">${esc(reqTime || "—")}</td>
          <td>${ckpt}</td>
        `;
        tinkerTbody.appendChild(row);
      });
    }
  }

  // Timestamp
  const ts = DATA.generated_at ? new Date(DATA.generated_at) : new Date();
  document.getElementById("last-updated").textContent = `Updated ${ts.toLocaleTimeString()}`;
}

function setPillState(mode, text) {
  const pill = document.getElementById("live-pill");
  const dot = document.getElementById("live-dot");
  const label = document.getElementById("live-label");
  pill.className = "live-pill" + (mode ? ` ${mode}` : "");
  dot.className = mode ? "dot" : "dot pulse";
  label.textContent = text;
}

async function fetchAndRender() {
  if (STATIC_DATA) {
    renderDashboard(STATIC_DATA);
    return;
  }
  try {
    const resp = await fetch("/api/data", { cache: "no-store" });
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    const data = await resp.json();
    renderDashboard(data);
    if (autoRefresh) {
      setPillState("", "LIVE · 5s");
    } else {
      setPillState("paused", "PAUSED");
    }
  } catch (err) {
    setPillState("error", "OFFLINE");
    document.getElementById("last-updated").textContent = `Error: ${err.message}`;
  }
}

function startPolling() {
  if (pollTimer) clearInterval(pollTimer);
  if (!STATIC_DATA && autoRefresh) {
    pollTimer = setInterval(fetchAndRender, POLL_INTERVAL_MS);
  }
}

document.getElementById("toggle-btn").addEventListener("click", () => {
  if (STATIC_DATA) return;
  autoRefresh = !autoRefresh;
  document.getElementById("toggle-btn").textContent = autoRefresh ? "Pause" : "Resume";
  if (autoRefresh) {
    setPillState("", "LIVE · 5s");
    fetchAndRender();
    startPolling();
  } else {
    if (pollTimer) clearInterval(pollTimer);
    setPillState("paused", "PAUSED");
  }
});

document.getElementById("refresh-btn").addEventListener("click", () => {
  fetchAndRender();
});

if (STATIC_DATA) {
  setPillState("static", "STATIC SNAPSHOT");
  document.getElementById("toggle-btn").style.display = "none";
  document.getElementById("refresh-btn").style.display = "none";
  renderDashboard(STATIC_DATA);
} else {
  fetchAndRender();
  startPolling();
}
</script>
</body>
</html>
"""


def render_dashboard_html(static_data: dict[str, Any] | None = None) -> str:
    payload = "null" if static_data is None else json.dumps(static_data, indent=2)
    return DASHBOARD_HTML.replace("__STATIC_DATA_JSON__", payload)


def make_handler(root: Path, tinker_cache_ttl: float) -> type[BaseHTTPRequestHandler]:
    class DashboardHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            # Concise access logging to stdout
            ts = datetime.now().strftime("%H:%M:%S")
            print(f"[{ts}] {self.address_string()} {format % args}", flush=True)

        def _send_bytes(self, body: bytes, content_type: str, status: int = HTTPStatus.OK) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path

            if path in ("/", "/index.html"):
                html = render_dashboard_html(static_data=None).encode("utf-8")
                self._send_bytes(html, "text/html; charset=utf-8")
                return

            if path == "/api/data":
                try:
                    data = collect_dashboard_data(
                        root=root,
                        include_tinker=True,
                        tinker_cache_ttl=tinker_cache_ttl,
                    )
                    body = json.dumps(data).encode("utf-8")
                    self._send_bytes(body, "application/json; charset=utf-8")
                except Exception as exc:
                    err = json.dumps({"error": str(exc)}).encode("utf-8")
                    self._send_bytes(err, "application/json; charset=utf-8", HTTPStatus.INTERNAL_SERVER_ERROR)
                return

            if path == "/healthz":
                self._send_bytes(b'{"status":"ok"}', "application/json; charset=utf-8")
                return

            self._send_bytes(b"Not Found", "text/plain; charset=utf-8", HTTPStatus.NOT_FOUND)

    return DashboardHandler


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Live Web Dashboard Server for Tinker Math RL.")
    p.add_argument("--host", default="0.0.0.0", help="Bind address (default: 0.0.0.0)")
    p.add_argument("--port", type=int, default=8765, help="Port to listen on (default: 8765)")
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="Project root directory")
    p.add_argument(
        "--tinker-cache-ttl",
        type=float,
        default=15.0,
        help="Cache TTL in seconds for `tinker run list` (default: 15)",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    handler = make_handler(args.root, args.tinker_cache_ttl)
    server = ThreadingHTTPServer((args.host, args.port), handler)
    server.daemon_threads = True
    print(
        f"Tinker Math RL Dashboard listening on http://127.0.0.1:{args.port} "
        f"(bound {args.host}:{args.port}, root={args.root})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down dashboard server.", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
