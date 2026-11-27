"""Sync existing local `train_metrics.jsonl` runs to Weights & Biases without interrupting live training.

Can be run once (backfill) or with `--watch` to tail live JSONL files into W&B in real time.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import wandb


def record_to_wandb_payload(rec: dict) -> dict[str, float]:
    payload: dict[str, float] = {
        "train/raw_reward": float(rec.get("mean_reward", 0.0)),
        "train/filtered_reward": float(rec.get("filtered_reward", rec.get("mean_reward", 0.0))),
        "train/mean_tokens": float(rec.get("mean_tokens", 0.0)),
        "train/trunc_rate": float(rec.get("trunc_rate", 0.0)),
        "train/policy_lag": float(rec.get("mean_policy_lag", 0.0)),
        "train/queue_size": float(rec.get("queue_size", 0.0)),
        "train/groups_sampled": float(rec.get("groups_sampled", 0.0)),
        "train/groups_all_correct": float(rec.get("groups_all_correct", 0.0)),
        "train/groups_all_wrong": float(rec.get("groups_all_wrong", 0.0)),
        "train/step_time_s": float(rec.get("step_time_s", 0.0)),
    }
    for k, v in (rec.get("tinker_metrics") or {}).items():
        try:
            payload[f"tinker/{k}"] = float(v)
        except Exception:
            pass
    for e in rec.get("eval") or []:
        b = e["benchmark"]
        payload[f"eval/{b}_acc"] = float(e["mean_acc"])
        payload[f"eval/{b}_tokens"] = float(e["avg_tokens"])
        payload[f"eval/{b}_trunc"] = float(e["truncated_rate"])
    return payload


def sync_run(run_dir: Path, project: str) -> str | None:
    metrics_path = run_dir / "train_metrics.jsonl"
    if not metrics_path.exists():
        return None
    rows = [json.loads(l) for l in metrics_path.read_text().splitlines() if l.strip()]
    if not rows:
        return None

    summary_path = run_dir / "run_summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    run_id = f"sync-{run_dir.name}"
    algo = rows[-1].get("algo", "unknown")

    run = wandb.init(
        project=project,
        id=run_id,
        name=run_dir.name,
        resume="allow",
        config=summary.get("args", {"algo": algo, "run_name": run_dir.name}),
        tags=[algo, "tinker", "synced"],
        reinit="finish_previous",
    )
    for rec in rows:
        run.log(record_to_wandb_payload(rec), step=int(rec["step"]))
    url = run.url
    run.finish()
    return url


def main() -> None:
    p = argparse.ArgumentParser(description="Sync Tinker Math RL JSONL runs to W&B.")
    p.add_argument("--runs-dir", default="/home/jimmy/Documents/Github/tinker-math-rl/results/runs")
    p.add_argument("--project", default="tinker-math-rl")
    p.add_argument("--watch", action="store_true", help="Keep polling every 30s to push new steps.")
    args = p.parse_args()

    runs_dir = Path(args.runs_dir)
    while True:
        for run_dir in sorted(runs_dir.iterdir()):
            if run_dir.is_dir():
                url = sync_run(run_dir, args.project)
                if url:
                    print(f"Synced {run_dir.name} -> {url}")
        if not args.watch:
            break
        time.sleep(30)


if __name__ == "__main__":
    main()
