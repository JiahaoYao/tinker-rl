"""Run a side-by-side multi-algorithm RL benchmark suite on Tinker (free Inkling-2-Mini)
and print/save a comparison markdown table.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def load_baseline(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    with open(path) as f:
        data = json.load(f)
    return {s["benchmark"]: s for s in data.get("summaries", [])}


def summarize_runs(runs_dir: Path, baseline_2k_path: Path, baseline_8k_path: Path) -> str:
    b2k = load_baseline(baseline_2k_path)
    b8k = load_baseline(baseline_8k_path)

    lines = [
        "# Tinker Math RL Benchmark Comparison (`thinkingmachines/Inkling-2-Mini:peft:65536:free`)",
        "",
        "## Baselines",
        "",
        "| Setting | AMC23 (n=30) | AIME24 (n=30) | AIME25 (n=30) |",
        "|---|---:|---:|---:|",
    ]

    def _fmt(bmap: dict, k: str) -> str:
        if k not in bmap:
            return "—"
        s = bmap[k]
        return f"{s['mean_acc']*100:.1f}% ({s['avg_tokens']:.0f} tok, {s['truncated_rate']*100:.0f}% trunc)"

    lines.append(
        f"| Base (`max_tokens=2048`, `effort=0.25`) | {_fmt(b2k, 'amc23')} | {_fmt(b2k, 'aime24')} | {_fmt(b2k, 'aime25')} |"
    )
    if b8k:
        lines.append(
            f"| Base (`max_tokens=8192`, `effort=0.25`) | {_fmt(b8k, 'amc23')} | {_fmt(b8k, 'aime24')} | {_fmt(b8k, 'aime25')} |"
        )

    lines.extend(
        [
            "",
            "## Post-Training Runs (Evaluated at `max_tokens=2048`, `effort=0.25`)",
            "",
            "| Run / Algo | Steps | Final Train Reward | Avg Lag | AMC23 | AIME24 | AIME25 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )

    if runs_dir.exists():
        for run_dir in sorted(runs_dir.iterdir()):
            metrics_file = run_dir / "train_metrics.jsonl"
            if not metrics_file.exists():
                continue
            rows = [json.loads(line) for line in metrics_file.read_text().splitlines() if line.strip()]
            if not rows:
                continue
            last = rows[-1]
            eval_map = {e["benchmark"]: e for e in last.get("eval", [])}
            avg_lag = sum(r.get("mean_policy_lag", 0.0) for r in rows) / len(rows)
            lines.append(
                f"| `{run_dir.name}` (`{last['algo']}`) | {last['step']} | {last['mean_reward']:.3f} | "
                f"{avg_lag:.2f} | {_fmt(eval_map, 'amc23')} | {_fmt(eval_map, 'aime24')} | {_fmt(eval_map, 'aime25')} |"
            )

    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--algos", nargs="+", default=["grpo", "gspo", "stable_reinforce"])
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--groups-per-step", type=int, default=4)
    p.add_argument("--group-size", type=int, default=8)
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--num-workers", type=int, default=6)
    p.add_argument("--eval-every", type=int, default=12)
    p.add_argument("--summarize-only", action="store_true")
    args = p.parse_args()

    root = Path("/home/jimmy/Documents/Github/tinker-math-rl")
    runs_dir = root / "results" / "runs"

    if not args.summarize_only:
        for algo in args.algos:
            run_name = f"{algo}_s{args.steps}_g{args.group_size}_tok{args.max_tokens}"
            cmd = [
                sys.executable,
                str(root / "src" / "async_trainer.py"),
                "--run-name",
                run_name,
                "--algo",
                algo,
                "--steps",
                str(args.steps),
                "--groups-per-step",
                str(args.groups_per_step),
                "--group-size",
                str(args.group_size),
                "--max-tokens",
                str(args.max_tokens),
                "--lr",
                str(args.lr),
                "--num-workers",
                str(args.num_workers),
                "--eval-every",
                str(args.eval_every),
            ]
            print(f"\n>>> Launching {run_name}: {' '.join(cmd)}")
            subprocess.run(cmd, check=True)

    report = summarize_runs(
        runs_dir=runs_dir,
        baseline_2k_path=root / "results" / "baseline_eff025_tok2048_summary.json",
        baseline_8k_path=root / "results" / "baseline_eff025_tok8192_summary.json",
    )
    report_path = root / "results" / "comparison.md"
    report_path.write_text(report)
    print(f"\nWrote comparison report to {report_path}:\n")
    print(report)


if __name__ == "__main__":
    main()
