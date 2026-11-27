"""Generate a self-contained static HTML dashboard snapshot for Tinker Math RL experiments.

Reads:
  - results/baseline_*_summary.json
  - results/runs/*/train_metrics.jsonl
  - results/runs/*/run_summary.json
Writes:
  - results/dashboard.html
"""

from __future__ import annotations

import argparse
from pathlib import Path

from dashboard_server import DEFAULT_ROOT, collect_dashboard_data, render_dashboard_html


def main() -> None:
    p = argparse.ArgumentParser(description="Export static HTML dashboard snapshot.")
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    p.add_argument("--include-tinker", action="store_true", help="Also snapshot `tinker run list`")
    args = p.parse_args()

    data = collect_dashboard_data(root=args.root, include_tinker=args.include_tinker)
    html = render_dashboard_html(static_data=data)
    out_path = args.root / "results" / "dashboard.html"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    print(
        f"Generated static HTML snapshot: {out_path} "
        f"({len(data['baselines'])} baselines, {len(data['runs'])} runs)"
    )


if __name__ == "__main__":
    main()
