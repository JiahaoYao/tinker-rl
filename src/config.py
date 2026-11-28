"""YAML experiment configuration loader with CLI override support."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import yaml


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Config file not found: {p}")
    data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"YAML config must be a mapping, got {type(data).__name__}")
    return data


def apply_yaml_defaults(
    parser: argparse.ArgumentParser,
    argv: list[str] | None = None,
) -> argparse.Namespace:
    """Parse `--config <yaml>` first, apply YAML keys as defaults, then parse full CLI args."""
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", default=None)
    pre_args, _ = pre.parse_known_args(argv)

    if pre_args.config:
        cfg = load_yaml_config(pre_args.config)
        # Convert hyphenated keys to underscore destinations
        normalized = {k.replace("-", "_"): v for k, v in cfg.items()}
        valid_dests = {a.dest for a in parser._actions}
        unknown = [k for k in normalized if k not in valid_dests]
        if unknown:
            raise ValueError(f"Unknown keys in {pre_args.config}: {unknown}")
        parser.set_defaults(**normalized)

    return parser.parse_args(argv)
