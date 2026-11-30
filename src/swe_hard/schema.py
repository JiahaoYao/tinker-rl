"""Dataclasses for Hard Multi-File SWE-Agent Repository Blueprints."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class HardTaskSpec:
    """One hard multi-file SWE task derived from a gold HardRepoBlueprint.

    Mutations revert/break 2-4 interacting regions across 2-4 files so that:
      1. Visible `tests/test_smoke.py` STILL PASSES (green) on the initial repo!
      2. Hidden tests (`repo.hidden_tests` + `extra_hidden_tests`) FAIL on initial repo!
      3. Gold patch restores 100% pass on hidden tests!
    """

    task_id: str
    kind: str  # "compound_bug" | "feature_impl" | "refactor_spec"
    category: str
    title: str
    description: str
    mutations: tuple[tuple[str, str, str], ...]
    extra_hidden_tests: dict[str, str] = field(default_factory=dict)
    smoke_must_pass: bool = True


@dataclass(frozen=True)
class HardRepoBlueprint:
    """Gold multi-file Python repository (6-8 source files + smoke tests + hidden tests)."""

    repo_id: str
    split: str  # "train" | "test"
    summary: str
    files: dict[str, str]
    hidden_tests: dict[str, str]
    tasks: tuple[HardTaskSpec, ...] = field(default_factory=tuple)
