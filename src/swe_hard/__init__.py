"""Hard SWE-Agent multi-file repository blueprint registry (0% train/test overlap)."""

from __future__ import annotations

from swe_hard.repo_git_vcs import REPO_GIT_VCS
from swe_hard.repo_graphql_lite import REPO_GRAPHQL_LITE
from swe_hard.repo_mvcc_db import REPO_MVCC_DB
from swe_hard.repo_workflow_actor import REPO_WORKFLOW_ACTOR
from swe_hard.schema import HardRepoBlueprint


def get_test_blueprints() -> list[HardRepoBlueprint]:
    """4 completely held-out eval repos (10 hard tasks each = 40 held-out test tasks)."""
    return [
        REPO_MVCC_DB,
        REPO_GIT_VCS,
        REPO_GRAPHQL_LITE,
        REPO_WORKFLOW_ACTOR,
    ]


def get_train_blueprints() -> list[HardRepoBlueprint]:
    """10 multi-file train repos (18 hard tasks each = 180 train tasks)."""
    bps: list[HardRepoBlueprint] = []
    for mod_name, attr in (
        ("swe_hard.repo_sql_engine", "REPO_SQL_ENGINE"),
        ("swe_hard.repo_http_server", "REPO_HTTP_SERVER"),
        ("swe_hard.repo_semver_solver", "REPO_SEMVER_SOLVER"),
        ("swe_hard.repo_dag_scheduler", "REPO_DAG_SCHEDULER"),
        ("swe_hard.repo_template_engine", "REPO_TEMPLATE_ENGINE"),
        ("swe_hard.repo_dataframe", "REPO_DATAFRAME"),
        ("swe_hard.repo_regex_engine", "REPO_REGEX_ENGINE"),
        ("swe_hard.repo_orderbook", "REPO_ORDERBOOK"),
        ("swe_hard.repo_spreadsheet", "REPO_SPREADSHEET"),
        ("swe_hard.repo_bytecode_vm", "REPO_BYTECODE_VM"),
    ):
        try:
            mod = __import__(mod_name, fromlist=[attr])
            bps.append(getattr(mod, attr))
        except ImportError:
            pass
    return bps
