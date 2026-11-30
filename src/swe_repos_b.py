"""Multi-File Python Repo Blueprints (Part B: Repos 8-12 Train + Repos 13-14 Held-Out Eval).

Repos 8-12 (Train Split, 21 bugs each = 105 tasks):
  8. `dataframe_lite`: CSV/tabular dataframe engine (schema inference, filter, groupby, join, sort)
  9. `orderbook`: Financial limit orderbook & double-entry ledger (price-time priority, partial fills, VWAP)
  10. `fsm_lexer`: Finite state machine + glob/regex compiler + longest-match lexer
  11. `semver_pkg`: SemVer 2.0 parser/comparator + constraint solver + lockfile resolver
  12. `rate_limiter`: Token bucket + sliding window + circuit breaker + exponential retry

Repos 13-14 (Completely Held-Out Eval Split, 20 bugs each = 40 eval tasks, 0% overlap with Train):
  13. `kv_wal_store`: Write-ahead-log transactional KV store with snapshots, rollback, compaction, TTL
  14. `event_bus`: Pub/sub event broker with topic wildcards (*, #), DLQ, retry/ack, replay, consumer groups
"""

from __future__ import annotations

from swe_repos_a import BugSpec, RepoBlueprint


# ===========================================================================
# REPO 8: dataframe_lite (CSV/tabular dataframe engine)
# ===========================================================================
_REPO_DATAFRAME_LITE = RepoBlueprint(
    repo_id="dataframe_lite",
    split="train",
    summary="Tabular DataFrame engine with CSV parsing, type inference, filtering, groupby, joins, and sorting",
    files={
        "dflite/__init__.py": (
            "from .io_csv import parse_csv, infer_value\n"
            "from .frame import DataFrame\n"
            "from .groupby import GroupBy\n"
            "from .join import merge_frames\n\n"
            "__all__ = ['parse_csv', 'infer_value', 'DataFrame', 'GroupBy', 'merge_frames']\n"
        ),
        "dflite/io_csv.py": '''from __future__ import annotations
import csv
import io
from typing import Any


def infer_value(raw: str) -> Any:
    s = raw.strip()
    if s == "" or s.lower() in ("null", "none", "na"):
        return None
    if s.lower() == "true":
        return True
    if s.lower() == "false":
        return False
    try:
        if (s.startswith(("-", "+")) and s[1:].isdigit()) or s.isdigit():
            return int(s)
        return float(s)
    except ValueError:
        return s


def parse_csv(text: str, *, infer_types: bool = True) -> tuple[list[str], list[dict[str, Any]]]:
    reader = csv.reader(io.StringIO(text.strip()))
    rows_raw = list(reader)
    if not rows_raw:
        return [], []
    headers = [h.strip() for h in rows_raw[0]]
    rows: list[dict[str, Any]] = []
    for raw in rows_raw[1:]:
        if not any(cell.strip() for cell in raw):
            continue
        if len(raw) != len(headers):
            raise ValueError(f"Row length {len(raw)} != header length {len(headers)}")
        row = {
            h: (infer_value(v) if infer_types else v.strip())
            for h, v in zip(headers, raw, strict=True)
        }
        rows.append(row)
    return headers, rows
''',
        "dflite/frame.py": '''from __future__ import annotations
from typing import Any, Callable
from .io_csv import parse_csv


class DataFrame:
    def __init__(self, columns: list[str], rows: list[dict[str, Any]]) -> None:
        self.columns = list(columns)
        self.rows = [{c: r.get(c) for c in self.columns} for r in rows]

    @classmethod
    def from_csv(cls, text: str, *, infer_types: bool = True) -> DataFrame:
        cols, rows = parse_csv(text, infer_types=infer_types)
        return cls(cols, rows)

    def __len__(self) -> int:
        return len(self.rows)

    def select(self, cols: list[str]) -> DataFrame:
        for c in cols:
            if c not in self.columns:
                raise KeyError(f"Unknown column: {c}")
        return DataFrame(cols, [{c: r[c] for c in cols} for r in self.rows])

    def filter(self, predicate: Callable[[dict[str, Any]], bool]) -> DataFrame:
        return DataFrame(self.columns, [dict(r) for r in self.rows if predicate(r)])

    def with_column(self, name: str, fn: Callable[[dict[str, Any]], Any]) -> DataFrame:
        cols = self.columns if name in self.columns else self.columns + [name]
        new_rows = []
        for r in self.rows:
            nr = dict(r)
            nr[name] = fn(r)
            new_rows.append(nr)
        return DataFrame(cols, new_rows)

    def dropna(self, subset: list[str] | None = None) -> DataFrame:
        check_cols = subset if subset is not None else self.columns
        kept = [dict(r) for r in self.rows if all(r.get(c) is not None for c in check_cols)]
        return DataFrame(self.columns, kept)

    def fillna(self, values: dict[str, Any]) -> DataFrame:
        out = []
        for r in self.rows:
            nr = dict(r)
            for k, v in values.items():
                if k in nr and nr[k] is None:
                    nr[k] = v
            out.append(nr)
        return DataFrame(self.columns, out)

    def sort_values(self, by: str | list[str], *, ascending: bool = True) -> DataFrame:
        keys = [by] if isinstance(by, str) else list(by)
        for k in keys:
            if k not in self.columns:
                raise KeyError(f"Unknown sort column: {k}")
        non_null = [dict(r) for r in self.rows if all(r[k] is not None for k in keys)]
        has_null = [dict(r) for r in self.rows if any(r[k] is None for k in keys)]
        non_null.sort(key=lambda r: tuple(r[k] for k in keys), reverse=not ascending)
        return DataFrame(self.columns, non_null + has_null)

    def groupby(self, by: str | list[str]) -> "GroupBy":
        from .groupby import GroupBy
        return GroupBy(self, [by] if isinstance(by, str) else list(by))
''',
        "dflite/groupby.py": '''from __future__ import annotations
from typing import Any
from .frame import DataFrame


class GroupBy:
    def __init__(self, df: DataFrame, by: list[str]) -> None:
        for col in by:
            if col not in df.columns:
                raise KeyError(f"Unknown groupby column: {col}")
        self.df = df
        self.by = list(by)

    def agg(self, spec: dict[str, str]) -> DataFrame:
        groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
        for r in self.df.rows:
            key = tuple(r[c] for c in self.by)
            groups.setdefault(key, []).append(r)

        out_cols = list(self.by) + list(spec.keys())
        out_rows: list[dict[str, Any]] = []
        for key, grp in groups.items():
            row: dict[str, Any] = {c: v for c, v in zip(self.by, key, strict=True)}
            for col, op in spec.items():
                vals = [r[col] for r in grp if r[col] is not None]
                if op == "count":
                    row[col] = len(vals)
                elif not vals:
                    row[col] = None
                elif op == "sum":
                    row[col] = sum(vals)
                elif op == "mean":
                    row[col] = sum(vals) / len(vals)
                elif op == "min":
                    row[col] = min(vals)
                elif op == "max":
                    row[col] = max(vals)
                else:
                    raise ValueError(f"Unsupported agg op: {op}")
            out_rows.append(row)
        return DataFrame(out_cols, out_rows)
''',
        "dflite/join.py": '''from __future__ import annotations
from typing import Any
from .frame import DataFrame


def merge_frames(
    left: DataFrame,
    right: DataFrame,
    *,
    on: str,
    how: str = "inner",
    suffixes: tuple[str, str] = ("_x", "_y"),
) -> DataFrame:
    if how not in ("inner", "left"):
        raise ValueError(f"Unsupported join type: {how}")
    if on not in left.columns or on not in right.columns:
        raise KeyError(f"Join key {on!r} must exist in both DataFrames")

    overlap = (set(left.columns) & set(right.columns)) - {on}
    left_map = {c: (f"{c}{suffixes[0]}" if c in overlap else c) for c in left.columns}
    right_map = {c: (f"{c}{suffixes[1]}" if c in overlap else c) for c in right.columns if c != on}
    out_cols = [left_map[c] for c in left.columns] + [right_map[c] for c in right.columns if c != on]

    right_index: dict[Any, list[dict[str, Any]]] = {}
    for rr in right.rows:
        k = rr[on]
        if k is not None:
            right_index.setdefault(k, []).append(rr)

    out_rows: list[dict[str, Any]] = []
    for lr in left.rows:
        k = lr[on]
        matches = right_index.get(k, []) if k is not None else []
        if matches:
            for rr in matches:
                row = {left_map[c]: lr[c] for c in left.columns}
                for c, out_c in right_map.items():
                    row[out_c] = rr[c]
                out_rows.append(row)
        elif how == "left":
            row = {left_map[c]: lr[c] for c in left.columns}
            for out_c in right_map.values():
                row[out_c] = None
            out_rows.append(row)

    return DataFrame(out_cols, out_rows)
''',
        "tests/test_smoke.py": '''from dflite import DataFrame


def test_smoke():
    df = DataFrame.from_csv("a,b\\n1,2\\n")
    assert len(df) == 1 and df.rows[0] == {"a": 1, "b": 2}
''',
    },
    hidden_tests={
        "tests/test_hidden.py": '''import pytest
from dflite import DataFrame, merge_frames


def test_csv_parsing_and_inference():
    csv_txt = 'id,name,score,active\\n1,"Alice, A.",9.5,true\\n2,Bob,NA,false\\n3,Cara,-5,null\\n'
    df = DataFrame.from_csv(csv_txt)
    assert len(df) == 3
    assert df.rows[0] == {"id": 1, "name": "Alice, A.", "score": 9.5, "active": True}
    assert df.rows[1]["score"] is None and df.rows[1]["active"] is False
    assert df.rows[2]["score"] == -5 and type(df.rows[2]["score"]) is int and df.rows[2]["active"] is None
    with pytest.raises(ValueError):
        DataFrame.from_csv("a,b\\n1\\n")


def test_filter_select_fillna_dropna_sort():
    df = DataFrame(["k", "v"], [{"k": "b", "v": 2}, {"k": "a", "v": None}, {"k": "c", "v": 0}])
    assert len(df.dropna(["v"])) == 2
    assert len(df.dropna()) == 2
    assert len(df.filter(lambda r: r["k"] == "b")) == 1
    with pytest.raises(KeyError):
        df.select(["missing_col"])
    filled = df.fillna({"v": 9})
    assert [r["v"] for r in filled.rows] == [2, 9, 0]
    assert df.rows[1]["v"] is None  # immutability check
    sorted_asc = df.sort_values("v", ascending=True)
    assert [r["v"] for r in sorted_asc.rows] == [0, 2, None]
    sorted_desc = df.sort_values("v", ascending=False)
    assert [r["v"] for r in sorted_desc.rows] == [2, 0, None]
    wc = filled.with_column("v2", lambda r: r["v"] * 10)
    assert wc.columns == ["k", "v", "v2"] and wc.rows[0]["v2"] == 20
    wc_ow = filled.with_column("v", lambda r: r["v"] + 1)
    assert wc_ow.columns == ["k", "v"]


def test_groupby_aggregations():
    df = DataFrame(["dept", "sal"], [
        {"dept": "eng", "sal": 100},
        {"dept": "eng", "sal": 200},
        {"dept": "eng", "sal": None},
        {"dept": "hr", "sal": 80},
    ])
    g = df.groupby("dept").agg({"sal": "mean"}).sort_values("dept")
    assert g.rows == [{"dept": "eng", "sal": 150.0}, {"dept": "hr", "sal": 80.0}]
    g_cnt = df.groupby("dept").agg({"sal": "count"}).sort_values("dept")
    assert g_cnt.rows == [{"dept": "eng", "sal": 2}, {"dept": "hr", "sal": 1}]
    g_min = df.groupby("dept").agg({"sal": "min"}).sort_values("dept")
    g_max = df.groupby("dept").agg({"sal": "max"}).sort_values("dept")
    assert g_min.rows[0]["sal"] == 100 and g_max.rows[0]["sal"] == 200
    with pytest.raises(ValueError):
        df.groupby("dept").agg({"sal": "median"})


def test_merge_inner_left_suffixes_and_null_keys():
    left = DataFrame(["id", "val"], [{"id": 1, "val": "L1"}, {"id": 2, "val": "L2"}, {"id": None, "val": "LN"}])
    right = DataFrame(["id", "val"], [{"id": 1, "val": "R1"}, {"id": None, "val": "RN"}])
    inner = merge_frames(left, right, on="id", how="inner")
    assert inner.columns == ["id", "val_x", "val_y"]
    assert inner.rows == [{"id": 1, "val_x": "L1", "val_y": "R1"}]
    ljoin = merge_frames(left, right, on="id", how="left")
    assert len(ljoin) == 3
    assert ljoin.rows[1] == {"id": 2, "val_x": "L2", "val_y": None}
    assert ljoin.rows[2] == {"id": None, "val_x": "LN", "val_y": None}
    with pytest.raises(ValueError):
        merge_frames(left, right, on="id", how="outer")
'''
    },
    bugs=(
        BugSpec("df_01_na_literal", "edge_case", "infer_value fails to parse 'NA' as None",
                "CSV cells containing 'NA' stay string 'NA' instead of None.", (("dflite/io_csv.py", 'if s == "" or s.lower() in ("null", "none", "na"):', 'if s == "" or s.lower() in ("null", "none"):'),)),
        BugSpec("df_02_neg_int", "logic_bug", "Negative integers inferred as floats",
                "infer_value('-5') returns -5.0 instead of int -5.", (("dflite/io_csv.py", 'if (s.startswith(("-", "+")) and s[1:].isdigit()) or s.isdigit():', 'if s.isdigit():'),)),
        BugSpec("df_03_csv_split_bug", "edge_case", "parse_csv splits quoted commas incorrectly",
                "Quoted CSV fields like '\"Alice, A.\"' are split into two columns.", (("dflite/io_csv.py", "reader = csv.reader(io.StringIO(text.strip()))\n    rows_raw = list(reader)", 'rows_raw = [ln.split(",") for ln in text.strip().splitlines()]'),)),
        BugSpec("df_04_csv_row_len", "validation_bug", "Mismatched CSV row length does not raise ValueError",
                "Short CSV rows silently drop columns instead of raising ValueError.", (
                    ("dflite/io_csv.py", 'if len(raw) != len(headers):\n            raise ValueError(f"Row length {len(raw)} != header length {len(headers)}")', 'if False:\n            raise ValueError("len")'),
                    ("dflite/io_csv.py", "for h, v in zip(headers, raw, strict=True)", "for h, v in zip(headers, raw)"),
                )),
        BugSpec("df_05_fillna_mutates", "state_mutation", "fillna mutates original DataFrame rows in place",
                "Calling fillna modifies self.rows on the original DataFrame.", (("dflite/frame.py", "def fillna(self, values: dict[str, Any]) -> DataFrame:\n        out = []\n        for r in self.rows:\n            nr = dict(r)", "def fillna(self, values: dict[str, Any]) -> DataFrame:\n        out = []\n        for r in self.rows:\n            nr = r"),)),
        BugSpec("df_06_fillna_overwrites_zero", "edge_case", "fillna overwrites falsy non-null values like 0 or False",
                "fillna replaces 0 with fill value instead of only replacing None.", (("dflite/frame.py", "if k in nr and nr[k] is None:", "if k in nr and not nr[k]:"),)),
        BugSpec("df_07_dropna_any_vs_all", "logic_bug", "dropna drops rows only when ALL columns are None",
                "dropna(['v']) fails to drop rows where column 'v' is None if another column is non-null.", (("dflite/frame.py", "kept = [dict(r) for r in self.rows if all(r.get(c) is not None for c in check_cols)]", "kept = [dict(r) for r in self.rows if any(r.get(c) is not None for c in check_cols)]"),)),
        BugSpec("df_08_sort_nulls_first", "edge_case", "sort_values places None rows first instead of last",
                "Null values should sort after non-null values in both ascending and descending order.", (("dflite/frame.py", "return DataFrame(self.columns, non_null + has_null)", "return DataFrame(self.columns, has_null + non_null)"),)),
        BugSpec("df_09_sort_desc_ignored", "logic_bug", "sort_values ignores ascending=False",
                "Descending sort still returns rows in ascending order.", (("dflite/frame.py", "non_null.sort(key=lambda r: tuple(r[k] for k in keys), reverse=not ascending)", "non_null.sort(key=lambda r: tuple(r[k] for k in keys), reverse=False)"),)),
        BugSpec("df_10_with_col_dup", "state_mutation", "with_column duplicates existing column name in columns list",
                "Overwriting an existing column appends duplicate name to df.columns.", (("dflite/frame.py", "cols = self.columns if name in self.columns else self.columns + [name]", "cols = self.columns + [name]"),)),
        BugSpec("df_11_select_unknown", "validation_bug", "select() ignores unknown column names instead of raising KeyError",
                "Selecting a nonexistent column returns None values instead of KeyError.", (
                    ("dflite/frame.py", 'if c not in self.columns:\n                raise KeyError(f"Unknown column: {c}")', 'pass'),
                    ("dflite/frame.py", "return DataFrame(cols, [{c: r[c] for c in cols} for r in self.rows])", "return DataFrame(cols, [{c: r.get(c) for c in cols} for r in self.rows])"),
                )),
        BugSpec("df_12_groupby_count_nulls", "edge_case", "GroupBy count includes None values",
                "groupby.agg({'sal': 'count'}) counts None rows instead of non-null values.", (("dflite/groupby.py", 'if op == "count":\n                    row[col] = len(vals)', 'if op == "count":\n                    row[col] = len(grp)'),)),
        BugSpec("df_13_groupby_mean_div_total", "logic_bug", "GroupBy mean divides by total group size including None rows",
                "Mean of [100, 200, None] returns 100.0 instead of 150.0.", (("dflite/groupby.py", 'elif op == "mean":\n                    row[col] = sum(vals) / len(vals)', 'elif op == "mean":\n                    row[col] = sum(vals) / len(grp)'),)),
        BugSpec("df_14_groupby_unknown_op", "validation_bug", "Unsupported aggregation op silently returns None",
                "Passing unknown op 'median' should raise ValueError.", (("dflite/groupby.py", 'raise ValueError(f"Unsupported agg op: {op}")', 'row[col] = None'),)),
        BugSpec("df_15_merge_null_keys_match", "edge_case", "merge_frames matches None == None join keys",
                "Rows with None join keys incorrectly match each other in inner/left joins.", (
                    ("dflite/join.py", "if k is not None:\n            right_index.setdefault(k, []).append(rr)", "right_index.setdefault(k, []).append(rr)"),
                    ("dflite/join.py", "matches = right_index.get(k, []) if k is not None else []", "matches = right_index.get(k, [])"),
                )),
        BugSpec("df_16_merge_suffix_missing", "logic_bug", "Overlapping columns in merge_frames don't receive suffixes",
                "Merging two frames both containing 'val' overwrites left's 'val' instead of producing val_x/val_y.", (("dflite/join.py", "overlap = (set(left.columns) & set(right.columns)) - {on}", "overlap = set()"),)),
        BugSpec("df_17_merge_left_drops", "logic_bug", "Left join drops unmatched left rows",
                "merge_frames(..., how='left') behaves like inner join.", (("dflite/join.py", 'elif how == "left":', 'elif how == "outer":'),)),
        BugSpec("df_18_merge_bad_how", "validation_bug", "Invalid join mode accepted silently",
                "Unsupported `how='cross'` should raise ValueError.", (("dflite/join.py", 'if how not in ("inner", "left"):\n        raise ValueError(f"Unsupported join type: {how}")', 'pass'),)),
        BugSpec("df_19_filter_inverts", "logic_bug", "DataFrame.filter excludes matching rows",
                "filter() keeps rows where predicate is False.", (("dflite/frame.py", "if predicate(r)", "if not predicate(r)"),)),
        BugSpec("df_20_groupby_min_max_swap", "logic_bug", "GroupBy min/max swapped",
                "min returns max and max returns min.", (("dflite/groupby.py", 'elif op == "min":\n                    row[col] = min(vals)\n                elif op == "max":\n                    row[col] = max(vals)', 'elif op == "min":\n                    row[col] = max(vals)\n                elif op == "max":\n                    row[col] = min(vals)'),)),
        BugSpec("df_21_cross_bool_and_merge", "cross_module", "infer_value fails on booleans and merge omits right suffix",
                "Boolean cells remain strings and merged right columns collide with left.", (
                    ("dflite/io_csv.py", 'if s.lower() == "false":\n        return False', 'if False:\n        return False'),
                    ("dflite/join.py", 'right_map = {c: (f"{c}{suffixes[1]}" if c in overlap else c) for c in right.columns if c != on}', 'right_map = {c: c for c in right.columns if c != on}'),
                )),
    ),
)

# ===========================================================================
# REPO 9: orderbook (Financial limit orderbook & double-entry ledger)
# ===========================================================================
_REPO_ORDERBOOK = RepoBlueprint(
    repo_id="orderbook",
    split="train",
    summary="Financial limit orderbook & double-entry ledger with price-time priority, partial fills, cancel, VWAP",
    files={
        "orderbook/__init__.py": (
            "from .types import Order, Trade, Side\n"
            "from .ledger import Ledger\n"
            "from .book import OrderBook\n"
            "from .analytics import compute_vwap, spread\n\n"
            "__all__ = ['Order', 'Trade', 'Side', 'Ledger', 'OrderBook', 'compute_vwap', 'spread']\n"
        ),
        "orderbook/types.py": '''from __future__ import annotations
from dataclasses import dataclass
from enum import Enum


class Side(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


@dataclass
class Order:
    order_id: str
    account: str
    side: Side
    price: float
    qty: int
    seq: int = 0
    remaining: int = -1

    def __post_init__(self) -> None:
        if self.price <= 0:
            raise ValueError("price must be positive")
        if self.qty <= 0:
            raise ValueError("qty must be positive")
        if self.remaining < 0:
            self.remaining = self.qty


@dataclass(frozen=True)
class Trade:
    buy_order_id: str
    sell_order_id: str
    buyer: str
    seller: str
    price: float
    qty: int
''',
        "orderbook/ledger.py": '''from __future__ import annotations
from .types import Trade


class Ledger:
    """Tracks cash and asset position balances per account with conservation checks."""

    def __init__(self) -> None:
        self.cash: dict[str, float] = {}
        self.shares: dict[str, int] = {}

    def credit(self, account: str, *, cash: float = 0.0, shares: int = 0) -> None:
        self.cash[account] = self.cash.get(account, 0.0) + cash
        self.shares[account] = self.shares.get(account, 0) + shares

    def settle(self, trade: Trade) -> None:
        notional = trade.price * trade.qty
        self.cash[trade.buyer] = self.cash.get(trade.buyer, 0.0) - notional
        self.cash[trade.seller] = self.cash.get(trade.seller, 0.0) + notional
        self.shares[trade.buyer] = self.shares.get(trade.buyer, 0) + trade.qty
        self.shares[trade.seller] = self.shares.get(trade.seller, 0) - trade.qty

    def total_cash(self) -> float:
        return sum(self.cash.values())

    def total_shares(self) -> int:
        return sum(self.shares.values())
''',
        "orderbook/book.py": '''from __future__ import annotations
from .ledger import Ledger
from .types import Order, Side, Trade


class OrderBook:
    """Price-time priority limit orderbook executing at resting (maker) price."""

    def __init__(self, ledger: Ledger | None = None) -> None:
        self.bids: list[Order] = []  # sorted: highest price first, lowest seq first
        self.asks: list[Order] = []  # sorted: lowest price first, lowest seq first
        self.trades: list[Trade] = []
        self.orders_by_id: dict[str, Order] = {}
        self.ledger = ledger or Ledger()
        self._seq = 0

    def _sort_books(self) -> None:
        self.bids.sort(key=lambda o: (-o.price, o.seq))
        self.asks.sort(key=lambda o: (o.price, o.seq))

    def best_bid(self) -> float | None:
        return self.bids[0].price if self.bids else None

    def best_ask(self) -> float | None:
        return self.asks[0].price if self.asks else None

    def submit(self, order_id: str, account: str, side: Side, price: float, qty: int) -> list[Trade]:
        if order_id in self.orders_by_id:
            raise ValueError(f"Duplicate order_id: {order_id}")
        self._seq += 1
        incoming = Order(order_id=order_id, account=account, side=side, price=price, qty=qty, seq=self._seq)
        self.orders_by_id[order_id] = incoming
        filled: list[Trade] = []

        if side == Side.BUY:
            while incoming.remaining > 0 and self.asks and self.asks[0].price <= incoming.price:
                resting = self.asks[0]
                if resting.account == incoming.account:
                    # Self-trade prevention: cancel resting order
                    self.asks.pop(0)
                    resting.remaining = 0
                    continue
                fill_qty = min(incoming.remaining, resting.remaining)
                trade = Trade(
                    buy_order_id=incoming.order_id,
                    sell_order_id=resting.order_id,
                    buyer=incoming.account,
                    seller=resting.account,
                    price=resting.price,
                    qty=fill_qty,
                )
                incoming.remaining -= fill_qty
                resting.remaining -= fill_qty
                self.trades.append(trade)
                self.ledger.settle(trade)
                filled.append(trade)
                if resting.remaining == 0:
                    self.asks.pop(0)
            if incoming.remaining > 0:
                self.bids.append(incoming)
                self._sort_books()
        else:
            while incoming.remaining > 0 and self.bids and self.bids[0].price >= incoming.price:
                resting = self.bids[0]
                if resting.account == incoming.account:
                    self.bids.pop(0)
                    resting.remaining = 0
                    continue
                fill_qty = min(incoming.remaining, resting.remaining)
                trade = Trade(
                    buy_order_id=resting.order_id,
                    sell_order_id=incoming.order_id,
                    buyer=resting.account,
                    seller=incoming.account,
                    price=resting.price,
                    qty=fill_qty,
                )
                incoming.remaining -= fill_qty
                resting.remaining -= fill_qty
                self.trades.append(trade)
                self.ledger.settle(trade)
                filled.append(trade)
                if resting.remaining == 0:
                    self.bids.pop(0)
            if incoming.remaining > 0:
                self.asks.append(incoming)
                self._sort_books()

        return filled

    def cancel(self, order_id: str) -> bool:
        for book in (self.bids, self.asks):
            for i, o in enumerate(book):
                if o.order_id == order_id:
                    o.remaining = 0
                    book.pop(i)
                    return True
        return False
''',
        "orderbook/analytics.py": '''from __future__ import annotations
from .book import OrderBook
from .types import Trade


def compute_vwap(trades: list[Trade]) -> float | None:
    if not trades:
        return None
    total_qty = sum(t.qty for t in trades)
    if total_qty == 0:
        return None
    return sum(t.price * t.qty for t in trades) / total_qty


def spread(book: OrderBook) -> float | None:
    bid = book.best_bid()
    ask = book.best_ask()
    if bid is None or ask is None:
        return None
    return ask - bid
''',
        "tests/test_smoke.py": '''from orderbook import OrderBook, Side


def test_smoke():
    b = OrderBook()
    b.submit("s1", "alice", Side.SELL, 100.0, 5)
    trades = b.submit("b1", "bob", Side.BUY, 100.0, 5)
    assert len(trades) == 1 and trades[0].qty == 5
''',
    },
    hidden_tests={
        "tests/test_hidden.py": '''import pytest
from orderbook import OrderBook, Ledger, Side, compute_vwap, spread


def test_price_time_priority_and_maker_price():
    led = Ledger()
    led.credit("alice", cash=1000.0, shares=10)
    led.credit("bob", cash=1000.0, shares=10)
    led.credit("carol", cash=1000.0, shares=10)
    ob = OrderBook(led)
    ob.submit("s1", "alice", Side.SELL, 100.0, 4)
    ob.submit("s2", "carol", Side.SELL, 100.0, 6)
    ob.submit("s3", "alice", Side.SELL, 99.0, 3)
    # Incoming buy at 101 must fill s3 (99.0) first, then s1 (100.0 FIFO), then partial s2 (100.0)
    trades = ob.submit("b1", "bob", Side.BUY, 101.0, 9)
    assert [(t.sell_order_id, t.price, t.qty) for t in trades] == [
        ("s3", 99.0, 3),
        ("s1", 100.0, 4),
        ("s2", 100.0, 2),
    ]
    assert ob.best_ask() == 100.0 and ob.asks[0].remaining == 4
    assert led.total_cash() == pytest.approx(3000.0)
    assert led.total_shares() == 30
    assert led.cash["bob"] == pytest.approx(1000.0 - (3 * 99.0 + 6 * 100.0))
    assert led.shares["bob"] == 19


def test_sell_matches_highest_bid_and_spread():
    ob = OrderBook()
    ob.submit("b1", "alice", Side.BUY, 98.0, 5)
    ob.submit("b2", "carol", Side.BUY, 102.0, 4)
    ob.submit("s1", "bob", Side.SELL, 105.0, 2)
    assert spread(ob) == pytest.approx(3.0)
    trades = ob.submit("s2", "bob", Side.SELL, 99.0, 6)
    assert len(trades) == 1 and trades[0].buy_order_id == "b2" and trades[0].price == 102.0 and trades[0].qty == 4
    assert ob.best_ask() == 99.0 and ob.asks[0].remaining == 2
    assert spread(ob) == pytest.approx(1.0)
    # Exact price match on sell side (98.0 against resting bid 98.0)
    t_exact = ob.submit("s3", "bob", Side.SELL, 98.0, 2)
    assert len(t_exact) == 1 and t_exact[0].price == 98.0 and t_exact[0].qty == 2


def test_cancel_self_trade_vwap_and_validation():
    ob = OrderBook()
    ob.submit("s1", "alice", Side.SELL, 50.0, 10)
    assert ob.cancel("s1") is True
    assert ob.cancel("s1") is False
    assert ob.best_ask() is None
    # Self-trade prevention
    ob.submit("s2", "alice", Side.SELL, 50.0, 5)
    t_self = ob.submit("b2", "alice", Side.BUY, 50.0, 5)
    assert t_self == [] and ob.best_ask() is None and ob.best_bid() == 50.0
    # VWAP
    ob2 = OrderBook()
    ob2.submit("s1", "a", Side.SELL, 10.0, 2)
    ob2.submit("s2", "a", Side.SELL, 20.0, 6)
    ob2.submit("b1", "b", Side.BUY, 25.0, 8)
    assert compute_vwap(ob2.trades) == pytest.approx((10.0 * 2 + 20.0 * 6) / 8)
    assert compute_vwap([]) is None
    with pytest.raises(ValueError):
        ob2.submit("s1", "a", Side.SELL, 10.0, 1)
    with pytest.raises(ValueError):
        ob2.submit("badp", "a", Side.BUY, 0.0, 1)
    with pytest.raises(ValueError):
        ob2.submit("badq", "a", Side.BUY, 10.0, 0)
'''
    },
    bugs=(
        BugSpec("ob_01_bid_sort_asc", "logic_bug", "Bids sorted lowest-price first instead of highest-price first",
                "Best bid returns lowest bid instead of highest.", (("orderbook/book.py", "self.bids.sort(key=lambda o: (-o.price, o.seq))", "self.bids.sort(key=lambda o: (o.price, o.seq))"),)),
        BugSpec("ob_02_ask_sort_desc", "logic_bug", "Asks sorted highest-price first instead of lowest-price first",
                "Best ask returns highest ask instead of lowest.", (("orderbook/book.py", "self.asks.sort(key=lambda o: (o.price, o.seq))", "self.asks.sort(key=lambda o: (-o.price, o.seq))"),)),
        BugSpec("ob_03_time_priority_lifo", "logic_bug", "Same-price asks execute LIFO instead of FIFO",
                "Later order at same price fills before earlier resting order.", (("orderbook/book.py", "self.asks.sort(key=lambda o: (o.price, o.seq))", "self.asks.sort(key=lambda o: (o.price, -o.seq))"),)),
        BugSpec("ob_04_buy_taker_price", "logic_bug", "Buy order executes at taker limit price instead of resting maker price",
                "Trade executes at incoming bid price instead of resting ask price.", (("orderbook/book.py", "price=resting.price,\n                    qty=fill_qty,\n                )\n                incoming.remaining -= fill_qty\n                resting.remaining -= fill_qty\n                self.trades.append(trade)\n                self.ledger.settle(trade)\n                filled.append(trade)\n                if resting.remaining == 0:\n                    self.asks.pop(0)", "price=incoming.price,\n                    qty=fill_qty,\n                )\n                incoming.remaining -= fill_qty\n                resting.remaining -= fill_qty\n                self.trades.append(trade)\n                self.ledger.settle(trade)\n                filled.append(trade)\n                if resting.remaining == 0:\n                    self.asks.pop(0)"),)),
        BugSpec("ob_05_sell_taker_price", "logic_bug", "Sell order executes at taker limit price instead of resting maker price",
                "Incoming sell at 99 against bid 102 fills at 99 instead of resting 102.", (("orderbook/book.py", "buy_order_id=resting.order_id,\n                    sell_order_id=incoming.order_id,\n                    buyer=resting.account,\n                    seller=incoming.account,\n                    price=resting.price,", "buy_order_id=resting.order_id,\n                    sell_order_id=incoming.order_id,\n                    buyer=resting.account,\n                    seller=incoming.account,\n                    price=incoming.price,"),)),
        BugSpec("ob_06_buy_strict_lt", "off_by_one", "Exact price match fails on buy orders",
                "Buy at 100.0 fails to match resting ask at 100.0.", (("orderbook/book.py", "self.asks[0].price <= incoming.price:", "self.asks[0].price < incoming.price:"),)),
        BugSpec("ob_07_sell_strict_gt", "off_by_one", "Exact price match fails on sell orders",
                "Sell at 100.0 fails to match resting bid at 100.0.", (("orderbook/book.py", "self.bids[0].price >= incoming.price:", "self.bids[0].price > incoming.price:"),)),
        BugSpec("ob_08_partial_resting_popped", "state_mutation", "Partially filled resting ask is removed from book",
                "Resting order is popped even when remaining > 0.", (("orderbook/book.py", "if resting.remaining == 0:\n                    self.asks.pop(0)", "self.asks.pop(0)"),)),
        BugSpec("ob_09_self_trade_allowed", "logic_bug", "Self-trade prevention fails when same account crosses itself",
                "Buyer and seller with the same account execute a wash trade.", (("orderbook/book.py", "if resting.account == incoming.account:\n                    # Self-trade prevention: cancel resting order\n                    self.asks.pop(0)\n                    resting.remaining = 0\n                    continue", "if False:\n                    continue"),)),
        BugSpec("ob_10_remainder_not_rested", "state_mutation", "Unfilled remainder of incoming sell order is dropped",
                "Remaining quantity of partially filled sell order is not added to asks.", (("orderbook/book.py", "if incoming.remaining > 0:\n                self.asks.append(incoming)\n                self._sort_books()", "pass"),)),
        BugSpec("ob_11_cancel_no_pop", "state_mutation", "cancel() returns True without removing order from book",
                "Cancelled orders still show up in best_ask and match future orders.", (("orderbook/book.py", "o.remaining = 0\n                    book.pop(i)\n                    return True", "o.remaining = 0\n                    return True"),)),
        BugSpec("ob_12_ledger_cash_sign", "logic_bug", "Ledger credits buyer and debits seller instead of vice versa",
                "Cash conservation breaks or moves in wrong direction on trade settlement.", (("orderbook/ledger.py", "self.cash[trade.buyer] = self.cash.get(trade.buyer, 0.0) - notional\n        self.cash[trade.seller] = self.cash.get(trade.seller, 0.0) + notional", "self.cash[trade.buyer] = self.cash.get(trade.buyer, 0.0) + notional\n        self.cash[trade.seller] = self.cash.get(trade.seller, 0.0) - notional"),)),
        BugSpec("ob_13_ledger_shares_sign", "logic_bug", "Ledger subtracts shares from buyer instead of adding",
                "Buyer loses shares on purchase.", (("orderbook/ledger.py", "self.shares[trade.buyer] = self.shares.get(trade.buyer, 0) + trade.qty\n        self.shares[trade.seller] = self.shares.get(trade.seller, 0) - trade.qty", "self.shares[trade.buyer] = self.shares.get(trade.buyer, 0) - trade.qty\n        self.shares[trade.seller] = self.shares.get(trade.seller, 0) + trade.qty"),)),
        BugSpec("ob_14_ledger_not_called", "cross_module", "OrderBook fails to settle buy-side trades in Ledger",
                "Ledger balances never update when buy order matches resting asks.", (("orderbook/book.py", "self.trades.append(trade)\n                self.ledger.settle(trade)\n                filled.append(trade)\n                if resting.remaining == 0:\n                    self.asks.pop(0)", "self.trades.append(trade)\n                filled.append(trade)\n                if resting.remaining == 0:\n                    self.asks.pop(0)"),)),
        BugSpec("ob_15_vwap_unweighted", "logic_bug", "compute_vwap computes simple average price instead of volume-weighted average",
                "VWAP ignores trade quantities.", (("orderbook/analytics.py", "return sum(t.price * t.qty for t in trades) / total_qty", "return sum(t.price for t in trades) / len(trades)"),)),
        BugSpec("ob_16_spread_reversed", "logic_bug", "spread() returns bid - ask (negative) instead of ask - bid",
                "spread returns negative number on normal uncrossed book.", (("orderbook/analytics.py", "return ask - bid", "return bid - ask"),)),
        BugSpec("ob_17_dup_order_id", "validation_bug", "Duplicate order_id accepted silently",
                "Submitting duplicate order_id should raise ValueError.", (("orderbook/book.py", 'if order_id in self.orders_by_id:\n            raise ValueError(f"Duplicate order_id: {order_id}")', 'pass'),)),
        BugSpec("ob_18_zero_price", "validation_bug", "Order allows price == 0",
                "Order with price <= 0 must raise ValueError.", (("orderbook/types.py", 'if self.price <= 0:\n            raise ValueError("price must be positive")', 'if self.price < 0:\n            raise ValueError("price must be positive")'),)),
        BugSpec("ob_19_zero_qty", "validation_bug", "Order allows qty == 0",
                "Order with qty <= 0 must raise ValueError.", (("orderbook/types.py", 'if self.qty <= 0:\n            raise ValueError("qty must be positive")', 'if self.qty < 0:\n            raise ValueError("qty must be positive")'),)),
        BugSpec("ob_20_remaining_not_decremented", "state_mutation", "Resting ask remaining quantity not reduced on partial fill",
                "Partial fill leaves resting order remaining unchanged.", (("orderbook/book.py", "incoming.remaining -= fill_qty\n                resting.remaining -= fill_qty\n                self.trades.append(trade)\n                self.ledger.settle(trade)\n                filled.append(trade)\n                if resting.remaining == 0:\n                    self.asks.pop(0)", "incoming.remaining -= fill_qty\n                self.trades.append(trade)\n                self.ledger.settle(trade)\n                filled.append(trade)\n                if resting.remaining == 0:\n                    self.asks.pop(0)"),)),
        BugSpec("ob_21_cross_vwap_and_ledger", "cross_module", "Notional ignores quantity in ledger and spread returns None on valid book",
                "Ledger cash uses unit price without multiplying qty and spread fails.", (
                    ("orderbook/ledger.py", "notional = trade.price * trade.qty", "notional = trade.price"),
                    ("orderbook/analytics.py", "if bid is None or ask is None:\n        return None", "if bid is not None or ask is None:\n        return None"),
                )),
    ),
)

# ===========================================================================
# REPO 10: fsm_lexer (Finite state machine + glob matcher + longest-match lexer)
# ===========================================================================
_REPO_FSM_LEXER = RepoBlueprint(
    repo_id="fsm_lexer",
    split="train",
    summary="Finite state machine with guards/hooks, glob matcher, and longest-match lexer",
    files={
        "fsmlex/__init__.py": (
            "from .glob_match import glob_match\n"
            "from .lexer import Token, LexerRule, Lexer\n"
            "from .machine import Transition, StateMachine\n"
            "from .runner import run_workflow\n\n"
            "__all__ = ['glob_match', 'Token', 'LexerRule', 'Lexer', 'Transition', 'StateMachine', 'run_workflow']\n"
        ),
        "fsmlex/glob_match.py": '''from __future__ import annotations
from functools import lru_cache


def glob_match(pattern: str, text: str) -> bool:
    """Match text against glob pattern supporting '*', '?', and '[abc]' char classes."""
    p_len, t_len = len(pattern), len(text)

    @lru_cache(maxsize=None)
    def dp(pi: int, ti: int) -> bool:
        if pi == p_len:
            return ti == t_len
        ch = pattern[pi]
        if ch == "*":
            return dp(pi + 1, ti) or (ti < t_len and dp(pi, ti + 1))
        if ti == t_len:
            return False
        if ch == "?":
            return dp(pi + 1, ti + 1)
        if ch == "[":
            end = pattern.find("]", pi + 1)
            if end != -1:
                negate = pattern[pi + 1 : pi + 2] == "!"
                body = pattern[pi + 2 : end] if negate else pattern[pi + 1 : end]
                matched = text[ti] in body
                if negate:
                    matched = not matched
                return matched and dp(end + 1, ti + 1)
        return ch == text[ti] and dp(pi + 1, ti + 1)

    return dp(0, 0)
''',
        "fsmlex/lexer.py": '''from __future__ import annotations
from dataclasses import dataclass
import re


@dataclass(frozen=True)
class Token:
    kind: str
    value: str
    line: int
    col: int


@dataclass(frozen=True)
class LexerRule:
    kind: str
    pattern: str
    skip: bool = False


class Lexer:
    """Longest-match (maximal munch) lexer with rule-order tie breaking and line/col tracking."""

    def __init__(self, rules: list[LexerRule]) -> None:
        self._rules = [(r.kind, re.compile(r.pattern), r.skip) for r in rules]

    def tokenize(self, text: str) -> list[Token]:
        tokens: list[Token] = []
        pos = 0
        line = 1
        col = 1
        n = len(text)
        while pos < n:
            best_len = 0
            best_kind = ""
            best_skip = False
            for kind, rx, skip in self._rules:
                m = rx.match(text, pos)
                if m is not None:
                    mlen = m.end() - pos
                    if mlen > best_len:
                        best_len = mlen
                        best_kind = kind
                        best_skip = skip
            if best_len == 0:
                raise ValueError(f"Unexpected character {text[pos]!r} at line {line}, col {col}")
            lexeme = text[pos : pos + best_len]
            if not best_skip:
                tokens.append(Token(kind=best_kind, value=lexeme, line=line, col=col))
            if "\\n" in lexeme:
                parts = lexeme.split("\\n")
                line += len(parts) - 1
                col = len(parts[-1]) + 1
            else:
                col += best_len
            pos += best_len
        return tokens
''',
        "fsmlex/machine.py": '''from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class Transition:
    source: str
    event: str
    target: str
    guard: Callable[[dict[str, Any]], bool] | None = None
    action: Callable[[dict[str, Any]], None] | None = None


class StateMachine:
    def __init__(self, initial: str, transitions: list[Transition], *, context: dict[str, Any] | None = None) -> None:
        self.state = initial
        self.transitions = list(transitions)
        self.context: dict[str, Any] = dict(context or {})
        self.history: list[str] = [initial]

    def can_trigger(self, event: str) -> bool:
        for t in self.transitions:
            if t.source == self.state and t.event == event:
                if t.guard is None or t.guard(self.context):
                    return True
        return False

    def trigger(self, event: str) -> str:
        for t in self.transitions:
            if t.source == self.state and t.event == event:
                if t.guard is not None and not t.guard(self.context):
                    continue
                if t.action is not None:
                    t.action(self.context)
                self.state = t.target
                self.history.append(self.state)
                return self.state
        raise ValueError(f"No valid transition from {self.state!r} on event {event!r}")
''',
        "fsmlex/runner.py": '''from __future__ import annotations
from typing import Any
from .machine import StateMachine


def run_workflow(sm: StateMachine, events: list[str]) -> tuple[str, list[str], dict[str, Any]]:
    for ev in events:
        sm.trigger(ev)
    return sm.state, list(sm.history), dict(sm.context)
''',
        "tests/test_smoke.py": '''from fsmlex import glob_match


def test_smoke():
    assert glob_match("a*c", "abbc") is True
''',
    },
    hidden_tests={
        "tests/test_hidden.py": '''import pytest
from fsmlex import glob_match, Lexer, LexerRule, Transition, StateMachine, run_workflow


def test_glob_match_patterns():
    assert glob_match("*.py", "main.py") is True
    assert glob_match("a?c", "abc") is True
    assert glob_match("a?c", "ac") is False
    assert glob_match("[abc]1", "b1") is True
    assert glob_match("[!abc]1", "d1") is True
    assert glob_match("[!abc]1", "a1") is False
    assert glob_match("a**b", "ab") is True
    assert glob_match("a*b", "axxx") is False
    assert glob_match("abc", "abcdef") is False


def test_lexer_maximal_munch_and_positions():
    lex = Lexer([
        LexerRule("KW_IF", r"if"),
        LexerRule("IDENT", r"[a-z_][a-z0-9_]*"),
        LexerRule("EQEQ", r"=="),
        LexerRule("EQ", r"="),
        LexerRule("NUM", r"\\d+"),
        LexerRule("WS", r"\\s+", skip=True),
    ])
    toks = lex.tokenize("if iffy == 42\\n  x = 7")
    assert [(t.kind, t.value) for t in toks] == [
        ("KW_IF", "if"),
        ("IDENT", "iffy"),
        ("EQEQ", "=="),
        ("NUM", "42"),
        ("IDENT", "x"),
        ("EQ", "="),
        ("NUM", "7"),
    ]
    assert (toks[0].line, toks[0].col) == (1, 1)
    assert (toks[1].line, toks[1].col) == (1, 4)
    assert (toks[4].line, toks[4].col) == (2, 3)
    with pytest.raises(ValueError):
        lex.tokenize("if @")


def test_state_machine_guards_actions_history():
    sm = StateMachine(
        "draft",
        [
            Transition("draft", "submit", "review", guard=lambda c: c.get("words", 0) >= 10),
            Transition("draft", "submit", "rejected", guard=lambda c: c.get("words", 0) < 10),
            Transition("review", "approve", "published", action=lambda c: c.__setitem__("approved", True)),
        ],
        context={"words": 20},
    )
    assert sm.can_trigger("submit") is True
    assert sm.can_trigger("approve") is False
    final_s, hist, ctx = run_workflow(sm, ["submit", "approve"])
    assert final_s == "published"
    assert hist == ["draft", "review", "published"]
    assert ctx["approved"] is True
    with pytest.raises(ValueError):
        sm.trigger("submit")
    sm_short = StateMachine(
        "draft",
        [
            Transition("draft", "submit", "review", guard=lambda c: c.get("words", 0) >= 10),
            Transition("draft", "submit", "rejected", guard=lambda c: c.get("words", 0) < 10),
        ],
        context={"words": 3},
    )
    assert sm_short.trigger("submit") == "rejected"
'''
    },
    bugs=(
        BugSpec("fl_01_glob_star_zero", "edge_case", "glob '*' fails to match zero characters",
                "glob_match('a**b', 'ab') returns False.", (("fsmlex/glob_match.py", "return dp(pi + 1, ti) or (ti < t_len and dp(pi, ti + 1))", "return ti < t_len and (dp(pi + 1, ti + 1) or dp(pi, ti + 1))"),)),
        BugSpec("fl_02_glob_qmark_empty", "edge_case", "glob '?' matches empty string",
                "glob_match('a?c', 'ac') returns True.", (("fsmlex/glob_match.py", 'if ch == "?":\n            return dp(pi + 1, ti + 1)', 'if ch == "?":\n            return dp(pi + 1, ti + 1) or dp(pi + 1, ti)'),)),
        BugSpec("fl_03_glob_negate", "logic_bug", "Negated character class '[!abc]' fails to invert match",
                "glob_match('[!abc]1', 'd1') returns False.", (("fsmlex/glob_match.py", "if negate:\n                    matched = not matched", "pass"),)),
        BugSpec("fl_04_glob_prefix_only", "edge_case", "glob_match accepts prefix matches without reaching end of text",
                "glob_match('a*b', 'axxx') or partial suffix fails.", (("fsmlex/glob_match.py", "if pi == p_len:\n            return ti == t_len", "if pi == p_len:\n            return True"),)),
        BugSpec("fl_05_glob_class_end", "off_by_one", "Character class advances past ']' incorrectly",
                "glob_match('[abc]1', 'b1') fails due to off-by-one on closing bracket.", (("fsmlex/glob_match.py", "return matched and dp(end + 1, ti + 1)", "return matched and dp(end, ti + 1)"),)),
        BugSpec("fl_06_lexer_first_match", "logic_bug", "Lexer uses first matching rule instead of longest match",
                "Tokenizing 'iffy' emits KW_IF('if') + IDENT('fy') instead of IDENT('iffy').", (("fsmlex/lexer.py", "if mlen > best_len:\n                        best_len = mlen\n                        best_kind = kind\n                        best_skip = skip", "if mlen > 0 and best_len == 0:\n                        best_len = mlen\n                        best_kind = kind\n                        best_skip = skip"),)),
        BugSpec("fl_07_lexer_tie_last", "logic_bug", "Lexer breaks equal-length ties in favor of last rule instead of first",
                "Keyword 'if' is tokenized as IDENT instead of KW_IF.", (("fsmlex/lexer.py", "if mlen > best_len:", "if mlen >= best_len:"),)),
        BugSpec("fl_08_lexer_skip_ignored", "logic_bug", "Lexer emits tokens marked skip=True",
                "Whitespace tokens appear in output despite skip=True.", (("fsmlex/lexer.py", "if not best_skip:\n                tokens.append(Token(kind=best_kind, value=lexeme, line=line, col=col))", "tokens.append(Token(kind=best_kind, value=lexeme, line=line, col=col))"),)),
        BugSpec("fl_09_lexer_col_reset", "off_by_one", "Column number resets to 0 instead of 1 after newline",
                "Token at line 2 col 3 reports col 2.", (("fsmlex/lexer.py", "col = len(parts[-1]) + 1", "col = len(parts[-1])"),)),
        BugSpec("fl_10_lexer_line_inc", "off_by_one", "Line counter fails to increment on newlines",
                "Tokens after '\\n' still report line 1.", (("fsmlex/lexer.py", "line += len(parts) - 1", "line += 0"),)),
        BugSpec("fl_11_lexer_col_not_adv", "state_mutation", "Column counter never advances on single-line tokens",
                "Second token on line 1 reports col 1 instead of col 4.", (("fsmlex/lexer.py", "else:\n                col += best_len", "else:\n                pass"),)),
        BugSpec("fl_12_lexer_unknown_char", "error_handling", "Unknown character breaks silently instead of raising ValueError",
                "Unrecognized symbol '@' stops lexing instead of raising ValueError.", (("fsmlex/lexer.py", 'if best_len == 0:\n                raise ValueError(f"Unexpected character {text[pos]!r} at line {line}, col {col}")', 'if best_len == 0:\n                break'),)),
        BugSpec("fl_13_fsm_guard_ignored", "logic_bug", "StateMachine.trigger ignores transition guards",
                "Failing guard still fires transition.", (("fsmlex/machine.py", "if t.guard is not None and not t.guard(self.context):\n                    continue", "pass"),)),
        BugSpec("fl_14_fsm_action_skipped", "state_mutation", "StateMachine.trigger does not invoke transition action",
                "Context updates in transition actions never run.", (("fsmlex/machine.py", "if t.action is not None:\n                    t.action(self.context)", "pass"),)),
        BugSpec("fl_15_fsm_history_missing", "state_mutation", "StateMachine does not append new state to history",
                "history only contains initial state.", (("fsmlex/machine.py", "self.state = t.target\n                self.history.append(self.state)", "self.state = t.target"),)),
        BugSpec("fl_16_fsm_history_no_init", "edge_case", "StateMachine history omits initial state",
                "history starts empty instead of [initial].", (("fsmlex/machine.py", "self.history: list[str] = [initial]", "self.history: list[str] = []"),)),
        BugSpec("fl_17_fsm_can_trigger_guard", "logic_bug", "can_trigger ignores guards and source state",
                "can_trigger returns True for transitions from other states.", (("fsmlex/machine.py", "def can_trigger(self, event: str) -> bool:\n        for t in self.transitions:\n            if t.source == self.state and t.event == event:", "def can_trigger(self, event: str) -> bool:\n        for t in self.transitions:\n            if t.event == event:"),)),
        BugSpec("fl_18_fsm_invalid_event", "error_handling", "Invalid event returns current state instead of raising ValueError",
                "Triggering invalid transition must raise ValueError.", (("fsmlex/machine.py", 'raise ValueError(f"No valid transition from {self.state!r} on event {event!r}")', 'return self.state'),)),
        BugSpec("fl_19_fsm_trigger_no_source_check", "logic_bug", "trigger fires transition regardless of current state",
                "Transitions match by event name even when source != self.state.", (("fsmlex/machine.py", "if t.source == self.state and t.event == event:\n                if t.guard is not None", "if t.event == event:\n                if t.guard is not None"),)),
        BugSpec("fl_20_runner_skips_last", "off_by_one", "run_workflow skips final event in list",
                "Last event in events list is never triggered.", (("fsmlex/runner.py", "for ev in events:", "for ev in events[:-1]:"),)),
        BugSpec("fl_21_cross_glob_and_fsm", "cross_module", "Negated glob body slices wrong index and StateMachine drops context copy",
                "Negated char class reads '!' as a matched char and context isn't initialized.", (
                    ("fsmlex/glob_match.py", "body = pattern[pi + 2 : end] if negate else pattern[pi + 1 : end]", "body = pattern[pi + 1 : end]"),
                    ("fsmlex/machine.py", "self.context: dict[str, Any] = dict(context or {})", "self.context: dict[str, Any] = {}"),
                )),
    ),
)

# ===========================================================================
# REPO 11: semver_pkg (SemVer 2.0 + version constraints + package solver)
# ===========================================================================
_REPO_SEMVER_PKG = RepoBlueprint(
    repo_id="semver_pkg",
    split="train",
    summary="SemVer 2.0 parser/comparator, caret/tilde constraint solver, and package dependency resolver",
    files={
        "semverpkg/__init__.py": (
            "from .version import Version\n"
            "from .constraint import Constraint, parse_constraint\n"
            "from .registry import PackageRegistry\n"
            "from .solver import resolve_dependencies\n\n"
            "__all__ = ['Version', 'Constraint', 'parse_constraint', 'PackageRegistry', 'resolve_dependencies']\n"
        ),
        "semverpkg/version.py": r'''from __future__ import annotations
from dataclasses import dataclass
import re

_SEMVER_RE = re.compile(
    r"^(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)"
    r"(?:-(?P<pre>[0-9A-Za-z.-]+))?(?:\+(?P<build>[0-9A-Za-z.-]+))?$"
)


def _pre_key(pre: str) -> tuple[tuple[int, int | str], ...]:
    parts = []
    for ident in pre.split("."):
        if ident.isdigit():
            parts.append((0, int(ident)))
        else:
            parts.append((1, ident))
    return tuple(parts)


@dataclass(frozen=True)
class Version:
    major: int
    minor: int
    patch: int
    prerelease: str | None = None
    build: str | None = None

    @classmethod
    def parse(cls, raw: str) -> Version:
        m = _SEMVER_RE.match(raw.strip())
        if not m:
            raise ValueError(f"Invalid SemVer: {raw!r}")
        return cls(
            major=int(m.group("major")),
            minor=int(m.group("minor")),
            patch=int(m.group("patch")),
            prerelease=m.group("pre"),
            build=m.group("build"),
        )

    def _cmp_key(self) -> tuple[int, int, int, int, tuple[tuple[int, int | str], ...]]:
        # Build metadata is ignored for precedence; release > prerelease
        if self.prerelease is None:
            return (self.major, self.minor, self.patch, 1, ())
        return (self.major, self.minor, self.patch, 0, _pre_key(self.prerelease))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._cmp_key() == other._cmp_key()

    def __lt__(self, other: Version) -> bool:
        return self._cmp_key() < other._cmp_key()

    def __le__(self, other: Version) -> bool:
        return self._cmp_key() <= other._cmp_key()

    def __gt__(self, other: Version) -> bool:
        return self._cmp_key() > other._cmp_key()

    def __ge__(self, other: Version) -> bool:
        return self._cmp_key() >= other._cmp_key()

    def __hash__(self) -> int:
        return hash(self._cmp_key())

    def __str__(self) -> str:
        s = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            s += f"-{self.prerelease}"
        if self.build:
            s += f"+{self.build}"
        return s
''',
        "semverpkg/constraint.py": '''from __future__ import annotations
from dataclasses import dataclass
from .version import Version


@dataclass(frozen=True)
class _Clause:
    op: str
    ver: Version

    def matches(self, v: Version) -> bool:
        if self.op == "==":
            return v == self.ver
        if self.op == "!=":
            return v != self.ver
        if self.op == ">=":
            return v >= self.ver
        if self.op == "<=":
            return v <= self.ver
        if self.op == ">":
            return v > self.ver
        if self.op == "<":
            return v < self.ver
        raise ValueError(f"Unknown operator: {self.op}")


class Constraint:
    def __init__(self, clauses: list[_Clause], *, include_prerelease: bool = False) -> None:
        self.clauses = list(clauses)
        self.include_prerelease = include_prerelease

    def matches(self, v: Version) -> bool:
        if v.prerelease is not None and not self.include_prerelease:
            return False
        return all(c.matches(v) for c in self.clauses)


def _expand_caret(v: Version) -> list[_Clause]:
    if v.major > 0:
        upper = Version(v.major + 1, 0, 0)
    elif v.minor > 0:
        upper = Version(0, v.minor + 1, 0)
    else:
        upper = Version(0, 0, v.patch + 1)
    return [_Clause(">=", v), _Clause("<", upper)]


def _expand_tilde(v: Version) -> list[_Clause]:
    upper = Version(v.major, v.minor + 1, 0)
    return [_Clause(">=", v), _Clause("<", upper)]


def parse_constraint(expr: str) -> Constraint:
    raw = expr.strip()
    if raw == "*":
        return Constraint([])
    clauses: list[_Clause] = []
    inc_pre = False
    for part in [p.strip() for p in raw.split(",") if p.strip()]:
        if part.startswith("^"):
            v = Version.parse(part[1:])
            inc_pre = inc_pre or (v.prerelease is not None)
            clauses.extend(_expand_caret(v))
        elif part.startswith("~"):
            v = Version.parse(part[1:])
            inc_pre = inc_pre or (v.prerelease is not None)
            clauses.extend(_expand_tilde(v))
        else:
            matched_op = None
            for op in (">=", "<=", "==", "!=", ">", "<"):
                if part.startswith(op):
                    matched_op = op
                    v = Version.parse(part[len(op):])
                    inc_pre = inc_pre or (v.prerelease is not None)
                    clauses.append(_Clause(op, v))
                    break
            if matched_op is None:
                v = Version.parse(part)
                inc_pre = inc_pre or (v.prerelease is not None)
                clauses.append(_Clause("==", v))
    return Constraint(clauses, include_prerelease=inc_pre)
''',
        "semverpkg/registry.py": '''from __future__ import annotations
from .version import Version


class PackageRegistry:
    def __init__(self) -> None:
        self._packages: dict[str, dict[Version, dict[str, str]]] = {}

    def register(self, name: str, version: str, deps: dict[str, str] | None = None) -> None:
        v = Version.parse(version)
        self._packages.setdefault(name, {})[v] = dict(deps or {})

    def versions(self, name: str) -> list[Version]:
        if name not in self._packages:
            return []
        return sorted(self._packages[name].keys(), reverse=True)

    def dependencies(self, name: str, version: Version) -> dict[str, str]:
        return dict(self._packages[name][version])
''',
        "semverpkg/solver.py": '''from __future__ import annotations
from .constraint import parse_constraint
from .registry import PackageRegistry
from .version import Version


def resolve_dependencies(
    registry: PackageRegistry,
    requirements: dict[str, str],
) -> dict[str, Version]:
    """Backtracking dependency solver selecting newest compatible versions."""
    root_reqs = {pkg: [parse_constraint(expr)] for pkg, expr in requirements.items()}

    def backtrack(
        chosen: dict[str, Version],
        pending_reqs: dict[str, list],
    ) -> dict[str, Version] | None:
        # Pick next unresolved package deterministically
        unresolved = sorted(p for p in pending_reqs if p not in chosen)
        if not unresolved:
            return dict(chosen)
        pkg = unresolved[0]
        constraints = pending_reqs[pkg]
        for ver in registry.versions(pkg):
            if not all(c.matches(ver) for c in constraints):
                continue
            # Check this version's dependencies against already-chosen packages
            pkg_deps = registry.dependencies(pkg, ver)
            next_reqs = {k: list(v) for k, v in pending_reqs.items()}
            conflict = False
            for dep_name, dep_expr in pkg_deps.items():
                dep_c = parse_constraint(dep_expr)
                if dep_name in chosen and not dep_c.matches(chosen[dep_name]):
                    conflict = True
                    break
                next_reqs.setdefault(dep_name, []).append(dep_c)
            if conflict:
                continue
            next_chosen = dict(chosen)
            next_chosen[pkg] = ver
            sol = backtrack(next_chosen, next_reqs)
            if sol is not None:
                return sol
        return None

    result = backtrack({}, root_reqs)
    if result is None:
        raise ValueError(f"Unsatisfiable dependencies for {requirements}")
    return result
''',
        "tests/test_smoke.py": '''from semverpkg import Version


def test_smoke():
    assert Version.parse("1.2.3") > Version.parse("1.2.0")
''',
    },
    hidden_tests={
        "tests/test_hidden.py": '''import pytest
from semverpkg import Version, parse_constraint, PackageRegistry, resolve_dependencies


def test_semver_precedence_and_validation():
    assert Version.parse("1.0.0-alpha.2") < Version.parse("1.0.0-alpha.10")
    assert Version.parse("1.0.0-alpha.1") < Version.parse("1.0.0-alpha.beta")
    assert Version.parse("1.0.0-rc.1") < Version.parse("1.0.0")
    assert Version.parse("1.0.0+build.1") == Version.parse("1.0.0+build.2")
    with pytest.raises(ValueError):
        Version.parse("01.2.3")
    with pytest.raises(ValueError):
        Version.parse("1.2")


def test_constraints_caret_tilde_and_prerelease():
    c1 = parse_constraint("^1.2.3")
    assert c1.matches(Version.parse("1.9.0"))
    assert not c1.matches(Version.parse("2.0.0"))
    assert not c1.matches(Version.parse("1.5.0-alpha.1"))

    c0 = parse_constraint("^0.2.3")
    assert c0.matches(Version.parse("0.2.9"))
    assert not c0.matches(Version.parse("0.3.0"))

    c00 = parse_constraint("^0.0.3")
    assert c00.matches(Version.parse("0.0.3"))
    assert not c00.matches(Version.parse("0.0.4"))

    ct = parse_constraint("~1.2.3")
    assert ct.matches(Version.parse("1.2.9"))
    assert not ct.matches(Version.parse("1.3.0"))

    cr = parse_constraint(">=1.0.0, <2.0.0, !=1.5.0")
    assert cr.matches(Version.parse("1.4.0"))
    assert not cr.matches(Version.parse("1.5.0"))


def test_solver_prefers_newest_and_backtracks():
    reg = PackageRegistry()
    reg.register("core", "1.0.0")
    reg.register("core", "2.0.0")
    reg.register("plugin", "1.0.0", {"core": "^1.0.0"})
    reg.register("app", "2.0.0", {"core": "^2.0.0"})
    reg.register("app", "1.5.0", {"core": "^1.0.0"})

    # app 2.0.0 conflicts with plugin 1.0.0 on core -> must backtrack to app 1.5.0 + core 1.0.0!
    sol = resolve_dependencies(reg, {"app": "^1.0.0 || *" if False else ">=1.0.0", "plugin": "^1.0.0"})
    assert sol == {
        "app": Version.parse("1.5.0"),
        "plugin": Version.parse("1.0.0"),
        "core": Version.parse("1.0.0"),
    }
    # Without plugin constraint, must prefer newest version (core 2.0.0)
    assert resolve_dependencies(reg, {"core": ">=1.0.0"}) == {"core": Version.parse("2.0.0")}

    with pytest.raises(ValueError):
        resolve_dependencies(reg, {"app": ">=2.0.0", "plugin": "^1.0.0"})
'''
    },
    bugs=(
        BugSpec("sv_01_prerelease_numeric", "logic_bug", "Numeric prerelease identifiers compared lexicographically",
                "1.0.0-alpha.10 compares less than 1.0.0-alpha.2.", (("semverpkg/version.py", "parts.append((0, int(ident)))", "parts.append((1, ident))"),)),
        BugSpec("sv_02_release_vs_pre", "logic_bug", "Prerelease compares greater than final release",
                "1.0.0-rc.1 sorts above 1.0.0.", (("semverpkg/version.py", "return (self.major, self.minor, self.patch, 1, ())", "return (self.major, self.minor, self.patch, -1, ())"),)),
        BugSpec("sv_03_build_metadata_eq", "edge_case", "Build metadata affects Version equality",
                "1.0.0+build.1 != 1.0.0+build.2 instead of being equal per SemVer 2.0.", (("semverpkg/version.py", "return self._cmp_key() == other._cmp_key()", "return (self._cmp_key(), self.build) == (other._cmp_key(), other.build)"),)),
        BugSpec("sv_04_leading_zero", "validation_bug", "SemVer parser accepts leading zeros like '01.2.3'",
                "Version.parse('01.2.3') should raise ValueError.", (("semverpkg/version.py", r'r"^(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)"', r'r"^(?P<major>\d+)\.(?P<minor>\d+)\.(?P<patch>\d+)"'),)),
        BugSpec("sv_05_caret_zero_minor", "edge_case", "Caret range '^0.2.3' allows 0.3.0",
                "For 0.x.y (x>0), caret should lock minor version (<0.3.0).", (("semverpkg/constraint.py", "elif v.minor > 0:\n        upper = Version(0, v.minor + 1, 0)", "elif v.minor > 0:\n        upper = Version(1, 0, 0)"),)),
        BugSpec("sv_06_caret_zero_zero", "edge_case", "Caret range '^0.0.3' allows 0.0.4",
                "For 0.0.z, caret must lock patch version (<0.0.4).", (("semverpkg/constraint.py", "else:\n        upper = Version(0, 0, v.patch + 1)", "else:\n        upper = Version(0, 1, 0)"),)),
        BugSpec("sv_07_caret_upper_inclusive", "off_by_one", "Caret upper bound is '<=' instead of '<'",
                "`^1.2.3` incorrectly matches `2.0.0`.", (("semverpkg/constraint.py", 'else:\n        upper = Version(0, 0, v.patch + 1)\n    return [_Clause(">=", v), _Clause("<", upper)]', 'else:\n        upper = Version(0, 0, v.patch + 1)\n    return [_Clause(">=", v), _Clause("<=", upper)]'),)),
        BugSpec("sv_08_tilde_bumps_major", "logic_bug", "Tilde range '~1.2.3' allows 1.3.0",
                "Tilde range should bound `<1.3.0`, not `<2.0.0`.", (("semverpkg/constraint.py", "upper = Version(v.major, v.minor + 1, 0)", "upper = Version(v.major + 1, 0, 0)"),)),
        BugSpec("sv_09_prerelease_matched_by_default", "edge_case", "Standard range matches prerelease versions",
                "`^1.2.3` matches `1.5.0-alpha.1` unless prereleases are excluded by default.", (("semverpkg/constraint.py", "if v.prerelease is not None and not self.include_prerelease:\n            return False", "if False:\n            return False"),)),
        BugSpec("sv_10_multi_clause_any", "logic_bug", "Comma-separated constraint clauses use ANY instead of ALL",
                "`>=1.0.0, <2.0.0, !=1.5.0` matches 1.5.0.", (("semverpkg/constraint.py", "return all(c.matches(v) for c in self.clauses)", "return any(c.matches(v) for c in self.clauses) or not self.clauses"),)),
        BugSpec("sv_11_op_order_gt_before_gte", "precedence_bug", "'>' checked before '>=' breaks parsing of '>=1.0.0'",
                "Parsing '>=1.0.0' matches '>' and fails parsing '=1.0.0'.", (("semverpkg/constraint.py", 'for op in (">=", "<=", "==", "!=", ">", "<"):', 'for op in (">", "<", ">=", "<=", "==", "!="):'),)),
        BugSpec("sv_12_neq_clause", "logic_bug", "'!=' constraint operator inverted",
                "`!=1.5.0` matches 1.5.0 instead of excluding it.", (("semverpkg/constraint.py", 'if self.op == "!=":\n            return v != self.ver', 'if self.op == "!=":\n            return v == self.ver'),)),
        BugSpec("sv_13_registry_oldest_first", "logic_bug", "Registry returns oldest versions first instead of newest",
                "Solver picks oldest version instead of newest compatible version.", (("semverpkg/registry.py", "return sorted(self._packages[name].keys(), reverse=True)", "return sorted(self._packages[name].keys(), reverse=False)"),)),
        BugSpec("sv_14_solver_no_backtrack", "logic_bug", "Solver fails immediately on first candidate conflict instead of backtracking",
                "When app 2.0.0 conflicts with plugin 1.0.0, solver raises ValueError instead of trying app 1.5.0.", (("semverpkg/solver.py", "if sol is not None:\n                return sol", "return sol"),)),
        BugSpec("sv_15_solver_ignores_chosen_conflict", "state_mutation", "Solver fails to validate new constraints against already-chosen packages",
                "Solver returns incompatible versions when a later package constrains an already chosen dependency.", (("semverpkg/solver.py", "if dep_name in chosen and not dep_c.matches(chosen[dep_name]):\n                    conflict = True\n                    break", "if False:\n                    break"),)),
        BugSpec("sv_16_solver_mutates_reqs", "state_mutation", "Backtracking mutates shared pending_reqs across branches",
                "Failed branch constraints leak into sibling backtrack branches.", (("semverpkg/solver.py", "next_reqs = {k: list(v) for k, v in pending_reqs.items()}", "next_reqs = pending_reqs"),)),
        BugSpec("sv_17_num_vs_alpha_pre", "logic_bug", "Numeric prerelease identifier sorts after alphanumeric identifier",
                "Per SemVer 2.0, numeric identifiers always have lower precedence than non-numeric (1 < beta).", (("semverpkg/version.py", "parts.append((0, int(ident)))\n        else:\n            parts.append((1, ident))", "parts.append((1, int(ident)))\n        else:\n            parts.append((0, ident))"),)),
        BugSpec("sv_18_gte_strict", "off_by_one", "'>=' clause uses strict '>'",
                "`^0.0.3` fails to match exact `0.0.3`.", (("semverpkg/constraint.py", 'if self.op == ">=":\n            return v >= self.ver', 'if self.op == ">=":\n            return v > self.ver'),)),
        BugSpec("sv_19_tilde_upper_incl", "off_by_one", "Tilde upper bound is inclusive '<=' instead of '<'",
                "`~1.2.3` matches `1.3.0`.", (("semverpkg/constraint.py", 'upper = Version(v.major, v.minor + 1, 0)\n    return [_Clause(">=", v), _Clause("<", upper)]', 'upper = Version(v.major, v.minor + 1, 0)\n    return [_Clause(">=", v), _Clause("<=", upper)]'),)),
        BugSpec("sv_20_solver_skips_unsat_err", "error_handling", "Unsatisfiable dependency returns empty dict instead of raising ValueError",
                "resolve_dependencies must raise ValueError when no valid assignment exists.", (("semverpkg/solver.py", 'if result is None:\n        raise ValueError(f"Unsatisfiable dependencies for {requirements}")', 'if result is None:\n        return {}'),)),
        BugSpec("sv_21_cross_caret_and_pre", "cross_module", "Caret major bump off-by-one and Version.__hash__ includes build metadata",
                "`^1.2.3` bumps to 3.0.0 and build metadata breaks dict key equivalence.", (
                    ("semverpkg/constraint.py", "upper = Version(v.major + 1, 0, 0)", "upper = Version(v.major + 2, 0, 0)"),
                    ("semverpkg/version.py", "return hash(self._cmp_key())", "return hash((self._cmp_key(), self.build))"),
                )),
    ),
)

# ===========================================================================
# REPO 12: rate_limiter (Token bucket + sliding window + circuit breaker + retry)
# ===========================================================================
_REPO_RATE_LIMITER = RepoBlueprint(
    repo_id="rate_limiter",
    split="train",
    summary="Token bucket & sliding window rate limiters, circuit breaker, and gateway retry policy",
    files={
        "ratelimit/__init__.py": (
            "from .clock import FakeClock\n"
            "from .bucket import TokenBucket\n"
            "from .window import SlidingWindowLimiter\n"
            "from .breaker import BreakerState, CircuitBreaker\n"
            "from .gateway import ServiceGateway, RateLimitError, CircuitOpenError\n\n"
            "__all__ = ['FakeClock', 'TokenBucket', 'SlidingWindowLimiter', 'BreakerState', "
            "'CircuitBreaker', 'ServiceGateway', 'RateLimitError', 'CircuitOpenError']\n"
        ),
        "ratelimit/clock.py": '''from __future__ import annotations


class FakeClock:
    def __init__(self, start: float = 0.0) -> None:
        self._t = float(start)

    def now(self) -> float:
        return self._t

    def sleep(self, seconds: float) -> None:
        if seconds < 0:
            raise ValueError("seconds must be non-negative")
        self._t += float(seconds)
''',
        "ratelimit/bucket.py": '''from __future__ import annotations
from .clock import FakeClock


class TokenBucket:
    def __init__(self, capacity: float, refill_rate: float, *, clock: FakeClock | None = None) -> None:
        if capacity <= 0 or refill_rate <= 0:
            raise ValueError("capacity and refill_rate must be positive")
        self.capacity = float(capacity)
        self.refill_rate = float(refill_rate)
        self.clock = clock or FakeClock()
        self.tokens = float(capacity)
        self._last = self.clock.now()

    def _refill(self) -> None:
        now = self.clock.now()
        elapsed = max(0.0, now - self._last)
        if elapsed > 0:
            self.tokens = min(self.capacity, self.tokens + elapsed * self.refill_rate)
            self._last = now

    def allow(self, cost: float = 1.0) -> bool:
        if cost <= 0:
            raise ValueError("cost must be positive")
        self._refill()
        if self.tokens >= cost:
            self.tokens -= cost
            return True
        return False

    def time_until_available(self, cost: float = 1.0) -> float:
        self._refill()
        if self.tokens >= cost:
            return 0.0
        return (cost - self.tokens) / self.refill_rate
''',
        "ratelimit/window.py": '''from __future__ import annotations
from collections import deque
from .clock import FakeClock


class SlidingWindowLimiter:
    def __init__(self, limit: int, window_s: float, *, clock: FakeClock | None = None) -> None:
        if limit <= 0 or window_s <= 0:
            raise ValueError("limit and window_s must be positive")
        self.limit = limit
        self.window_s = float(window_s)
        self.clock = clock or FakeClock()
        self._events: deque[float] = deque()

    def _prune(self, now: float) -> None:
        cutoff = now - self.window_s
        while self._events and self._events[0] <= cutoff:
            self._events.popleft()

    def allow(self) -> bool:
        now = self.clock.now()
        self._prune(now)
        if len(self._events) < self.limit:
            self._events.append(now)
            return True
        return False

    def remaining(self) -> int:
        self._prune(self.clock.now())
        return max(0, self.limit - len(self._events))
''',
        "ratelimit/breaker.py": '''from __future__ import annotations
from enum import Enum
from .clock import FakeClock


class BreakerState(str, Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreaker:
    def __init__(
        self,
        *,
        failure_threshold: int = 3,
        recovery_timeout: float = 10.0,
        success_threshold: int = 2,
        clock: FakeClock | None = None,
    ) -> None:
        self.failure_threshold = failure_threshold
        self.recovery_timeout = float(recovery_timeout)
        self.success_threshold = success_threshold
        self.clock = clock or FakeClock()
        self.state = BreakerState.CLOSED
        self.failures = 0
        self.half_open_successes = 0
        self._opened_at: float | None = None

    def _refresh(self) -> None:
        if self.state == BreakerState.OPEN and self._opened_at is not None:
            if self.clock.now() - self._opened_at >= self.recovery_timeout:
                self.state = BreakerState.HALF_OPEN
                self.half_open_successes = 0

    def allow_request(self) -> bool:
        self._refresh()
        return self.state != BreakerState.OPEN

    def record_success(self) -> None:
        self._refresh()
        if self.state == BreakerState.HALF_OPEN:
            self.half_open_successes += 1
            if self.half_open_successes >= self.success_threshold:
                self.state = BreakerState.CLOSED
                self.failures = 0
                self.half_open_successes = 0
                self._opened_at = None
        else:
            self.failures = 0

    def record_failure(self) -> None:
        self._refresh()
        if self.state == BreakerState.HALF_OPEN:
            self.state = BreakerState.OPEN
            self._opened_at = self.clock.now()
            self.half_open_successes = 0
            return
        self.failures += 1
        if self.failures >= self.failure_threshold:
            self.state = BreakerState.OPEN
            self._opened_at = self.clock.now()
''',
        "ratelimit/gateway.py": '''from __future__ import annotations
from typing import Any, Callable
from .breaker import CircuitBreaker
from .bucket import TokenBucket
from .clock import FakeClock


class RateLimitError(RuntimeError):
    pass


class CircuitOpenError(RuntimeError):
    pass


class ServiceGateway:
    def __init__(
        self,
        *,
        bucket: TokenBucket,
        breaker: CircuitBreaker,
        clock: FakeClock,
        max_retries: int = 2,
        base_backoff: float = 1.0,
    ) -> None:
        self.bucket = bucket
        self.breaker = breaker
        self.clock = clock
        self.max_retries = max_retries
        self.base_backoff = base_backoff

    def call(self, fn: Callable[[], Any], *, cost: float = 1.0) -> Any:
        if not self.breaker.allow_request():
            raise CircuitOpenError("Circuit breaker is open")
        if not self.bucket.allow(cost=cost):
            raise RateLimitError("Rate limit exceeded")

        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                res = fn()
                self.breaker.record_success()
                return res
            except Exception as exc:
                last_exc = exc
                self.breaker.record_failure()
                if attempt < self.max_retries and self.breaker.allow_request():
                    self.clock.sleep(self.base_backoff * (2 ** attempt))
                else:
                    break
        assert last_exc is not None
        raise last_exc
''',
        "tests/test_smoke.py": '''from ratelimit import FakeClock, TokenBucket


def test_smoke():
    b = TokenBucket(capacity=2, refill_rate=1.0, clock=FakeClock())
    assert b.allow() is True and b.allow() is True and b.allow() is False
''',
    },
    hidden_tests={
        "tests/test_hidden.py": '''import pytest
from ratelimit import FakeClock, TokenBucket, SlidingWindowLimiter, BreakerState, CircuitBreaker, ServiceGateway, RateLimitError, CircuitOpenError


def test_token_bucket_refill_cap_and_wait():
    clk = FakeClock(0.0)
    b = TokenBucket(capacity=5, refill_rate=2.0, clock=clk)
    assert b.allow(4.0) is True
    assert b.allow(2.0) is False
    assert b.time_until_available(2.0) == pytest.approx(0.5)
    clk.sleep(10.0)  # must cap at capacity=5, not 21
    assert b.allow(5.0) is True
    assert b.allow(0.1) is False
    with pytest.raises(ValueError):
        b.allow(0.0)


def test_sliding_window_exact_boundary():
    clk = FakeClock(0.0)
    sw = SlidingWindowLimiter(limit=2, window_s=5.0, clock=clk)
    assert sw.allow() is True
    clk.sleep(2.0)
    assert sw.allow() is True
    assert sw.remaining() == 0
    assert sw.allow() is False
    clk.sleep(3.0)  # t=5.0 -> event at t=0.0 expires (0.0 <= 5.0 - 5.0)
    assert sw.remaining() == 1
    assert sw.allow() is True
    assert sw.allow() is False


def test_circuit_breaker_lifecycle():
    clk = FakeClock(0.0)
    cb = CircuitBreaker(failure_threshold=2, recovery_timeout=10.0, success_threshold=2, clock=clk)
    cb.record_failure()
    cb.record_success()  # resets consecutive failure count
    cb.record_failure()
    assert cb.state == BreakerState.CLOSED
    cb.record_failure()
    assert cb.state == BreakerState.OPEN and cb.allow_request() is False
    clk.sleep(9.9)
    assert cb.allow_request() is False
    clk.sleep(0.1)  # t=10.0 -> transitions to HALF_OPEN
    assert cb.allow_request() is True and cb.state == BreakerState.HALF_OPEN
    cb.record_success()
    assert cb.state == BreakerState.HALF_OPEN
    cb.record_failure()  # failure in HALF_OPEN immediately re-opens and resets half_open_successes!
    assert cb.state == BreakerState.OPEN and cb.half_open_successes == 0
    clk.sleep(10.0)
    assert cb.allow_request() is True
    cb.record_success()
    cb.record_success()
    assert cb.state == BreakerState.CLOSED


def test_service_gateway_retries_and_short_circuit():
    clk = FakeClock(0.0)
    b = TokenBucket(capacity=10, refill_rate=1.0, clock=clk)
    cb = CircuitBreaker(failure_threshold=2, recovery_timeout=10.0, success_threshold=1, clock=clk)
    gw = ServiceGateway(bucket=b, breaker=cb, clock=clk, max_retries=4, base_backoff=1.0)
    attempts = {"n": 0}

    def flaky():
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise RuntimeError("transient")
        return "ok"

    assert gw.call(flaky) == "ok"
    assert clk.now() == pytest.approx(1.0)
    # Two failures open breaker and must stop retrying immediately (only 2 calls, not 5)
    down_calls = {"n": 0}

    def always_down():
        down_calls["n"] += 1
        raise RuntimeError("down")

    with pytest.raises(RuntimeError):
        gw.call(always_down)
    assert cb.state == BreakerState.OPEN and down_calls["n"] == 2
    with pytest.raises(CircuitOpenError):
        gw.call(lambda: "nope")
    # Recovery via successful call closes breaker again
    clk.sleep(10.0)
    assert gw.call(lambda: "ok", cost=8.0) == "ok"
    assert cb.state == BreakerState.CLOSED
    with pytest.raises(RateLimitError):
        gw.call(lambda: "ok", cost=9.0)
    # max_retries=0 still executes the initial call once
    gw0 = ServiceGateway(bucket=TokenBucket(5, 1.0, clock=clk), breaker=CircuitBreaker(clock=clk), clock=clk, max_retries=0)
    assert gw0.call(lambda: "once") == "once"
'''
    },
    bugs=(
        BugSpec("rl_01_bucket_uncapped", "logic_bug", "TokenBucket refills beyond capacity",
                "Idle bucket accumulates unlimited tokens past capacity.", (("ratelimit/bucket.py", "self.tokens = min(self.capacity, self.tokens + elapsed * self.refill_rate)", "self.tokens = self.tokens + elapsed * self.refill_rate"),)),
        BugSpec("rl_02_bucket_last_not_updated", "state_mutation", "TokenBucket does not update _last timestamp after refill",
                "Subsequent calls re-credit the same elapsed duration repeatedly.", (("ratelimit/bucket.py", "self.tokens = min(self.capacity, self.tokens + elapsed * self.refill_rate)\n            self._last = now", "self.tokens = min(self.capacity, self.tokens + elapsed * self.refill_rate)"),)),
        BugSpec("rl_03_bucket_strict_gt", "off_by_one", "TokenBucket rejects request when tokens == cost",
                "Spending exact remaining capacity fails.", (("ratelimit/bucket.py", "if self.tokens >= cost:\n            self.tokens -= cost", "if self.tokens > cost:\n            self.tokens -= cost"),)),
        BugSpec("rl_04_bucket_wait_mul", "logic_bug", "time_until_available multiplies by refill_rate instead of dividing",
                "Wait duration is inverted when refill_rate != 1.", (("ratelimit/bucket.py", "return (cost - self.tokens) / self.refill_rate", "return (cost - self.tokens) * self.refill_rate"),)),
        BugSpec("rl_05_bucket_nonpos_cost", "validation_bug", "TokenBucket.allow accepts zero/negative cost",
                "allow(0.0) should raise ValueError.", (("ratelimit/bucket.py", 'if cost <= 0:\n            raise ValueError("cost must be positive")', 'if cost < 0:\n            raise ValueError("cost must be positive")'),)),
        BugSpec("rl_06_sw_boundary_strict", "off_by_one", "SlidingWindow fails to expire events exactly window_s old",
                "Event at t=0.0 is still counted at t=5.0 for window_s=5.0.", (("ratelimit/window.py", "while self._events and self._events[0] <= cutoff:", "while self._events and self._events[0] < cutoff:"),)),
        BugSpec("rl_07_sw_limit_offbyone", "off_by_one", "SlidingWindow allows limit + 1 requests per window",
                "Condition uses <= instead of < for limit check.", (("ratelimit/window.py", "if len(self._events) < self.limit:", "if len(self._events) <= self.limit:"),)),
        BugSpec("rl_08_sw_remaining_no_prune", "state_mutation", "SlidingWindow.remaining does not prune expired events",
                "remaining() returns 0 even after old timestamps have expired.", (("ratelimit/window.py", "def remaining(self) -> int:\n        self._prune(self.clock.now())", "def remaining(self) -> int:\n        pass"),)),
        BugSpec("rl_09_cb_success_no_reset", "state_mutation", "CircuitBreaker.record_success fails to reset failure count in CLOSED state",
                "Non-consecutive failures accumulate and trip the breaker.", (("ratelimit/breaker.py", "else:\n            self.failures = 0", "else:\n            pass"),)),
        BugSpec("rl_10_cb_recovery_strict", "off_by_one", "CircuitBreaker stays OPEN at exact recovery_timeout",
                "Breaker fails to transition to HALF_OPEN at t = opened_at + recovery_timeout.", (("ratelimit/breaker.py", "if self.clock.now() - self._opened_at >= self.recovery_timeout:", "if self.clock.now() - self._opened_at > self.recovery_timeout:"),)),
        BugSpec("rl_11_cb_half_open_fail", "state_mutation", "Failure in HALF_OPEN does not immediately re-open circuit",
                "Failed probe during HALF_OPEN leaves circuit HALF_OPEN.", (("ratelimit/breaker.py", "if self.state == BreakerState.HALF_OPEN:\n            self.state = BreakerState.OPEN\n            self._opened_at = self.clock.now()\n            self.half_open_successes = 0\n            return", "if False:\n            return"),)),
        BugSpec("rl_12_cb_half_open_closes_early", "off_by_one", "CircuitBreaker closes after 1 HALF_OPEN success even when success_threshold=2",
                "Breaker transitions from HALF_OPEN to CLOSED prematurely.", (("ratelimit/breaker.py", "if self.half_open_successes >= self.success_threshold:", "if self.half_open_successes >= 1:"),)),
        BugSpec("rl_13_cb_fail_threshold_offbyone", "off_by_one", "CircuitBreaker requires failure_threshold + 1 failures to open",
                "Condition checks > instead of >= against failure_threshold.", (("ratelimit/breaker.py", "if self.failures >= self.failure_threshold:", "if self.failures > self.failure_threshold:"),)),
        BugSpec("rl_14_gw_no_breaker_check", "logic_bug", "ServiceGateway does not check CircuitBreaker before calling",
                "Requests execute even when breaker is OPEN instead of raising CircuitOpenError.", (("ratelimit/gateway.py", 'if not self.breaker.allow_request():\n            raise CircuitOpenError("Circuit breaker is open")', 'if False:\n            raise CircuitOpenError("Circuit breaker is open")'),)),
        BugSpec("rl_15_gw_no_bucket_check", "logic_bug", "ServiceGateway ignores TokenBucket rate limit",
                "Calls exceeding token bucket capacity succeed instead of raising RateLimitError.", (("ratelimit/gateway.py", 'if not self.bucket.allow(cost=cost):\n            raise RateLimitError("Rate limit exceeded")', 'if False:\n            raise RateLimitError("Rate limit exceeded")'),)),
        BugSpec("rl_16_gw_no_sleep_backoff", "logic_bug", "ServiceGateway retries immediately without exponential backoff sleep",
                "Retry loop forgets to sleep base_backoff * 2**attempt.", (("ratelimit/gateway.py", "self.clock.sleep(self.base_backoff * (2 ** attempt))", "pass"),)),
        BugSpec("rl_17_gw_retries_after_open", "cross_module", "ServiceGateway keeps retrying even after breaker opens",
                "Retry loop ignores self.breaker.allow_request() after failure trips breaker.", (("ratelimit/gateway.py", "if attempt < self.max_retries and self.breaker.allow_request():", "if attempt < self.max_retries:"),)),
        BugSpec("rl_18_gw_no_record_success", "cross_module", "ServiceGateway fails to notify CircuitBreaker on success",
                "Breaker never recovers from HALF_OPEN to CLOSED after successful gateway call.", (("ratelimit/gateway.py", "res = fn()\n                self.breaker.record_success()\n                return res", "res = fn()\n                return res"),)),
        BugSpec("rl_19_gw_no_record_failure", "cross_module", "ServiceGateway fails to notify CircuitBreaker on exception",
                "Repeated failures never trip the breaker.", (("ratelimit/gateway.py", "last_exc = exc\n                self.breaker.record_failure()", "last_exc = exc"),)),
        BugSpec("rl_20_gw_zero_retries_skips_call", "off_by_one", "ServiceGateway runs max_retries attempts instead of max_retries + 1",
                "Initial attempt is not counted separately from retries.", (("ratelimit/gateway.py", "for attempt in range(self.max_retries + 1):", "for attempt in range(self.max_retries):"),)),
        BugSpec("rl_21_cross_bucket_and_breaker", "cross_module", "TokenBucket doesn't deduct cost and CircuitBreaker doesn't refresh on allow_request",
                "Tokens are never consumed and open breaker never transitions to HALF_OPEN.", (
                    ("ratelimit/bucket.py", "if self.tokens >= cost:\n            self.tokens -= cost\n            return True", "if self.tokens >= cost:\n            return True"),
                    ("ratelimit/breaker.py", "def allow_request(self) -> bool:\n        self._refresh()", "def allow_request(self) -> bool:\n        pass"),
                )),
    ),
)

# ===========================================================================
# REPO 13 (HELD-OUT EVAL): kv_wal_store (WAL transactional KV store)
# ===========================================================================
_REPO_KV_WAL_STORE = RepoBlueprint(
    repo_id="kv_wal_store",
    split="test",
    summary="Write-ahead-log transactional KV store with snapshots, rollback, compaction, prefix scan, and TTL",
    files={
        "kvwal/__init__.py": (
            "from .wal import WalRecord, WriteAheadLog\n"
            "from .tx import Transaction\n"
            "from .compactor import compact_wal\n"
            "from .store import KVStore\n\n"
            "__all__ = ['WalRecord', 'WriteAheadLog', 'Transaction', 'compact_wal', 'KVStore']\n"
        ),
        "kvwal/wal.py": '''from __future__ import annotations
from dataclasses import dataclass
import json
from typing import Any


@dataclass(frozen=True)
class WalRecord:
    lsn: int
    op: str  # "PUT" | "DEL"
    key: str
    value: Any = None
    expires_at: float | None = None

    def serialize(self) -> str:
        return json.dumps(
            {"lsn": self.lsn, "op": self.op, "key": self.key, "value": self.value, "expires_at": self.expires_at},
            sort_keys=True,
        )

    @classmethod
    def deserialize(cls, line: str) -> WalRecord:
        d = json.loads(line)
        return cls(
            lsn=int(d["lsn"]),
            op=str(d["op"]),
            key=str(d["key"]),
            value=d.get("value"),
            expires_at=d.get("expires_at"),
        )


class WriteAheadLog:
    def __init__(self) -> None:
        self._lines: list[str] = []
        self._next_lsn: int = 1

    def append(self, op: str, key: str, value: Any = None, expires_at: float | None = None) -> WalRecord:
        rec = WalRecord(lsn=self._next_lsn, op=op, key=key, value=value, expires_at=expires_at)
        self._next_lsn += 1
        self._lines.append(rec.serialize())
        return rec

    def records(self) -> list[WalRecord]:
        return [WalRecord.deserialize(ln) for ln in self._lines]

    def replace_lines(self, records: list[WalRecord]) -> None:
        self._lines = [r.serialize() for r in records]
        if records:
            self._next_lsn = max(r.lsn for r in records) + 1

    def __len__(self) -> int:
        return len(self._lines)
''',
        "kvwal/compactor.py": '''from __future__ import annotations
from .wal import WalRecord, WriteAheadLog


def compact_wal(wal: WriteAheadLog, *, now: float) -> int:
    """Keep only the latest non-expired PUT per live key; drop overwritten & deleted keys."""
    latest: dict[str, WalRecord] = {}
    for rec in wal.records():
        if rec.op == "DEL":
            latest.pop(rec.key, None)
        elif rec.op == "PUT":
            latest[rec.key] = rec
    kept: list[WalRecord] = []
    for rec in sorted(latest.values(), key=lambda r: r.lsn):
        if rec.expires_at is not None and now >= rec.expires_at:
            continue
        kept.append(rec)
    before = len(wal)
    wal.replace_lines(kept)
    return before - len(kept)
''',
        "kvwal/tx.py": '''from __future__ import annotations
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from .store import KVStore

_TOMBSTONE = object()


class Transaction:
    """Atomic buffered transaction with read-your-own-writes and rollback."""

    def __init__(self, store: KVStore) -> None:
        self._store = store
        self._writes: dict[str, tuple[Any, float | None]] = {}
        self._closed = False

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("Transaction is already closed")

    def put(self, key: str, value: Any, *, ttl: float | None = None) -> None:
        self._check_open()
        if ttl is not None and ttl <= 0:
            raise ValueError("ttl must be positive")
        exp = (self._store.now + ttl) if ttl is not None else None
        self._writes[key] = (value, exp)

    def delete(self, key: str) -> None:
        self._check_open()
        self._writes[key] = (_TOMBSTONE, None)

    def get(self, key: str, default: Any = None) -> Any:
        self._check_open()
        if key in self._writes:
            val, exp = self._writes[key]
            if val is _TOMBSTONE:
                return default
            if exp is not None and self._store.now >= exp:
                return default
            return val
        return self._store.get(key, default=default)

    def commit(self) -> int:
        self._check_open()
        count = 0
        for key, (val, exp) in self._writes.items():
            if val is _TOMBSTONE:
                self._store._apply_delete(key)
            else:
                self._store._apply_put(key, val, expires_at=exp)
            count += 1
        self._writes.clear()
        self._closed = True
        return count

    def rollback(self) -> None:
        self._check_open()
        self._writes.clear()
        self._closed = True
''',
        "kvwal/store.py": '''from __future__ import annotations
from typing import Any
from .compactor import compact_wal
from .tx import Transaction
from .wal import WriteAheadLog


class KVStore:
    def __init__(self, *, start_time: float = 0.0, wal: WriteAheadLog | None = None) -> None:
        self.now = float(start_time)
        self.wal = wal or WriteAheadLog()
        self._data: dict[str, tuple[Any, float | None]] = {}
        if len(self.wal) > 0:
            self._replay()

    def _replay(self) -> None:
        self._data.clear()
        for rec in self.wal.records():
            if rec.op == "DEL":
                self._data.pop(rec.key, None)
            elif rec.op == "PUT":
                self._data[rec.key] = (rec.value, rec.expires_at)

    def advance_time(self, seconds: float) -> None:
        if seconds < 0:
            raise ValueError("Cannot move time backwards")
        self.now += float(seconds)

    def _apply_put(self, key: str, value: Any, *, expires_at: float | None) -> None:
        self.wal.append("PUT", key, value=value, expires_at=expires_at)
        self._data[key] = (value, expires_at)

    def _apply_delete(self, key: str) -> bool:
        existed = key in self._data
        self.wal.append("DEL", key)
        self._data.pop(key, None)
        return existed

    def put(self, key: str, value: Any, *, ttl: float | None = None) -> None:
        if ttl is not None and ttl <= 0:
            raise ValueError("ttl must be positive")
        exp = (self.now + ttl) if ttl is not None else None
        self._apply_put(key, value, expires_at=exp)

    def get(self, key: str, default: Any = None) -> Any:
        entry = self._data.get(key)
        if entry is None:
            return default
        val, exp = entry
        if exp is not None and self.now >= exp:
            self._data.pop(key, None)
            return default
        return val

    def delete(self, key: str) -> bool:
        return self._apply_delete(key)

    def scan_prefix(self, prefix: str) -> list[tuple[str, Any]]:
        out: list[tuple[str, Any]] = []
        for k in sorted(list(self._data.keys())):
            if not k.startswith(prefix):
                continue
            val, exp = self._data[k]
            if exp is not None and self.now >= exp:
                self._data.pop(k, None)
                continue
            out.append((k, val))
        return out

    def range_scan(self, start_key: str, end_key: str) -> list[tuple[str, Any]]:
        """Inclusive start_key, exclusive end_key sorted range scan."""
        out: list[tuple[str, Any]] = []
        for k in sorted(list(self._data.keys())):
            if start_key <= k < end_key:
                val, exp = self._data[k]
                if exp is not None and self.now >= exp:
                    self._data.pop(k, None)
                    continue
                out.append((k, val))
        return out

    def begin(self) -> Transaction:
        return Transaction(self)

    def compact(self) -> int:
        return compact_wal(self.wal, now=self.now)

    @classmethod
    def recover(cls, wal: WriteAheadLog, *, now: float = 0.0) -> KVStore:
        return cls(start_time=now, wal=wal)
''',
        "tests/test_smoke.py": '''from kvwal import KVStore


def test_smoke():
    s = KVStore()
    s.put("a", 1)
    assert s.get("a") == 1
''',
    },
    hidden_tests={
        "tests/test_hidden.py": '''import pytest
from kvwal import KVStore


def test_put_get_ttl_and_delete():
    s = KVStore(start_time=10.0)
    s.put("k1", "v1", ttl=5.0)
    s.put("k2", None)
    assert s.get("k1") == "v1"
    assert s.get("k2", default="MISS") is None
    s.advance_time(5.0)
    assert s.get("k1", default="MISS") == "MISS"
    assert s.delete("k2") is True
    assert s.delete("k2") is False
    with pytest.raises(ValueError):
        s.put("bad", 1, ttl=0.0)
    with pytest.raises(ValueError):
        s.advance_time(-1.0)


def test_prefix_and_range_scans():
    s = KVStore()
    s.put("user:2", "Bob")
    s.put("user:1", "Alice")
    s.put("user:3", "Temp", ttl=2.0)
    s.put("post:1", "Hello")
    s.advance_time(2.0)
    assert s.scan_prefix("user:") == [("user:1", "Alice"), ("user:2", "Bob")]
    assert s.range_scan("user:1", "user:2") == [("user:1", "Alice")]


def test_transactions_read_your_writes_and_rollback():
    s = KVStore()
    s.put("x", 1)
    tx = s.begin()
    tx.put("x", 2)
    tx.put("y", 3)
    assert tx.get("x") == 2 and tx.get("y") == 3
    assert s.get("x") == 1 and s.get("y") is None  # isolation before commit
    tx.rollback()
    assert s.get("x") == 1 and s.get("y") is None
    with pytest.raises(RuntimeError):
        tx.put("z", 4)

    tx2 = s.begin()
    tx2.delete("x")
    assert tx2.get("x", default="GONE") == "GONE"
    tx2.put("z", 9)
    assert tx2.commit() == 2
    assert s.get("x") is None and s.get("z") == 9
    with pytest.raises(RuntimeError):
        tx2.commit()


def test_wal_recovery_and_compaction():
    s = KVStore()
    s.put("a", 1)
    s.put("a", 2)
    s.put("b", 3)
    s.delete("b")
    s.put("c", 4, ttl=5.0)
    # Check strictly increasing LSNs & uncompacted DEL replay
    raw_lsns = [r.lsn for r in s.wal.records()]
    assert raw_lsns == [1, 2, 3, 4, 5]
    pre_compact_rec = KVStore.recover(s.wal, now=s.now)
    assert pre_compact_rec.get("b") is None and pre_compact_rec.get("a") == 2
    s.advance_time(5.0)
    dropped = s.compact()
    assert dropped == 4 and len(s.wal) == 1
    s.put("d", 10)
    assert s.wal.records()[-1].lsn > s.wal.records()[0].lsn

    recovered = KVStore.recover(s.wal, now=s.now)
    assert recovered.get("a") == 2
    assert recovered.get("b") is None
    assert recovered.get("c") is None
    assert recovered.get("d") == 10
'''
    },
    bugs=(
        BugSpec("kv_01_ttl_boundary", "off_by_one", "KVStore.get returns expired entry at exact expires_at",
                "Entry with ttl=5.0 is still returned at t=start+5.0.", (("kvwal/store.py", "if exp is not None and self.now >= exp:\n            self._data.pop(key, None)\n            return default", "if exp is not None and self.now > exp:\n            self._data.pop(key, None)\n            return default"),)),
        BugSpec("kv_02_zero_ttl", "validation_bug", "put() allows ttl=0",
                "put() with ttl <= 0 must raise ValueError.", (("kvwal/store.py", 'if ttl is not None and ttl <= 0:\n            raise ValueError("ttl must be positive")', 'if ttl is not None and ttl < 0:\n            raise ValueError("ttl must be positive")'),)),
        BugSpec("kv_03_neg_advance", "validation_bug", "advance_time allows negative delta",
                "Moving clock backwards must raise ValueError.", (("kvwal/store.py", 'if seconds < 0:\n            raise ValueError("Cannot move time backwards")', 'if False:\n            raise ValueError("Cannot move time backwards")'),)),
        BugSpec("kv_04_scan_prefix_expired", "edge_case", "scan_prefix returns expired keys",
                "Expired keys appear in scan_prefix results.", (("kvwal/store.py", "if exp is not None and self.now >= exp:\n                self._data.pop(k, None)\n                continue\n            out.append((k, val))", "out.append((k, val))"),)),
        BugSpec("kv_05_scan_prefix_unsorted", "logic_bug", "scan_prefix returns keys in insertion order instead of sorted order",
                "scan_prefix must return keys sorted lexicographically.", (("kvwal/store.py", "for k in sorted(list(self._data.keys())):\n            if not k.startswith(prefix):", "for k in list(self._data.keys()):\n            if not k.startswith(prefix):"),)),
        BugSpec("kv_06_range_scan_end_inclusive", "off_by_one", "range_scan treats end_key as inclusive instead of exclusive",
                "range_scan('user:1', 'user:2') includes 'user:2'.", (("kvwal/store.py", "if start_key <= k < end_key:", "if start_key <= k <= end_key:"),)),
        BugSpec("kv_07_tx_no_ryw", "logic_bug", "Transaction.get ignores buffered uncommitted writes",
                "Read-your-own-writes fails inside an open Transaction.", (("kvwal/tx.py", "if key in self._writes:", "if False:"),)),
        BugSpec("kv_08_tx_delete_tombstone", "logic_bug", "Transaction.get returns deleted key from store instead of default",
                "Deleting a key inside a transaction still reads the old committed value.", (("kvwal/tx.py", "if val is _TOMBSTONE:\n                return default", "if False:\n                return default"),)),
        BugSpec("kv_09_tx_rollback_commits", "state_mutation", "Transaction.rollback fails to mark transaction closed",
                "Closed transaction still allows puts after rollback.", (("kvwal/tx.py", "def rollback(self) -> None:\n        self._check_open()\n        self._writes.clear()\n        self._closed = True", "def rollback(self) -> None:\n        self._check_open()\n        self._writes.clear()"),)),
        BugSpec("kv_10_tx_double_commit", "state_mutation", "Transaction.commit can be called twice",
                "Calling commit() on an already-committed transaction should raise RuntimeError.", (("kvwal/tx.py", "self._writes.clear()\n        self._closed = True\n        return count", "self._writes.clear()\n        return count"),)),
        BugSpec("kv_11_tx_writes_immediately", "state_mutation", "Transaction.put writes straight to store instead of buffering",
                "Uncommitted writes become visible to KVStore before commit and survive rollback.", (("kvwal/tx.py", "self._writes[key] = (value, exp)", "self._store._apply_put(key, value, expires_at=exp)\n        self._writes[key] = (value, exp)"),)),
        BugSpec("kv_12_wal_no_append_del", "state_mutation", "_apply_delete forgets to write DEL record to WAL",
                "Deleted keys reappear after WAL recovery.", (("kvwal/store.py", 'existed = key in self._data\n        self.wal.append("DEL", key)', 'existed = key in self._data'),)),
        BugSpec("kv_13_wal_replay_skips_del", "logic_bug", "_replay ignores DEL records in WAL",
                "Recovered KVStore resurrects deleted keys.", (("kvwal/store.py", 'if rec.op == "DEL":\n                self._data.pop(rec.key, None)', 'if rec.op == "DEL":\n                pass'),)),
        BugSpec("kv_14_compact_keeps_deleted", "logic_bug", "compact_wal fails to drop deleted keys",
                "Deleted keys remain in compacted WAL.", (("kvwal/compactor.py", 'if rec.op == "DEL":\n            latest.pop(rec.key, None)', 'if rec.op == "DEL":\n            latest[rec.key] = rec'),)),
        BugSpec("kv_15_compact_keeps_expired", "edge_case", "compact_wal keeps expired PUT records",
                "Expired keys are not removed during WAL compaction.", (("kvwal/compactor.py", "if rec.expires_at is not None and now >= rec.expires_at:\n            continue", "if False:\n            continue"),)),
        BugSpec("kv_16_compact_lsn_reset", "state_mutation", "replace_lines fails to advance _next_lsn past retained records",
                "New WAL writes after compaction reuse LSN 1.", (("kvwal/wal.py", "if records:\n            self._next_lsn = max(r.lsn for r in records) + 1", "self._next_lsn = 1"),)),
        BugSpec("kv_17_wal_lsn_constant", "state_mutation", "WriteAheadLog.append forgets to increment _next_lsn",
                "All WAL records get identical LSN=1.", (("kvwal/wal.py", "self._next_lsn += 1", "pass"),)),
        BugSpec("kv_18_store_no_replay_init", "cross_module", "KVStore.__init__ skips WAL replay on recovery",
                "KVStore.recover() returns an empty store.", (("kvwal/store.py", "if len(self.wal) > 0:\n            self._replay()", "pass"),)),
        BugSpec("kv_19_get_none_value", "edge_case", "KVStore.get treats stored None value as missing key",
                "Stored value None returns caller default instead of None.", (("kvwal/store.py", "entry = self._data.get(key)\n        if entry is None:\n            return default", "entry = self._data.get(key)\n        if entry is None or entry[0] is None:\n            return default"),)),
        BugSpec("kv_20_cross_tx_del_and_compact", "cross_module", "Transaction.commit ignores tombstones and compact returns wrong count",
                "Committed deletes do not remove keys from store and compact returns kept count instead of dropped count.", (
                    ("kvwal/tx.py", "if val is _TOMBSTONE:\n                self._store._apply_delete(key)", "if val is _TOMBSTONE:\n                pass"),
                    ("kvwal/compactor.py", "return before - len(kept)", "return len(kept)"),
                )),
    ),
)

# ===========================================================================
# REPO 14 (HELD-OUT EVAL): event_bus (Pub/Sub broker with wildcards, DLQ, ack, replay)
# ===========================================================================
_REPO_EVENT_BUS = RepoBlueprint(
    repo_id="event_bus",
    split="test",
    summary="Pub/Sub event broker with MQTT-style topic wildcards (+/#), consumer groups, retry/ack, DLQ, and replay",
    files={
        "eventbus/__init__.py": (
            "from .event import Event\n"
            "from .matcher import topic_matches\n"
            "from .queue import DeliveryRecord, SubscriptionQueue\n"
            "from .broker import EventBroker\n\n"
            "__all__ = ['Event', 'topic_matches', 'DeliveryRecord', 'SubscriptionQueue', 'EventBroker']\n"
        ),
        "eventbus/event.py": '''from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Event:
    event_id: int
    topic: str
    payload: Any
    headers: dict[str, str] = field(default_factory=dict)
''',
        "eventbus/matcher.py": '''from __future__ import annotations


def topic_matches(pattern: str, topic: str) -> bool:
    """Match dot-separated topic against pattern supporting '*' (single token) and '#' (zero or more tokens)."""
    if not pattern or not topic:
        return False
    p_parts = pattern.split(".")
    t_parts = topic.split(".")

    def match(pi: int, ti: int) -> bool:
        if pi == len(p_parts):
            return ti == len(t_parts)
        tok = p_parts[pi]
        if tok == "#":
            if pi == len(p_parts) - 1:
                return True
            return match(pi + 1, ti) or (ti < len(t_parts) and match(pi, ti + 1))
        if ti == len(t_parts):
            return False
        if tok == "*" or tok == t_parts[ti]:
            return match(pi + 1, ti + 1)
        return False

    return match(0, 0)
''',
        "eventbus/queue.py": '''from __future__ import annotations
from collections import deque
from dataclasses import dataclass
from .event import Event


@dataclass
class DeliveryRecord:
    event: Event
    attempts: int = 0
    acked: bool = False


class SubscriptionQueue:
    """Per-subscription queue supporting pull, ack, nack-with-retry, and DLQ routing."""

    def __init__(self, name: str, pattern: str, *, max_attempts: int = 3) -> None:
        if max_attempts <= 0:
            raise ValueError("max_attempts must be positive")
        self.name = name
        self.pattern = pattern
        self.max_attempts = max_attempts
        self._pending: deque[DeliveryRecord] = deque()
        self._in_flight: dict[int, DeliveryRecord] = {}
        self.dlq: list[Event] = []

    def enqueue(self, event: Event) -> None:
        self._pending.append(DeliveryRecord(event=event))

    def poll(self) -> Event | None:
        if not self._pending:
            return None
        rec = self._pending.popleft()
        rec.attempts += 1
        self._in_flight[rec.event.event_id] = rec
        return rec.event

    def ack(self, event_id: int) -> bool:
        rec = self._in_flight.pop(event_id, None)
        if rec is None:
            return False
        rec.acked = True
        return True

    def nack(self, event_id: int) -> str:
        """Negative-ack an in-flight event: requeue if attempts < max_attempts else move to DLQ."""
        rec = self._in_flight.pop(event_id, None)
        if rec is None:
            raise KeyError(f"Event {event_id} is not in-flight for {self.name}")
        if rec.attempts < self.max_attempts:
            self._pending.append(rec)
            return "requeued"
        self.dlq.append(rec.event)
        return "dlq"

    def pending_count(self) -> int:
        return len(self._pending)

    def in_flight_count(self) -> int:
        return len(self._in_flight)
''',
        "eventbus/broker.py": '''from __future__ import annotations
from typing import Any
from .event import Event
from .matcher import topic_matches
from .queue import SubscriptionQueue


class EventBroker:
    """Topic-routed broker with consumer groups (round-robin), replay history, and DLQ."""

    def __init__(self, *, max_history: int = 1000) -> None:
        if max_history <= 0:
            raise ValueError("max_history must be positive")
        self.max_history = max_history
        self._next_id = 1
        self._history: list[Event] = []
        self._subs: dict[str, SubscriptionQueue] = {}
        self._groups: dict[str, list[str]] = {}  # group_name -> list of sub names
        self._group_rr: dict[str, int] = {}
        self._sub_to_group: dict[str, str] = {}

    def subscribe(
        self,
        name: str,
        pattern: str,
        *,
        group: str | None = None,
        max_attempts: int = 3,
    ) -> SubscriptionQueue:
        if name in self._subs:
            raise ValueError(f"Duplicate subscription name: {name}")
        q = SubscriptionQueue(name=name, pattern=pattern, max_attempts=max_attempts)
        self._subs[name] = q
        if group is not None:
            self._groups.setdefault(group, []).append(name)
            self._group_rr.setdefault(group, 0)
            self._sub_to_group[name] = group
        return q

    def unsubscribe(self, name: str) -> bool:
        if name not in self._subs:
            return False
        del self._subs[name]
        grp = self._sub_to_group.pop(name, None)
        if grp is not None and grp in self._groups:
            self._groups[grp] = [s for s in self._groups[grp] if s != name]
            if not self._groups[grp]:
                del self._groups[grp]
                self._group_rr.pop(grp, None)
        return True

    def publish(self, topic: str, payload: Any, *, headers: dict[str, str] | None = None) -> Event:
        if not topic or topic.startswith(".") or topic.endswith(".") or ".." in topic:
            raise ValueError(f"Invalid topic: {topic!r}")
        ev = Event(event_id=self._next_id, topic=topic, payload=payload, headers=dict(headers or {}))
        self._next_id += 1
        self._history.append(ev)
        if len(self._history) > self.max_history:
            self._history = self._history[-self.max_history:]

        # 1. Deliver to standalone subscriptions
        for name, sub in self._subs.items():
            if name in self._sub_to_group:
                continue
            if topic_matches(sub.pattern, topic):
                sub.enqueue(ev)

        # 2. Deliver to at most ONE matching member per consumer group via round-robin
        for grp, members in self._groups.items():
            matching = [m for m in members if topic_matches(self._subs[m].pattern, topic)]
            if not matching:
                continue
            idx = self._group_rr[grp] % len(matching)
            chosen = matching[idx]
            self._group_rr[grp] = (idx + 1) % len(matching)
            self._subs[chosen].enqueue(ev)

        return ev

    def replay(self, sub_name: str, *, from_event_id: int = 1) -> int:
        if sub_name not in self._subs:
            raise KeyError(f"Unknown subscription: {sub_name}")
        sub = self._subs[sub_name]
        replayed = 0
        for ev in self._history:
            if ev.event_id >= from_event_id and topic_matches(sub.pattern, ev.topic):
                sub.enqueue(ev)
                replayed += 1
        return replayed
''',
        "tests/test_smoke.py": '''from eventbus import EventBroker


def test_smoke():
    b = EventBroker()
    q = b.subscribe("s1", "orders.*")
    b.publish("orders.created", {"id": 1})
    ev = q.poll()
    assert ev is not None and ev.payload == {"id": 1}
''',
    },
    hidden_tests={
        "tests/test_hidden.py": '''import pytest
from eventbus import EventBroker, topic_matches


def test_topic_wildcard_matching():
    assert topic_matches("orders.created", "orders.created") is True
    assert topic_matches("orders.*", "orders.created") is True
    assert topic_matches("orders.*", "orders.us.created") is False
    assert topic_matches("orders.#", "orders") is True
    assert topic_matches("orders.#", "orders.us.created") is True
    assert topic_matches("a.#.z", "a.z") is True
    assert topic_matches("a.#.z", "a.b.c.z") is True
    assert topic_matches("a.*.z", "a.b.c.z") is False
    assert topic_matches("", "a") is False


def test_ack_nack_retry_and_dlq():
    b = EventBroker()
    q = b.subscribe("worker", "jobs.*", max_attempts=2)
    ev = b.publish("jobs.run", "task1")
    e1 = q.poll()
    assert e1 is not None and e1.event_id == ev.event_id and q.in_flight_count() == 1
    assert q.nack(e1.event_id) == "requeued"
    assert q.pending_count() == 1 and q.in_flight_count() == 0
    e2 = q.poll()
    assert e2 is not None and e2.event_id == ev.event_id
    assert q.nack(e2.event_id) == "dlq"
    assert len(q.dlq) == 1 and q.dlq[0].payload == "task1"
    assert q.poll() is None
    ev_ok = b.publish("jobs.ok", "task2")
    polled_ok = q.poll()
    assert polled_ok is not None and q.in_flight_count() == 1
    assert q.ack(ev_ok.event_id) is True
    assert q.in_flight_count() == 0 and q.ack(ev_ok.event_id) is False
    assert q.ack(999) is False
    with pytest.raises(KeyError):
        q.nack(999)


def test_consumer_groups_round_robin_and_unsubscribe():
    b = EventBroker()
    w1 = b.subscribe("w1", "events.#", group="workers")
    w2 = b.subscribe("w2", "events.#", group="workers")
    audit = b.subscribe("audit", "events.#")
    for i in range(4):
        b.publish("events.click", i)
    assert audit.pending_count() == 4
    assert w1.pending_count() == 2 and w2.pending_count() == 2
    assert [w1.poll().payload, w1.poll().payload] == [0, 2]
    assert [w2.poll().payload, w2.poll().payload] == [1, 3]
    assert b.unsubscribe("w1") is True
    assert b.unsubscribe("w1") is False
    b.publish("events.click", 99)
    assert w2.poll().payload == 99


def test_replay_history_cap_and_validation():
    b = EventBroker(max_history=3)
    for i in range(5):
        b.publish("metrics.cpu" if i % 2 == 0 else "metrics.mem", i)
    # History keeps last 3 events: ids 3 (cpu,2), 4 (mem,3), 5 (cpu,4)
    q = b.subscribe("late", "metrics.cpu")
    # History capped at 3 must drop id=1 (cpu,0) even when replaying from_event_id=1
    n_all = b.replay("late", from_event_id=1)
    assert n_all == 2
    assert [q.poll().payload, q.poll().payload] == [2, 4]
    # Also test inclusive from_event_id boundary
    q2 = b.subscribe("late2", "metrics.cpu")
    assert b.replay("late2", from_event_id=3) == 2
    assert [q2.poll().payload, q2.poll().payload] == [2, 4]
    with pytest.raises(ValueError):
        b.publish("bad..topic", 1)
    with pytest.raises(ValueError):
        b.subscribe("late", "x")
'''
    },
    bugs=(
        BugSpec("eb_01_star_multi", "logic_bug", "Single-level '*' wildcard matches multiple dot segments",
                "topic_matches('orders.*', 'orders.us.created') returns True.", (("eventbus/matcher.py", 'if tok == "*" or tok == t_parts[ti]:\n            return match(pi + 1, ti + 1)', 'if tok == "*":\n            return True\n        if tok == t_parts[ti]:\n            return match(pi + 1, ti + 1)'),)),
        BugSpec("eb_02_hash_zero_tokens", "edge_case", "Multi-level '#' wildcard fails to match zero tokens",
                "topic_matches('orders.#', 'orders') and 'a.#.z' vs 'a.z' return False.", (("eventbus/matcher.py", "return match(pi + 1, ti) or (ti < len(t_parts) and match(pi, ti + 1))", "return ti < len(t_parts) and (match(pi + 1, ti + 1) or match(pi, ti + 1))"),)),
        BugSpec("eb_03_hash_trailing_zero", "edge_case", "Trailing '#' does not match parent topic with zero suffix tokens",
                "topic_matches('orders.#', 'orders') fails because ti == len(t_parts) checked too early.", (("eventbus/matcher.py", 'if tok == "#":\n            if pi == len(p_parts) - 1:\n                return True', 'if ti == len(t_parts):\n            return False\n        if tok == "#":\n            if pi == len(p_parts) - 1:\n                return True'),)),
        BugSpec("eb_04_exact_prefix_match", "edge_case", "Pattern accepts longer topics even without '#'",
                "topic_matches('a.*.z', 'a.b.c.z') succeeds.", (("eventbus/matcher.py", "if pi == len(p_parts):\n            return ti == len(t_parts)", "if pi == len(p_parts):\n            return True"),)),
        BugSpec("eb_05_poll_lifo", "logic_bug", "SubscriptionQueue.poll pops newest event (LIFO) instead of FIFO",
                "Events are delivered in reverse publication order.", (("eventbus/queue.py", "rec = self._pending.popleft()", "rec = self._pending.pop()"),)),
        BugSpec("eb_06_poll_no_attempts_inc", "state_mutation", "SubscriptionQueue.poll fails to increment delivery attempts",
                "Retried events loop forever and never reach DLQ.", (("eventbus/queue.py", "rec.attempts += 1", "pass"),)),
        BugSpec("eb_07_nack_offbyone", "off_by_one", "nack() retries one extra time beyond max_attempts",
                "Event with max_attempts=2 is delivered 3 times before DLQ.", (("eventbus/queue.py", "if rec.attempts < self.max_attempts:", "if rec.attempts <= self.max_attempts:"),)),
        BugSpec("eb_08_nack_skips_dlq", "state_mutation", "Exhausted events are dropped instead of appended to DLQ",
                "dlq stays empty after max_attempts failures.", (("eventbus/queue.py", 'self.dlq.append(rec.event)\n        return "dlq"', 'return "dlq"'),)),
        BugSpec("eb_09_nack_not_inflight", "error_handling", "nack() on unknown event_id returns 'dlq' instead of raising KeyError",
                "Calling nack(999) must raise KeyError.", (("eventbus/queue.py", 'if rec is None:\n            raise KeyError(f"Event {event_id} is not in-flight for {self.name}")', 'if rec is None:\n            return "dlq"'),)),
        BugSpec("eb_10_ack_no_pop", "state_mutation", "ack() marks record acked without removing from in_flight",
                "in_flight_count never decreases after ack().", (("eventbus/queue.py", "def ack(self, event_id: int) -> bool:\n        rec = self._in_flight.pop(event_id, None)", "def ack(self, event_id: int) -> bool:\n        rec = self._in_flight.get(event_id)"),)),
        BugSpec("eb_11_group_broadcast", "logic_bug", "Consumer group broadcasts event to ALL members instead of round-robin one member",
                "Both w1 and w2 receive every event in group 'workers'.", (("eventbus/broker.py", "idx = self._group_rr[grp] % len(matching)\n            chosen = matching[idx]\n            self._group_rr[grp] = (idx + 1) % len(matching)\n            self._subs[chosen].enqueue(ev)", "for chosen in matching:\n                self._subs[chosen].enqueue(ev)"),)),
        BugSpec("eb_12_group_rr_stuck", "state_mutation", "Consumer group round-robin index never advances",
                "All group messages always go to the first member w1.", (("eventbus/broker.py", "self._group_rr[grp] = (idx + 1) % len(matching)", "self._group_rr[grp] = 0"),)),
        BugSpec("eb_13_group_also_standalone", "logic_bug", "Grouped subscriptions also receive standalone fan-out delivery",
                "Consumer group members get duplicate events.", (("eventbus/broker.py", "if name in self._sub_to_group:\n                continue", "pass"),)),
        BugSpec("eb_14_unsub_leaves_group", "state_mutation", "unsubscribe() does not remove member from consumer group",
                "Publishing after unsubscribing a group member crashes with KeyError.", (("eventbus/broker.py", "self._groups[grp] = [s for s in self._groups[grp] if s != name]", "pass"),)),
        BugSpec("eb_15_history_not_capped", "state_mutation", "EventBroker history grows unbounded past max_history",
                "replay() replays old events beyond max_history cap.", (("eventbus/broker.py", "if len(self._history) > self.max_history:\n            self._history = self._history[-self.max_history:]", "pass"),)),
        BugSpec("eb_16_history_keeps_oldest", "logic_bug", "History truncation keeps oldest events instead of newest",
                "max_history slice keeps [:max_history] instead of [-max_history:].", (("eventbus/broker.py", "self._history = self._history[-self.max_history:]", "self._history = self._history[:self.max_history]"),)),
        BugSpec("eb_17_replay_strict_gt", "off_by_one", "replay() excludes event with event_id == from_event_id",
                "from_event_id should be inclusive (>=), not strict (>).", (("eventbus/broker.py", "if ev.event_id >= from_event_id and topic_matches(sub.pattern, ev.topic):", "if ev.event_id > from_event_id and topic_matches(sub.pattern, ev.topic):"),)),
        BugSpec("eb_18_replay_ignores_pattern", "logic_bug", "replay() enqueues all events regardless of subscription topic pattern",
                "Replaying 'metrics.cpu' subscription also delivers 'metrics.mem' events.", (("eventbus/broker.py", "if ev.event_id >= from_event_id and topic_matches(sub.pattern, ev.topic):", "if ev.event_id >= from_event_id:"),)),
        BugSpec("eb_19_invalid_topic_dots", "validation_bug", "publish() accepts malformed topics with consecutive dots '..'",
                "publish('bad..topic', 1) should raise ValueError.", (("eventbus/broker.py", 'if not topic or topic.startswith(".") or topic.endswith(".") or ".." in topic:', 'if not topic:'),)),
        BugSpec("eb_20_cross_dup_sub_and_id", "cross_module", "Duplicate subscription silently overwrites and event_id fails to increment",
                "Subscribing duplicate name doesn't raise ValueError and events collide on event_id=1.", (
                    ("eventbus/broker.py", 'if name in self._subs:\n            raise ValueError(f"Duplicate subscription name: {name}")', 'pass'),
                    ("eventbus/broker.py", "self._next_id += 1", "pass"),
                )),
    ),
)

REPOS_PART_B: list[RepoBlueprint] = [
    _REPO_DATAFRAME_LITE,
    _REPO_ORDERBOOK,
    _REPO_FSM_LEXER,
    _REPO_SEMVER_PKG,
    _REPO_RATE_LIMITER,
    _REPO_KV_WAL_STORE,
    _REPO_EVENT_BUS,
]
