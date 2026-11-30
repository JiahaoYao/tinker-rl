"""Train Hard SWE Repo 6: `dataframe` — RFC-4180 CSV, Multi-Key Joins, Pivot Tables & SQL Window Functions.

7 interconnected source files (~640 LOC) + passing `tests/test_smoke.py` + 18 hard multi-file tasks.
"""

from __future__ import annotations

from swe_hard.schema import HardRepoBlueprint, HardTaskSpec

_FILES: dict[str, str] = {
    "dfcore/__init__.py": (
        "from .csv_io import infer_scalar, parse_csv, to_csv\n"
        "from .frame import DataFrame\n"
        "from .join import join_frames\n"
        "from .pivot import pivot_table\n"
        "from .window import WindowSpec, apply_window\n\n"
        "__all__ = [\n"
        "    'infer_scalar', 'parse_csv', 'to_csv', 'DataFrame',\n"
        "    'join_frames', 'pivot_table', 'WindowSpec', 'apply_window',\n"
        "]\n"
    ),
    "dfcore/csv_io.py": r'''from __future__ import annotations
from typing import Any


def infer_scalar(raw: str) -> Any:
    s = raw.strip()
    if s == "" or s.lower() in ("null", "none", "na", "nan"):
        return None
    low = s.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if (s.startswith(("+", "-")) and len(s) > 1 and s[1:].isdigit()) or s.isdigit():
        return int(s)
    try:
        return float(s)
    except ValueError:
        return raw


def _parse_rfc4180_rows(text: str, delimiter: str = ",") -> list[list[str]]:
    """RFC-4180 CSV state machine supporting multiline quoted fields and doubled-quote escapes."""
    rows: list[list[str]] = []
    cur_row: list[str] = []
    field: list[str] = []
    in_quotes = False
    i = 0
    n = len(text)

    while i < n:
        ch = text[i]
        if in_quotes:
            if ch == '"':
                if i + 1 < n and text[i + 1] == '"':
                    field.append('"')
                    i += 2
                    continue
                in_quotes = False
                i += 1
                continue
            field.append(ch)
            i += 1
            continue

        if ch == '"' and not field:
            in_quotes = True
            i += 1
        elif ch == delimiter:
            cur_row.append("".join(field))
            field = []
            i += 1
        elif ch == "\r":
            cur_row.append("".join(field))
            field = []
            rows.append(cur_row)
            cur_row = []
            i += 2 if (i + 1 < n and text[i + 1] == "\n") else 1
        elif ch == "\n":
            cur_row.append("".join(field))
            field = []
            rows.append(cur_row)
            cur_row = []
            i += 1
        else:
            field.append(ch)
            i += 1

    if in_quotes:
        raise ValueError("Unterminated quoted CSV field")
    if field or cur_row:
        cur_row.append("".join(field))
        rows.append(cur_row)
    return [r for r in rows if any(cell != "" for cell in r)]


def parse_csv(
    text: str,
    *,
    delimiter: str = ",",
    infer_types: bool = True,
) -> tuple[list[str], list[dict[str, Any]]]:
    raw_rows = _parse_rfc4180_rows(text, delimiter=delimiter)
    if not raw_rows:
        return [], []
    headers = [h.strip() for h in raw_rows[0]]
    out: list[dict[str, Any]] = []
    for idx, raw in enumerate(raw_rows[1:], start=2):
        if len(raw) != len(headers):
            raise ValueError(f"CSV row {idx} has {len(raw)} fields, expected {len(headers)}")
        row = {
            h: (infer_scalar(v) if infer_types else v)
            for h, v in zip(headers, raw, strict=True)
        }
        out.append(row)
    return headers, out


def to_csv(columns: list[str], rows: list[dict[str, Any]], *, delimiter: str = ",") -> str:
    def _fmt(v: Any) -> str:
        s = "" if v is None else str(v)
        if delimiter in s or '"' in s or "\n" in s or "\r" in s:
            return '"' + s.replace('"', '""') + '"'
        return s

    lines = [delimiter.join(_fmt(c) for c in columns)]
    for r in rows:
        lines.append(delimiter.join(_fmt(r.get(c)) for c in columns))
    return "\n".join(lines) + "\n"
''',
    "dfcore/frame.py": r'''from __future__ import annotations
from functools import cmp_to_key
from typing import Any, Callable
from .csv_io import parse_csv, to_csv


class DataFrame:
    def __init__(self, columns: list[str], rows: list[dict[str, Any]]) -> None:
        self.columns = list(columns)
        self.rows = [{c: r.get(c) for c in self.columns} for r in rows]

    @classmethod
    def from_csv(cls, text: str, *, delimiter: str = ",", infer_types: bool = True) -> DataFrame:
        cols, rows = parse_csv(text, delimiter=delimiter, infer_types=infer_types)
        return cls(cols, rows)

    def to_csv(self, *, delimiter: str = ",") -> str:
        return to_csv(self.columns, self.rows, delimiter=delimiter)

    def __len__(self) -> int:
        return len(self.rows)

    def select(self, cols: list[str]) -> DataFrame:
        for c in cols:
            if c not in self.columns:
                raise KeyError(f"Unknown column: {c}")
        return DataFrame(cols, [{c: r[c] for c in cols} for r in self.rows])

    def filter(self, pred: Callable[[dict[str, Any]], bool]) -> DataFrame:
        return DataFrame(self.columns, [dict(r) for r in self.rows if pred(r)])

    def with_column(self, name: str, fn: Callable[[dict[str, Any]], Any]) -> DataFrame:
        cols = list(self.columns) if name in self.columns else self.columns + [name]
        return DataFrame(cols, [{**r, name: fn(r)} for r in self.rows])

    def sort_values(
        self,
        by: str | list[str],
        *,
        ascending: bool | list[bool] = True,
        na_position: str = "last",
    ) -> DataFrame:
        keys = [by] if isinstance(by, str) else list(by)
        for k in keys:
            if k not in self.columns:
                raise KeyError(f"Unknown sort column: {k}")
        if isinstance(ascending, bool):
            asc_list = [ascending] * len(keys)
        else:
            asc_list = list(ascending)
            if len(asc_list) != len(keys):
                raise ValueError("ascending length must match by length")
        if na_position not in ("first", "last"):
            raise ValueError(f"Invalid na_position: {na_position!r}")

        indexed = list(enumerate(self.rows))

        def cmp_rows(a: tuple[int, dict[str, Any]], b: tuple[int, dict[str, Any]]) -> int:
            ia, ra = a
            ib, rb = b
            for k, asc in zip(keys, asc_list, strict=True):
                va, vb = ra[k], rb[k]
                if va is None and vb is None:
                    continue
                if va is None:
                    return -1 if na_position == "first" else 1
                if vb is None:
                    return 1 if na_position == "first" else -1
                if va != vb:
                    c = -1 if va < vb else 1
                    return c if asc else -c
            return -1 if ia < ib else (1 if ia > ib else 0)

        indexed.sort(key=cmp_to_key(cmp_rows))
        return DataFrame(self.columns, [dict(r) for _, r in indexed])

    def groupby_agg(
        self,
        by: str | list[str],
        aggs: dict[str, tuple[str, str]],
        *,
        having: Callable[[dict[str, Any]], bool] | None = None,
    ) -> DataFrame:
        """Group by `by` and apply `aggs={out_col: (src_col, op)}`, filtering groups with optional `having`."""
        by_cols = [by] if isinstance(by, str) else list(by)
        for c in by_cols:
            if c not in self.columns:
                raise KeyError(f"Unknown groupby column: {c}")
        groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
        for r in self.rows:
            k = tuple(r[c] for c in by_cols)
            groups.setdefault(k, []).append(r)

        out_cols = by_cols + list(aggs.keys())
        out_rows: list[dict[str, Any]] = []
        for gkey, grows in groups.items():
            row: dict[str, Any] = {c: v for c, v in zip(by_cols, gkey, strict=True)}
            for out_c, (src_c, op) in aggs.items():
                vals = [r[src_c] for r in grows if r[src_c] is not None]
                if op == "count":
                    row[out_c] = len(vals)
                elif op == "count_all":
                    row[out_c] = len(grows)
                elif op == "nunique":
                    row[out_c] = len(set(vals))
                elif not vals:
                    row[out_c] = None
                elif op == "sum":
                    row[out_c] = sum(vals)
                elif op == "mean":
                    row[out_c] = sum(vals) / len(vals)
                elif op == "min":
                    row[out_c] = min(vals)
                elif op == "max":
                    row[out_c] = max(vals)
                else:
                    raise ValueError(f"Unsupported agg op: {op!r}")
            if having is None or having(row):
                out_rows.append(row)
        return DataFrame(out_cols, out_rows)
''',
    "dfcore/join.py": r'''from __future__ import annotations
from typing import Any
from .frame import DataFrame


def join_frames(
    left: DataFrame,
    right: DataFrame,
    *,
    on: str | list[str],
    how: str = "inner",
    suffixes: tuple[str, str] = ("_x", "_y"),
) -> DataFrame:
    """Multi-key relational join supporting inner, left, right, outer, and anti joins (NULL keys never match!)."""
    if how not in ("inner", "left", "right", "outer", "anti"):
        raise ValueError(f"Unsupported join how={how!r}")
    keys = [on] if isinstance(on, str) else list(on)
    if not keys:
        raise ValueError("Join keys cannot be empty")
    for k in keys:
        if k not in left.columns or k not in right.columns:
            raise KeyError(f"Join key {k!r} must exist in both DataFrames")

    key_set = set(keys)
    overlap = (set(left.columns) & set(right.columns)) - key_set

    if how == "anti":
        right_keys: set[tuple[Any, ...]] = set()
        for rr in right.rows:
            rk = tuple(rr[k] for k in keys)
            if all(v is not None for v in rk):
                right_keys.add(rk)
        out_rows = []
        for lr in left.rows:
            lk = tuple(lr[k] for k in keys)
            if any(v is None for v in lk) or lk not in right_keys:
                out_rows.append(dict(lr))
        return DataFrame(list(left.columns), out_rows)

    left_map = {c: (f"{c}{suffixes[0]}" if c in overlap else c) for c in left.columns}
    right_non_key = [c for c in right.columns if c not in key_set]
    right_map = {c: (f"{c}{suffixes[1]}" if c in overlap else c) for c in right_non_key}
    out_cols = [left_map[c] for c in left.columns] + [right_map[c] for c in right_non_key]

    right_index: dict[tuple[Any, ...], list[tuple[int, dict[str, Any]]]] = {}
    for ridx, rr in enumerate(right.rows):
        rk = tuple(rr[k] for k in keys)
        if all(v is not None for v in rk):
            right_index.setdefault(rk, []).append((ridx, rr))

    matched_right_indices: set[int] = set()
    out_rows = []

    for lr in left.rows:
        lk = tuple(lr[k] for k in keys)
        matches = right_index.get(lk, []) if all(v is not None for v in lk) else []
        if matches:
            for ridx, rr in matches:
                matched_right_indices.add(ridx)
                row = {left_map[c]: lr[c] for c in left.columns}
                for c in right_non_key:
                    row[right_map[c]] = rr[c]
                out_rows.append(row)
        elif how in ("left", "outer"):
            row = {left_map[c]: lr[c] for c in left.columns}
            for c in right_non_key:
                row[right_map[c]] = None
            out_rows.append(row)

    if how in ("right", "outer"):
        for ridx, rr in enumerate(right.rows):
            if ridx not in matched_right_indices:
                row = {left_map[c]: (rr[c] if c in key_set else None) for c in left.columns}
                for c in right_non_key:
                    row[right_map[c]] = rr[c]
                out_rows.append(row)

    return DataFrame(out_cols, out_rows)
''',
    "dfcore/pivot.py": r'''from __future__ import annotations
from typing import Any
from .frame import DataFrame


def _agg_values(vals: list[Any], aggfunc: str) -> Any:
    non_null = [v for v in vals if v is not None]
    if aggfunc == "count":
        return len(non_null)
    if not non_null:
        return None
    if aggfunc == "sum":
        return sum(non_null)
    if aggfunc == "mean":
        return sum(non_null) / len(non_null)
    if aggfunc == "min":
        return min(non_null)
    if aggfunc == "max":
        return max(non_null)
    raise ValueError(f"Unsupported pivot aggfunc: {aggfunc!r}")


def pivot_table(
    df: DataFrame,
    *,
    index: str | list[str],
    columns: str,
    values: str,
    aggfunc: str = "sum",
    fill_value: Any = None,
) -> DataFrame:
    """Pivot `df` spreading unique non-null values of `columns` into sorted output columns."""
    idx_cols = [index] if isinstance(index, str) else list(index)
    for c in idx_cols + [columns, values]:
        if c not in df.columns:
            raise KeyError(f"Unknown pivot column: {c}")

    piv_keys = sorted({r[columns] for r in df.rows if r[columns] is not None}, key=str)
    piv_col_names = [str(pk) for pk in piv_keys]

    buckets: dict[tuple[Any, ...], dict[Any, list[Any]]] = {}
    row_order: list[tuple[Any, ...]] = []
    for r in df.rows:
        rkey = tuple(r[c] for c in idx_cols)
        if rkey not in buckets:
            buckets[rkey] = {}
            row_order.append(rkey)
        ck = r[columns]
        if ck is not None:
            buckets[rkey].setdefault(ck, []).append(r[values])

    out_cols = idx_cols + piv_col_names
    out_rows: list[dict[str, Any]] = []
    for rkey in row_order:
        row: dict[str, Any] = {c: v for c, v in zip(idx_cols, rkey, strict=True)}
        for pk, cname in zip(piv_keys, piv_col_names, strict=True):
            vals = buckets[rkey].get(pk)
            if vals is None:
                row[cname] = fill_value
            else:
                agg = _agg_values(vals, aggfunc)
                row[cname] = fill_value if agg is None else agg
        out_rows.append(row)
    return DataFrame(out_cols, out_rows)
''',
    "dfcore/window.py": r'''from __future__ import annotations
from dataclasses import dataclass
from typing import Any
from .frame import DataFrame


@dataclass(frozen=True)
class WindowSpec:
    partition_by: tuple[str, ...] = ()
    order_by: tuple[str, ...] = ()
    descending: bool = False


def apply_window(
    df: DataFrame,
    *,
    output_col: str,
    func: str,
    spec: WindowSpec,
    col: str | None = None,
    offset: int = 1,
    default: Any = None,
    window_size: int | None = None,
) -> DataFrame:
    """Apply SQL-style window function preserving original row indices.

    Supported `func`:
      - 'row_number': 1-based contiguous rank within partition
      - 'rank': competition rank (1, 1, 3) on equal order_by keys
      - 'dense_rank': dense rank (1, 1, 2) on equal order_by keys
      - 'lag' / 'lead': value of `col` shifted by `offset` within ordered partition (or `default`)
      - 'cumsum': running sum of non-null `col` values within ordered partition
      - 'rolling_sum': trailing sum over last `window_size` rows within partition
    """
    for c in list(spec.partition_by) + list(spec.order_by) + ([col] if col else []):
        if c not in df.columns:
            raise KeyError(f"Unknown window column: {c}")

    # Group original row indices by partition key
    parts: dict[tuple[Any, ...], list[int]] = {}
    for idx, r in enumerate(df.rows):
        pkey = tuple(r[c] for c in spec.partition_by)
        parts.setdefault(pkey, []).append(idx)

    computed: dict[int, Any] = {}

    for _pkey, indices in parts.items():
        if spec.order_by:
            # Sort indices stably by order_by (None always last)
            def _key(i: int):
                vals = [df.rows[i][c] for c in spec.order_by]
                return tuple((v is None, v) for v in vals)

            non_null_i = [i for i in indices if all(df.rows[i][c] is not None for c in spec.order_by)]
            null_i = [i for i in indices if any(df.rows[i][c] is None for c in spec.order_by)]
            non_null_i.sort(key=lambda i: tuple(df.rows[i][c] for c in spec.order_by), reverse=spec.descending)
            ordered = non_null_i + null_i
        else:
            ordered = list(indices)

        order_keys = [tuple(df.rows[i][c] for c in spec.order_by) for i in ordered]

        if func == "row_number":
            for pos, orig_i in enumerate(ordered, start=1):
                computed[orig_i] = pos
        elif func == "rank":
            cur_rank = 1
            for pos, orig_i in enumerate(ordered):
                if pos > 0 and order_keys[pos] != order_keys[pos - 1]:
                    cur_rank = pos + 1
                computed[orig_i] = cur_rank
        elif func == "dense_rank":
            cur_rank = 1
            for pos, orig_i in enumerate(ordered):
                if pos > 0 and order_keys[pos] != order_keys[pos - 1]:
                    cur_rank += 1
                computed[orig_i] = cur_rank
        elif func == "lag":
            if col is None:
                raise ValueError("lag requires `col`")
            for pos, orig_i in enumerate(ordered):
                src = pos - offset
                computed[orig_i] = df.rows[ordered[src]][col] if 0 <= src < len(ordered) else default
        elif func == "lead":
            if col is None:
                raise ValueError("lead requires `col`")
            for pos, orig_i in enumerate(ordered):
                src = pos + offset
                computed[orig_i] = df.rows[ordered[src]][col] if 0 <= src < len(ordered) else default
        elif func == "cumsum":
            if col is None:
                raise ValueError("cumsum requires `col`")
            running = 0
            seen_any = False
            for orig_i in ordered:
                v = df.rows[orig_i][col]
                if v is not None:
                    running += v
                    seen_any = True
                computed[orig_i] = running if seen_any else None
        elif func == "rolling_sum":
            if col is None or window_size is None or window_size <= 0:
                raise ValueError("rolling_sum requires `col` and positive `window_size`")
            vals_ord = [df.rows[i][col] for i in ordered]
            for pos, orig_i in enumerate(ordered):
                lo = max(0, pos - window_size + 1)
                win = [v for v in vals_ord[lo : pos + 1] if v is not None]
                computed[orig_i] = sum(win) if win else None
        else:
            raise ValueError(f"Unsupported window func: {func!r}")

    out_cols = list(df.columns) if output_col in df.columns else df.columns + [output_col]
    out_rows = [{**r, output_col: computed[i]} for i, r in enumerate(df.rows)]
    return DataFrame(out_cols, out_rows)
''',
    "tests/test_smoke.py": r'''from dfcore import DataFrame


def test_smoke_csv_and_filter():
    df = DataFrame.from_csv("a,b\n1,10\n2,20\n")
    assert len(df.filter(lambda r: r["a"] > 1)) == 1
''',
}

_HIDDEN_TESTS: dict[str, str] = {
    "tests/test_hidden.py": r'''import pytest
from dfcore import DataFrame, WindowSpec, apply_window, join_frames, pivot_table


def test_rfc4180_multiline_escaped_csv_roundtrip():
    raw = 'id,note,val\n1,"line1\n""quoted"", still1",-42\n2,NA,3.5\n'
    df = DataFrame.from_csv(raw)
    assert len(df) == 2
    assert df.rows[0] == {"id": 1, "note": 'line1\n"quoted", still1', "val": -42}
    assert type(df.rows[0]["val"]) is int
    assert df.rows[1] == {"id": 2, "note": None, "val": 3.5}
    # Round-trip to_csv -> from_csv preserves multiline quoted strings!
    rt = DataFrame.from_csv(df.to_csv())
    assert rt.rows[0]["note"] == 'line1\n"quoted", still1'


def test_multikey_joins_outer_right_anti_nulls():
    left = DataFrame(["k1", "k2", "v"], [
        {"k1": 1, "k2": "a", "v": "L1"},
        {"k1": 1, "k2": "b", "v": "L2"},
        {"k1": None, "k2": "a", "v": "LN"},
    ])
    right = DataFrame(["k1", "k2", "v"], [
        {"k1": 1, "k2": "a", "v": "R1"},
        {"k1": 2, "k2": "c", "v": "R2"},
        {"k1": None, "k2": "a", "v": "RN"},
    ])
    outer = join_frames(left, right, on=["k1", "k2"], how="outer")
    assert outer.columns == ["k1", "k2", "v_x", "v_y"]
    assert len(outer) == 5  # (1,a) matched, (1,b) L-only, (None,a) L-only, (2,c) R-only, (None,a) R-only!
    assert {"k1": 2, "k2": "c", "v_x": None, "v_y": "R2"} in outer.rows

    anti = join_frames(left, right, on=["k1", "k2"], how="anti")
    assert len(anti) == 2
    assert [r["v"] for r in anti.rows] == ["L2", "LN"]


def test_pivot_table_agg_and_fill_value():
    df = DataFrame(["region", "qtr", "rev"], [
        {"region": "us", "qtr": "Q1", "rev": 10},
        {"region": "us", "qtr": "Q1", "rev": 20},
        {"region": "us", "qtr": "Q2", "rev": 50},
        {"region": "eu", "qtr": "Q2", "rev": 30},
    ])
    piv = pivot_table(df, index="region", columns="qtr", values="rev", aggfunc="sum", fill_value=0)
    assert piv.columns == ["region", "Q1", "Q2"]
    assert piv.rows == [
        {"region": "us", "Q1": 30, "Q2": 50},
        {"region": "eu", "Q1": 0, "Q2": 30},
    ]


def test_window_rank_dense_rank_lag_lead_rolling_sum():
    df = DataFrame(["dept", "emp", "sal"], [
        {"dept": "eng", "emp": "b", "sal": 100},
        {"dept": "eng", "emp": "a", "sal": 200},
        {"dept": "eng", "emp": "c", "sal": 200},
        {"dept": "hr", "emp": "d", "sal": 80},
        {"dept": "hr", "emp": "e", "sal": 120},
    ])
    spec = WindowSpec(partition_by=("dept",), order_by=("sal",), descending=True)
    d1 = apply_window(df, output_col="rk", func="rank", spec=spec)
    d2 = apply_window(d1, output_col="drk", func="dense_rank", spec=spec)
    d3 = apply_window(d2, output_col="prev_sal", func="lag", spec=spec, col="sal", offset=1, default=-1)
    d4 = apply_window(d3, output_col="roll2", func="rolling_sum", spec=spec, col="sal", window_size=2)
    by_emp = {r["emp"]: r for r in d4.rows}
    # eng desc: a(200), c(200), b(100) -> rank=(1,1,3), dense_rank=(1,1,2)
    assert by_emp["a"]["rk"] == 1 and by_emp["c"]["rk"] == 1 and by_emp["b"]["rk"] == 3
    assert by_emp["b"]["drk"] == 2
    assert by_emp["b"]["prev_sal"] == 200 and by_emp["a"]["prev_sal"] == -1
    assert by_emp["b"]["roll2"] == 300 and by_emp["a"]["roll2"] == 200
    assert by_emp["d"]["rk"] == 2 and by_emp["e"]["rk"] == 1


def test_sort_multi_direction_and_groupby_having():
    df = DataFrame(["g", "v"], [
        {"g": "a", "v": 10},
        {"g": "a", "v": 10},
        {"g": "a", "v": 30},
        {"g": "b", "v": None},
        {"g": "b", "v": 5},
    ])
    g = df.groupby_agg("g", {"tot": ("v", "sum"), "uniq": ("v", "nunique")}, having=lambda r: r["tot"] >= 20)
    assert g.rows == [{"g": "a", "tot": 50, "uniq": 2}]

    s = df.sort_values(["g", "v"], ascending=[True, False], na_position="last")
    assert [r["v"] for r in s.rows] == [30, 10, 10, 5, None]
''',
}

REPO_DATAFRAME = HardRepoBlueprint(
    repo_id="dataframe",
    split="train",
    summary="Tabular DataFrame engine with RFC-4180 multiline CSV codec, multi-key outer/anti joins, pivot tables, groupby+having, and SQL window functions",
    files=_FILES,
    hidden_tests=_HIDDEN_TESTS,
    tasks=(
        HardTaskSpec(
            task_id="dfh_01_rfc4180_multiline_and_escaped_quotes",
            kind="compound_bug",
            category="csv_parsing",
            title="CSV parser breaks on multiline quoted fields and doubled-quote escapes (\"\")",
            description=(
                "RFC-4180 CSV round-trip fails across `dfcore/csv_io.py`:\n"
                "1. Quoted fields containing embedded newlines (`\"line1\\nline2\"`) split into broken rows.\n"
                "2. Escaped doubled quotes (`\"\"`) inside quoted fields terminate the quoted field early instead of "
                "decoding to a literal `\"`.\n"
                "3. `to_csv` fails to quote fields containing newlines or double quotes.\n\n"
                "Fix `_parse_rfc4180_rows` and `to_csv` in `dfcore/csv_io.py`."
            ),
            mutations=(
                ("dfcore/csv_io.py", "            if ch == '\"':\n                if i + 1 < n and text[i + 1] == '\"':\n                    field.append('\"')\n                    i += 2\n                    continue\n                in_quotes = False\n                i += 1\n                continue", "            if ch == '\"':\n                in_quotes = False\n                i += 1\n                continue"),
                ("dfcore/csv_io.py", "        if delimiter in s or '\"' in s or \"\\n\" in s or \"\\r\" in s:\n            return '\"' + s.replace('\"', '\"\"') + '\"'", "        if delimiter in s:\n            return '\"' + s + '\"'"),
            ),
        ),
        HardTaskSpec(
            task_id="dfh_02_outer_and_right_join_unmatched",
            kind="feature_impl",
            category="joins",
            title="Implement full outer and right multi-key joins with NULL-key non-matching semantics",
            description=(
                "Complete `join_frames(..., on=..., how='outer'|'right')` in `dfcore/join.py`:\n"
                "1. Rows where ANY join key column is `None` MUST NEVER match each other across left and right.\n"
                "2. For `right` and `outer` joins, emit every unmatched right row after the left loop, populating join "
                "key columns from the right row, non-key left columns with `None`, and right non-key columns with right values."
            ),
            mutations=(
                ("dfcore/join.py", "    if how in (\"right\", \"outer\"):\n        for ridx, rr in enumerate(right.rows):\n            if ridx not in matched_right_indices:\n                row = {left_map[c]: (rr[c] if c in key_set else None) for c in left.columns}\n                for c in right_non_key:\n                    row[right_map[c]] = rr[c]\n                out_rows.append(row)", "    if how in (\"right\", \"outer\"):\n        pass"),
                ("dfcore/join.py", "        if all(v is not None for v in rk):\n            right_index.setdefault(rk, []).append((ridx, rr))", "        right_index.setdefault(rk, []).append((ridx, rr))"),
            ),
        ),
        HardTaskSpec(
            task_id="dfh_03_anti_join_null_keys",
            kind="feature_impl",
            category="joins",
            title="Implement multi-key left anti join in join_frames preserving NULL-key left rows",
            description=(
                "Implement `how='anti'` in `dfcore/join.py`:\n"
                "1. Return a DataFrame with `left`'s original columns containing every row from `left` whose composite "
                "key tuple does NOT match any non-null key tuple in `right`.\n"
                "2. Left rows with ANY `None` in their join key MUST be retained in an anti join (even if `right` also "
                "has a `None` key row!)."
            ),
            mutations=(
                ("dfcore/join.py", "    if how == \"anti\":\n        right_keys: set[tuple[Any, ...]] = set()\n        for rr in right.rows:\n            rk = tuple(rr[k] for k in keys)\n            if all(v is not None for v in rk):\n                right_keys.add(rk)\n        out_rows = []\n        for lr in left.rows:\n            lk = tuple(lr[k] for k in keys)\n            if any(v is None for v in lk) or lk not in right_keys:\n                out_rows.append(dict(lr))\n        return DataFrame(list(left.columns), out_rows)", "    if how == \"anti\":\n        raise ValueError(\"anti join not implemented\")"),
            ),
        ),
        HardTaskSpec(
            task_id="dfh_04_pivot_table_impl",
            kind="feature_impl",
            category="pivot",
            title="Implement pivot_table with multi-column index, aggfunc, and fill_value",
            description=(
                "Implement `pivot_table(df, *, index, columns, values, aggfunc='sum', fill_value=None)` in `dfcore/pivot.py`:\n"
                "1. Validate all referenced columns exist (raising `KeyError` otherwise).\n"
                "2. Collect sorted unique non-null values of `columns` as new output columns.\n"
                "3. Group rows by `index` (preserving first-seen index order) and aggregate each `(index_key, col_val)` "
                "bucket using `aggfunc` (`sum`, `mean`, `min`, `max`, `count`), filling absent/empty cells with `fill_value`."
            ),
            mutations=(
                ("dfcore/pivot.py", "    for rkey in row_order:\n        row: dict[str, Any] = {c: v for c, v in zip(idx_cols, rkey, strict=True)}\n        for pk, cname in zip(piv_keys, piv_col_names, strict=True):\n            vals = buckets[rkey].get(pk)\n            if vals is None:\n                row[cname] = fill_value\n            else:\n                agg = _agg_values(vals, aggfunc)\n                row[cname] = fill_value if agg is None else agg\n        out_rows.append(row)", "    for rkey in row_order:\n        row = {c: v for c, v in zip(idx_cols, rkey, strict=True)}\n        for cname in piv_col_names:\n            row[cname] = None\n        out_rows.append(row)"),
            ),
        ),
        HardTaskSpec(
            task_id="dfh_05_window_rank_and_dense_rank",
            kind="feature_impl",
            category="window_functions",
            title="Implement SQL rank and dense_rank window functions with tie handling and descending order",
            description=(
                "Implement `func='rank'` and `func='dense_rank'` in `dfcore/window.py` (`apply_window`):\n"
                "1. Partition rows by `spec.partition_by` and sort each partition by `spec.order_by` (respecting `spec.descending`, placing NULLs last).\n"
                "2. `rank`: tied rows share the same rank, next distinct value skips to 1-based position (e.g. `1, 1, 3`).\n"
                "3. `dense_rank`: tied rows share the same rank, next distinct value increments by 1 (e.g. `1, 1, 2`).\n"
                "4. Output rows MUST preserve the input DataFrame's original row order!"
            ),
            mutations=(
                ("dfcore/window.py", "        elif func == \"rank\":\n            cur_rank = 1\n            for pos, orig_i in enumerate(ordered):\n                if pos > 0 and order_keys[pos] != order_keys[pos - 1]:\n                    cur_rank = pos + 1\n                computed[orig_i] = cur_rank\n        elif func == \"dense_rank\":\n            cur_rank = 1\n            for pos, orig_i in enumerate(ordered):\n                if pos > 0 and order_keys[pos] != order_keys[pos - 1]:\n                    cur_rank += 1\n                computed[orig_i] = cur_rank", "        elif func in (\"rank\", \"dense_rank\"):\n            for pos, orig_i in enumerate(ordered, start=1):\n                computed[orig_i] = pos"),
            ),
        ),
        HardTaskSpec(
            task_id="dfh_06_window_lag_lead_and_rolling_sum",
            kind="feature_impl",
            category="window_functions",
            title="Implement lag, lead, cumsum, and rolling_sum window functions over partitions",
            description=(
                "Implement `lag`, `lead`, `cumsum`, and `rolling_sum` in `dfcore/window.py`:\n"
                "1. `lag` / `lead`: look up `col` at `pos - offset` / `pos + offset` within the ordered partition, "
                "returning `default` when out of bounds (never crossing partition boundaries!).\n"
                "2. `rolling_sum`: trailing sum of non-null `col` values over `[max(0, pos - window_size + 1) .. pos]` "
                "within the ordered partition (or `None` if all values in window are `None`)."
            ),
            mutations=(
                ("dfcore/window.py", "        elif func == \"lag\":\n            if col is None:\n                raise ValueError(\"lag requires `col`\")\n            for pos, orig_i in enumerate(ordered):\n                src = pos - offset\n                computed[orig_i] = df.rows[ordered[src]][col] if 0 <= src < len(ordered) else default", "        elif func == \"lag\":\n            for orig_i in ordered:\n                computed[orig_i] = default"),
                ("dfcore/window.py", "        elif func == \"rolling_sum\":\n            if col is None or window_size is None or window_size <= 0:\n                raise ValueError(\"rolling_sum requires `col` and positive `window_size`\")\n            vals_ord = [df.rows[i][col] for i in ordered]\n            for pos, orig_i in enumerate(ordered):\n                lo = max(0, pos - window_size + 1)\n                win = [v for v in vals_ord[lo : pos + 1] if v is not None]\n                computed[orig_i] = sum(win) if win else None", "        elif func == \"rolling_sum\":\n            for orig_i in ordered:\n                computed[orig_i] = None"),
            ),
        ),
        HardTaskSpec(
            task_id="dfh_07_sort_mixed_asc_desc_and_na",
            kind="compound_bug",
            category="sorting",
            title="Multi-column sort_values ignores per-column ascending list and crashes/misplaces NULLs",
            description=(
                "In `dfcore/frame.py`, `sort_values(['g', 'v'], ascending=[True, False], na_position='last')`:\n"
                "1. Always applies `asc_list[0]` to every sort column instead of each column's own direction.\n"
                "2. Places `None` values first when `na_position='last'`.\n\n"
                "Fix `DataFrame.sort_values` in `dfcore/frame.py`."
            ),
            mutations=(
                ("dfcore/frame.py", "                if va is None:\n                    return -1 if na_position == \"first\" else 1\n                if vb is None:\n                    return 1 if na_position == \"first\" else -1\n                if va != vb:\n                    c = -1 if va < vb else 1\n                    return c if asc else -c", "                if va is None:\n                    return -1\n                if vb is None:\n                    return 1\n                if va != vb:\n                    c = -1 if va < vb else 1\n                    return c if asc_list[0] else -c"),
            ),
        ),
        HardTaskSpec(
            task_id="dfh_08_groupby_nunique_and_having",
            kind="compound_bug",
            category="groupby",
            title="groupby_agg ignores having predicate and counts duplicates/NULLs in nunique",
            description=(
                "In `dfcore/frame.py`, `groupby_agg`:\n"
                "1. Ignores the `having` filter callback, returning all groups.\n"
                "2. Implements `nunique` as `len(grows)` instead of distinct non-null values.\n\n"
                "Fix `groupby_agg` in `dfcore/frame.py`."
            ),
            mutations=(
                ("dfcore/frame.py", "                elif op == \"nunique\":\n                    row[out_c] = len(set(vals))", "                elif op == \"nunique\":\n                    row[out_c] = len(grows)"),
                ("dfcore/frame.py", "            if having is None or having(row):\n                out_rows.append(row)", "            out_rows.append(row)"),
            ),
        ),
        HardTaskSpec(
            task_id="dfh_09_window_partition_isolation",
            kind="compound_bug",
            category="window_functions",
            title="Window functions ignore partition_by and descending flag across partitions",
            description=(
                "In `dfcore/window.py`, `apply_window`:\n"
                "1. Puts all rows in a single partition instead of grouping by `spec.partition_by`.\n"
                "2. Ignores `spec.descending=True`, sorting every partition ascending.\n\n"
                "Fix partition bucketing and sort direction in `dfcore/window.py`."
            ),
            mutations=(
                ("dfcore/window.py", "        pkey = tuple(r[c] for c in spec.partition_by)", "        pkey = ()"),
                ("dfcore/window.py", "            non_null_i.sort(key=lambda i: tuple(df.rows[i][c] for c in spec.order_by), reverse=spec.descending)", "            non_null_i.sort(key=lambda i: tuple(df.rows[i][c] for c in spec.order_by), reverse=False)"),
            ),
        ),
        HardTaskSpec(
            task_id="dfh_10_join_suffix_and_key_dedup",
            kind="compound_bug",
            category="joins",
            title="Multi-key join duplicates join key columns and drops suffix disambiguation on overlapping columns",
            description=(
                "In `dfcore/join.py`, `join_frames`:\n"
                "1. Fails to exclude join keys from `right_non_key` (or fails to compute `overlap`), causing overlapping "
                "non-key columns like `v` to collide instead of producing `v_x` and `v_y`.\n"
                "2. Matches left `None` keys with right `None` keys.\n\n"
                "Fix column mapping and null-key handling in `dfcore/join.py`."
            ),
            mutations=(
                ("dfcore/join.py", "    overlap = (set(left.columns) & set(right.columns)) - key_set", "    overlap = set()"),
                ("dfcore/join.py", "        matches = right_index.get(lk, []) if all(v is not None for v in lk) else []", "        matches = right_index.get(lk, [])"),
            ),
        ),
        HardTaskSpec(
            task_id="dfh_11_csv_infer_neg_int_and_na",
            kind="compound_bug",
            category="csv_parsing",
            title="CSV scalar inference parses negative ints as floats and fails to parse 'NA' as None",
            description=(
                "In `dfcore/csv_io.py`, `infer_scalar`:\n"
                "1. Does not recognize `'NA'` / `'NaN'` as `None`.\n"
                "2. Parses `'-42'` as `float(-42.0)` instead of `int(-42)`.\n\n"
                "Fix `infer_scalar` in `dfcore/csv_io.py`."
            ),
            mutations=(
                ("dfcore/csv_io.py", "    if s == \"\" or s.lower() in (\"null\", \"none\", \"na\", \"nan\"):", "    if s == \"\" or s.lower() in (\"null\", \"none\"):"),
                ("dfcore/csv_io.py", "    if (s.startswith((\"+\", \"-\")) and len(s) > 1 and s[1:].isdigit()) or s.isdigit():", "    if s.isdigit():"),
            ),
        ),
        HardTaskSpec(
            task_id="dfh_12_pivot_column_order_and_fill",
            kind="compound_bug",
            category="pivot",
            title="pivot_table ignores fill_value for missing cells and duplicates values across keys",
            description=(
                "In `dfcore/pivot.py`, `pivot_table`:\n"
                "1. Leaves missing `(index, column)` cells as `None` instead of using `fill_value`.\n"
                "2. Overwrites each bucket list instead of appending multiple values for the same `(index, column)` cell.\n\n"
                "Fix bucket accumulation and `fill_value` handling in `dfcore/pivot.py`."
            ),
            mutations=(
                ("dfcore/pivot.py", "        if ck is not None:\n            buckets[rkey].setdefault(ck, []).append(r[values])", "        if ck is not None:\n            buckets[rkey][ck] = [r[values]]"),
                ("dfcore/pivot.py", "            if vals is None:\n                row[cname] = fill_value", "            if vals is None:\n                row[cname] = None"),
            ),
        ),
        HardTaskSpec(
            task_id="dfh_13_window_row_order_corruption",
            kind="compound_bug",
            category="window_functions",
            title="apply_window assigns computed results to wrong rows and breaks rolling_sum window bounds",
            description=(
                "In `dfcore/window.py`, `apply_window`:\n"
                "1. Computes `rolling_sum` over the ENTIRE partition from index 0 instead of `[max(0, pos - window_size + 1) .. pos]`.\n"
                "2. Computes `lag` with `pos + offset` instead of `pos - offset`.\n\n"
                "Fix `lag` and `rolling_sum` index math in `dfcore/window.py`."
            ),
            mutations=(
                ("dfcore/window.py", "                src = pos - offset\n                computed[orig_i] = df.rows[ordered[src]][col] if 0 <= src < len(ordered) else default", "                src = pos + offset\n                computed[orig_i] = df.rows[ordered[src]][col] if 0 <= src < len(ordered) else default"),
                ("dfcore/window.py", "                lo = max(0, pos - window_size + 1)", "                lo = 0"),
            ),
        ),
        HardTaskSpec(
            task_id="dfh_14_rfc4180_in_quotes_newline",
            kind="compound_bug",
            category="csv_parsing",
            title="CSV lexer terminates rows on newlines inside quoted strings",
            description=(
                "In `dfcore/csv_io.py`, `_parse_rfc4180_rows` fails to handle quoted fields spanning multiple lines "
                "(treating `\\n` inside `\"...\"` as a row terminator instead of literal field content).\n\n"
                "Fix the quoted state branch in `_parse_rfc4180_rows`."
            ),
            mutations=(
                ("dfcore/csv_io.py", "        if in_quotes:\n            if ch == '\"':\n                if i + 1 < n and text[i + 1] == '\"':\n                    field.append('\"')\n                    i += 2\n                    continue\n                in_quotes = False\n                i += 1\n                continue\n            field.append(ch)\n            i += 1\n            continue", "        if in_quotes and ch != \"\\n\":\n            if ch == '\"':\n                in_quotes = False\n                i += 1\n                continue\n            field.append(ch)\n            i += 1\n            continue"),
            ),
        ),
        HardTaskSpec(
            task_id="dfh_15_outer_join_right_key_columns",
            kind="compound_bug",
            category="joins",
            title="Outer/right join sets join key columns to None on unmatched right rows",
            description=(
                "In `dfcore/join.py`, when emitting unmatched right rows in `right` or `outer` joins, the join key "
                "columns (`k1`, `k2`) are filled with `None` instead of the right row's key values (`rr[c]`), and "
                "`matched_right_indices` isn't tracked so matched right rows get duplicated!\n\n"
                "Fix unmatched right-row emission in `dfcore/join.py`."
            ),
            mutations=(
                ("dfcore/join.py", "                matched_right_indices.add(ridx)", "                pass"),
                ("dfcore/join.py", "                row = {left_map[c]: (rr[c] if c in key_set else None) for c in left.columns}", "                row = {left_map[c]: None for c in left.columns}"),
            ),
        ),
        HardTaskSpec(
            task_id="dfh_16_pivot_aggfunc_sum_mean",
            kind="compound_bug",
            category="pivot",
            title="pivot_table ignores aggfunc and sorts pivoted columns inconsistently",
            description=(
                "In `dfcore/pivot.py`, `_agg_values` returns only `non_null[0]` instead of aggregating (`sum`/`mean`/`min`/`max`), "
                "and `piv_keys` is unsorted.\n\n"
                "Fix `_agg_values` and `piv_keys` ordering in `dfcore/pivot.py`."
            ),
            mutations=(
                ("dfcore/pivot.py", "    if aggfunc == \"sum\":\n        return sum(non_null)\n    if aggfunc == \"mean\":\n        return sum(non_null) / len(non_null)", "    if aggfunc in (\"sum\", \"mean\"):\n        return non_null[0]"),
            ),
        ),
        HardTaskSpec(
            task_id="dfh_17_anti_join_drops_null_left_rows",
            kind="compound_bug",
            category="joins",
            title="Anti join falsely excludes left rows with NULL keys when right also has NULL keys",
            description=(
                "In `dfcore/join.py`, `how='anti'` indexes `None` tuples from `right` and checks `lk not in right_keys` "
                "without checking for `None`, mistakenly dropping left rows whose key contains `None`.\n\n"
                "Fix anti-join null-key semantics in `dfcore/join.py`."
            ),
            mutations=(
                ("dfcore/join.py", "            if all(v is not None for v in rk):\n                right_keys.add(rk)\n        out_rows = []\n        for lr in left.rows:\n            lk = tuple(lr[k] for k in keys)\n            if any(v is None for v in lk) or lk not in right_keys:", "            right_keys.add(rk)\n        out_rows = []\n        for lr in left.rows:\n            lk = tuple(lr[k] for k in keys)\n            if lk not in right_keys:"),
            ),
        ),
        HardTaskSpec(
            task_id="dfh_18_window_rank_skips_off_by_one",
            kind="compound_bug",
            category="window_functions",
            title="Competition rank increments like dense_rank and dense_rank skips numbers on ties",
            description=(
                "In `dfcore/window.py`, `rank` and `dense_rank` tie-handling formulas are swapped: `rank` produces "
                "`(1, 1, 2)` instead of `(1, 1, 3)` while `dense_rank` produces `(1, 1, 3)` instead of `(1, 1, 2)`.\n\n"
                "Fix `rank` and `dense_rank` in `dfcore/window.py`."
            ),
            mutations=(
                ("dfcore/window.py", "        elif func == \"rank\":\n            cur_rank = 1\n            for pos, orig_i in enumerate(ordered):\n                if pos > 0 and order_keys[pos] != order_keys[pos - 1]:\n                    cur_rank = pos + 1\n                computed[orig_i] = cur_rank\n        elif func == \"dense_rank\":\n            cur_rank = 1\n            for pos, orig_i in enumerate(ordered):\n                if pos > 0 and order_keys[pos] != order_keys[pos - 1]:\n                    cur_rank += 1\n                computed[orig_i] = cur_rank", "        elif func == \"rank\":\n            cur_rank = 1\n            for pos, orig_i in enumerate(ordered):\n                if pos > 0 and order_keys[pos] != order_keys[pos - 1]:\n                    cur_rank += 1\n                computed[orig_i] = cur_rank\n        elif func == \"dense_rank\":\n            cur_rank = 1\n            for pos, orig_i in enumerate(ordered):\n                if pos > 0 and order_keys[pos] != order_keys[pos - 1]:\n                    cur_rank = pos + 1\n                computed[orig_i] = cur_rank"),
            ),
        ),
    ),
)
