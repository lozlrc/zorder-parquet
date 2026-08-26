"""Row group pruning analysis from Parquet footer statistics.

Given a Parquet file and a conjunction of simple predicates, decide for each
row group whether the footer min/max statistics alone prove the group cannot
contain a matching row. Supported predicate forms:

  col = value
  col in (v1, v2, ...)
  col between lo hi        (closed range, lo <= col <= hi)

A group is skippable when any condition excludes it, since conditions are
ANDed. An all-null column chunk is also skippable because none of the forms
match NULL. Only min/max and null_count are used, no dictionary, bloom
filter, or page index information.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from pathlib import Path

import pyarrow.parquet as pq

OPS = ("eq", "in", "between")

_ARITY = {"eq": 1, "between": 2}


@dataclass(frozen=True)
class Condition:
    column: str
    op: str
    values: tuple

    def __post_init__(self):
        if self.op not in OPS:
            raise ValueError(f"op must be one of {OPS}, got {self.op!r}")
        want = _ARITY.get(self.op)
        if want is not None and len(self.values) != want:
            raise ValueError(f"{self.op} takes {want} value(s), got {len(self.values)}")
        if self.op == "in" and len(self.values) == 0:
            raise ValueError("in takes at least one value")

    def describe(self) -> str:
        if self.op == "eq":
            return f"{self.column} = {self.values[0]!r}"
        if self.op == "in":
            return f"{self.column} in ({', '.join(repr(v) for v in self.values)})"
        return f"{self.column} between {self.values[0]!r} {self.values[1]!r}"


@dataclass(frozen=True)
class PruneResult:
    groups_total: int
    groups_skippable: int
    rows_total: int
    rows_skippable: int
    skippable_groups: tuple[int, ...] = field(default=())

    @property
    def group_pct(self) -> float:
        return 100.0 * self.groups_skippable / self.groups_total if self.groups_total else 0.0

    @property
    def row_pct(self) -> float:
        return 100.0 * self.rows_skippable / self.rows_total if self.rows_total else 0.0


def coerce(value, template):
    """Coerce a predicate literal to the python type of a statistics value."""
    if template is None or value is None:
        return value
    if isinstance(template, dt.datetime):
        if isinstance(value, dt.datetime):
            return value
        if isinstance(value, dt.date):
            return dt.datetime(value.year, value.month, value.day)
        if isinstance(value, str):
            return dt.datetime.fromisoformat(value)
    elif isinstance(template, dt.date):
        if isinstance(value, dt.datetime):
            return value.date()
        if isinstance(value, dt.date):
            return value
        if isinstance(value, str):
            return dt.date.fromisoformat(value)
    elif isinstance(template, bool):
        if isinstance(value, str):
            return value.strip().lower() in ("true", "t", "1", "yes")
        return bool(value)
    elif isinstance(template, (int, float)):
        if isinstance(value, str):
            try:
                return int(value)
            except ValueError:
                return float(value)
        return value
    elif isinstance(template, str):
        if isinstance(value, bytes):
            return value.decode("utf-8")
        return value if isinstance(value, str) else str(value)
    elif isinstance(template, bytes):
        if isinstance(value, str):
            return value.encode("utf-8")
        return value
    return value


def _condition_excludes(cmin, cmax, cond: Condition) -> bool:
    """True when [cmin, cmax] provably contains no value satisfying cond."""
    if cond.op == "eq":
        v = coerce(cond.values[0], cmin)
        return v < cmin or v > cmax
    if cond.op == "in":
        return all(coerce(v, cmin) < cmin or coerce(v, cmin) > cmax for v in cond.values)
    lo = coerce(cond.values[0], cmin)
    hi = coerce(cond.values[1], cmax)
    return hi < cmin or lo > cmax


def analyze(path: str | Path, conditions) -> PruneResult:
    """Compute which row groups of a Parquet file the predicate can skip."""
    if isinstance(conditions, Condition):
        conditions = [conditions]
    conditions = list(conditions)
    if not conditions:
        raise ValueError("at least one condition is required")

    pf = pq.ParquetFile(str(path))
    md = pf.metadata
    col_index = {md.schema.column(i).name: i for i in range(md.num_columns)}
    for cond in conditions:
        if cond.column not in col_index:
            raise KeyError(f"column {cond.column!r} not in file (has {sorted(col_index)})")

    skippable: list[int] = []
    rows_skippable = 0
    for g in range(md.num_row_groups):
        rg = md.row_group(g)
        excluded = False
        for cond in conditions:
            st = rg.column(col_index[cond.column]).statistics
            if st is None:
                continue
            if st.has_null_count and st.null_count == rg.num_rows:
                excluded = True
                break
            if not st.has_min_max:
                continue
            try:
                if _condition_excludes(st.min, st.max, cond):
                    excluded = True
                    break
            except (TypeError, ValueError):
                continue
        if excluded:
            skippable.append(g)
            rows_skippable += rg.num_rows
    return PruneResult(
        groups_total=md.num_row_groups,
        groups_skippable=len(skippable),
        rows_total=md.num_rows,
        rows_skippable=rows_skippable,
        skippable_groups=tuple(skippable),
    )
