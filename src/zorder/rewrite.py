"""Rewrite a Parquet file or dataset directory into a chosen physical row order.

Modes:
  zorder   stable argsort of the Morton key over the configured columns
  lexsort  lexicographic sort by the configured columns, in order
  shuffle  seeded random permutation

All modes go through the same read, reorder, write path, so benchmark layouts
differ only in row order. Schema and the row multiset are preserved exactly.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from zorder.keys import DEFAULT_BITS, bucket_column
from zorder.morton import interleave_bits

DEFAULT_ROW_GROUP_SIZE = 64_000
MODES = ("zorder", "lexsort", "shuffle")


def read_table(path: str | Path) -> pa.Table:
    """Read a single Parquet file or a directory of Parquet files."""
    return ds.dataset(str(path), format="parquet").to_table()


def compute_zorder_key(table: pa.Table, columns: list[str], bits: int = DEFAULT_BITS) -> np.ndarray:
    missing = [c for c in columns if c not in table.column_names]
    if missing:
        raise KeyError(f"columns not in table: {missing}")
    buckets = [bucket_column(table[c], bits) for c in columns]
    return interleave_bits(buckets, bits)


def order_indices(
    table: pa.Table,
    columns: list[str],
    mode: str,
    bits: int = DEFAULT_BITS,
    seed: int = 0,
) -> np.ndarray:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    if mode == "shuffle":
        return np.random.default_rng(seed).permutation(table.num_rows)
    if not columns:
        raise ValueError(f"{mode} mode requires at least one column")
    if mode == "zorder":
        key = compute_zorder_key(table, columns, bits)
        return np.argsort(key, kind="stable")
    # Sort a projection of just the sort columns, decoding dictionary columns
    # because table sorting does not support them.
    projection = {}
    for c in columns:
        col = table[c]
        if pa.types.is_dictionary(col.type):
            col = col.cast(col.type.value_type)
        projection[c] = col
    sort_keys = [(c, "ascending") for c in columns]
    return pc.sort_indices(pa.table(projection), sort_keys=sort_keys).to_numpy().astype(np.int64)


def rewrite(
    input_path: str | Path,
    output_path: str | Path,
    columns: list[str],
    *,
    bits: int = DEFAULT_BITS,
    mode: str = "zorder",
    row_group_size: int = DEFAULT_ROW_GROUP_SIZE,
    seed: int = 0,
    compression: str = "zstd",
) -> dict:
    """Rewrite input to output in the requested order. Returns basic stats."""
    if row_group_size < 1:
        raise ValueError("row_group_size must be >= 1")
    table = read_table(input_path)
    order = order_indices(table, columns, mode, bits=bits, seed=seed)
    out = table.take(pa.array(order, type=pa.int64())).combine_chunks()
    output_path = Path(output_path)
    if output_path.parent != Path(""):
        output_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(out, str(output_path), row_group_size=row_group_size, compression=compression)
    return {
        "rows": out.num_rows,
        "row_groups": max(1, math.ceil(out.num_rows / row_group_size)),
        "output": str(output_path),
    }
