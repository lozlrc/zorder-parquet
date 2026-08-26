"""Generate the synthetic trades dataset used by the benchmark.

10,000,000 rows written shuffled to bench/data/base.parquet. Deterministic
for a fixed seed.

Columns:
  trade_date   date32, 250 distinct weekdays, uniform
  asset_class  string, 6 values, fixed weights
  venue        string, 20 values, mildly skewed weights
  symbol       string, 5000 values, Zipf distributed (s = 1.1)
  price        float64, per-symbol base times small lognormal noise
  size         int64, lognormal
  payload_a    float64
  payload_b    float64

Run: uv run python bench/gen_data.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

N_ROWS = 10_000_000
N_DATES = 250
N_SYMBOLS = 5_000
ZIPF_S = 1.1
SEED = 7
ROW_GROUP_SIZE = 64_000

DATA_DIR = Path(__file__).resolve().parent / "data"
OUT = DATA_DIR / "base.parquet"

ASSET_CLASSES = np.array(["equity", "future", "option", "fx", "crypto", "bond"])
ASSET_WEIGHTS = np.array([0.34, 0.20, 0.16, 0.14, 0.10, 0.06])

VENUES = np.array(
    [
        "XNAS", "XNYS", "ARCX", "BATS", "EDGX", "EDGA", "XCHI", "XPHL", "XBOS", "XCIS",
        "IEXG", "MEMX", "LTSE", "XASE", "MIHI", "EPRL", "XOTC", "XCBO", "XPSX", "MPRL",
    ]
)


def weighted_choice(rng, weights, n):
    cdf = np.cumsum(weights / weights.sum())
    idx = np.searchsorted(cdf, rng.random(n), side="right")
    return np.minimum(idx, len(weights) - 1)


def dict_column(indices, values):
    return pa.DictionaryArray.from_arrays(pa.array(indices.astype(np.int32)), pa.array(values))


def main():
    t0 = time.perf_counter()
    rng = np.random.default_rng(SEED)

    dates = np.busday_offset(np.datetime64("2025-01-02"), np.arange(N_DATES), roll="forward")
    date_idx = rng.integers(0, N_DATES, N_ROWS)

    class_idx = weighted_choice(rng, ASSET_WEIGHTS, N_ROWS)

    venue_weights = 1.0 / (np.arange(len(VENUES)) + 4.0)
    venue_idx = weighted_choice(rng, venue_weights, N_ROWS)

    symbol_weights = 1.0 / np.power(np.arange(1, N_SYMBOLS + 1, dtype=np.float64), ZIPF_S)
    sym_idx = weighted_choice(rng, symbol_weights, N_ROWS)

    base_price = np.exp(rng.normal(3.5, 1.0, N_SYMBOLS))
    price = np.round(base_price[sym_idx] * np.exp(rng.normal(0.0, 0.02, N_ROWS)), 2)
    size = np.maximum(1, rng.lognormal(4.0, 1.2, N_ROWS)).astype(np.int64)
    payload_a = rng.standard_normal(N_ROWS)
    payload_b = rng.standard_normal(N_ROWS)

    perm = rng.permutation(N_ROWS)
    table = pa.table(
        {
            "trade_date": pa.array(dates[date_idx[perm]].astype("datetime64[D]")),
            "asset_class": dict_column(class_idx[perm], ASSET_CLASSES),
            "venue": dict_column(venue_idx[perm], VENUES),
            "symbol": dict_column(sym_idx[perm], np.array([f"S{i:04d}" for i in range(N_SYMBOLS)])),
            "price": price[perm],
            "size": size[perm],
            "payload_a": payload_a[perm],
            "payload_b": payload_b[perm],
        }
    )

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, OUT, row_group_size=ROW_GROUP_SIZE, compression="zstd")

    elapsed = time.perf_counter() - t0
    size_mb = OUT.stat().st_size / 2**20
    print(
        f"wrote {N_ROWS:,} rows to {OUT} ({size_mb:.1f} MB) in {elapsed:.1f}s",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
