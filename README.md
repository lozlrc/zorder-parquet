# zorder-parquet

[![ci](https://github.com/lozlrc/zorder-parquet/actions/workflows/ci.yml/badge.svg)](https://github.com/lozlrc/zorder-parquet/actions/workflows/ci.yml)

Z-order (Morton) clustering for Parquet files. Rewrites a dataset so rows are ordered by a bit-interleaved key over several filter columns, which makes row group min/max statistics prune well for predicates on any of those columns, not just the leading sort column. Ships a rewriter, a pruning analyzer that computes exactly which row groups a predicate can skip from footer statistics, and a benchmark against unsorted and lexicographically sorted layouts using DuckDB.

Inspired by the query locality problem described in HRT's 2025 software engineering intern spotlight (https://www.hudsonrivertrading.com/hrtbeat/intern-spotlight-2025-software-engineering-summer-projects/); this is an independent implementation with no affiliation. It operates on Parquet files directly, there is no Iceberg integration.

## Why Z-order

A Parquet reader can skip a whole row group when the footer's min/max statistics prove the predicate cannot match inside it. A lexicographic sort makes those statistics tight for the leading column and nearly useless for the rest: by the second or third sort key, every row group spans almost the full value range. A Z-order sort interleaves the bits of all clustering columns into one key, so consecutive rows are close in every clustered dimension at once, and each clustered column gets tight min/max ranges in most row groups.

Sixteen rows, four row groups of four. Cells show each row's position in the file:

```
lexsort by (a, b)                 z-order over (a, b)
      b=0  b=1  b=2  b=3                b=0  b=1  b=2  b=3
a=0     0    1    2    3          a=0     0    2    8   10
a=1     4    5    6    7          a=1     1    3    9   11
a=2     8    9   10   11          a=2     4    6   12   14
a=3    12   13   14   15          a=3     5    7   13   15

row groups: [0-3] [4-7] [8-11] [12-15]

filter a=2: lexsort scans 1 of 4 groups, z-order scans 2 of 4
filter b=2: lexsort scans 4 of 4 groups, z-order scans 2 of 4
```

Lexsort is unbeatable on its leading column and useless past it. Z-order trades a little of the leading column's locality for locality in every clustered column.

## How it works

1. Bucket (`keys.py`). Each clustering column maps to a k-bit unsigned bucket id, default k=16. Categorical columns (string, binary, dictionary): unique values are sorted, each value gets its rank, and ranks are scaled onto [0, 2^k) as `rank * 2^k // n_unique`. Numeric and temporal columns: values are bucketed with `np.searchsorted` over cut points, which are the exact sorted uniques when there are at most 2^k of them, otherwise up to 2^k evenly spaced quantiles from a deterministic sample; bucket indices are scaled onto [0, 2^k) the same way, so low cardinality columns still populate high key bits. All paths are vectorized and deterministic, and return uint64 arrays.
2. Interleave (`morton.py`). Bit i of column j lands at key bit `i * ncols + j`, so every column feeds the high bits of the key at the same rate. Requires `bits * ncols <= 64`. The generic path is `bits * ncols` shift/mask operations over whole arrays, never per row. Magic-mask fast paths cover ncols=2 (bits <= 32) and ncols=4 (bits <= 16), verified equal to the generic path in tests.
3. Rewrite (`rewrite.py`). Read the file or dataset directory, stable-argsort the key, take, write a single Parquet file with a fixed `row_group_size` (default 64,000) and zstd compression. `lexsort` and `shuffle` modes go through the same path, so benchmark layouts differ only in row order. Schema and the row multiset are preserved exactly.

The analyzer (`prune.py`) reads only footer metadata. For each row group it decides whether the predicate provably excludes the group from min/max statistics (plus null counts). Supported forms are `col = value`, `col in (...)`, and `col between lo hi`, ANDed together; a group is skippable when any conjunct excludes it. The analyzer is validated against brute-force row group scans in the tests.

## Usage

```sh
uv sync

# rewrite into z-order over four columns
uv run zorder rewrite \
    --input trades.parquet --output trades_z.parquet \
    --columns trade_date,asset_class,venue,symbol

# same input, other layouts through the same code path
uv run zorder rewrite --input trades.parquet --output trades_lex.parquet \
    --columns trade_date,asset_class,venue,symbol --mode lexsort

# which row groups can a predicate skip?
uv run zorder analyze --input trades_z.parquet --where "venue = XCIS"
```

`analyze` output on the z-ordered benchmark file:

```
input: bench/data/zorder.parquet
predicate: venue = 'XCIS'
row groups: 157 total, 118 skippable (75.2%)
rows: 10000000 total, 7504000 skippable (75.0%)
```

`--where` accepts `col = value`, `col in (v1, v2, ...)`, and `col between lo hi`, joined with `and`. Literals parse as int, then float, then string; quote strings containing spaces; dates use ISO form (`2025-06-25`). Run `uv run zorder analyze --help` for the full syntax.

## Benchmark

10,000,000 synthetic trades: trade_date (250 distinct weekdays), asset_class (6 values), venue (20), symbol (5,000, Zipf distributed), price, size, two payload columns. The base file is written shuffled, then rewritten into three layouts with identical writer settings (row_group_size 64,000, zstd), giving 157 row groups per layout. Query values are picked deterministically from the data; the symbol is rank 2,500 of 5,000 by row count (290 rows).

Machine: Apple M2 Pro, 16 GB RAM, macOS 26.0.1 (arm64). python 3.12.12, pyarrow 25.0.1, duckdb 1.5.5, numpy 2.5.2. Reproduce with:

```sh
uv run python bench/gen_data.py && uv run python bench/run_bench.py
```

Row groups skipped via min/max statistics (higher is better):

| query | shuffle | lexsort | zorder |
|---|---:|---:|---:|
| symbol = 'S2407' | 0.0% | 0.0% | 89.8% |
| venue = 'XCIS' | 0.0% | 0.0% | 75.2% |
| asset_class = 'option' | 0.0% | 0.0% | 73.9% |
| trade_date = 2025-06-25 | 0.0% | 98.7% | 67.5% |
| trade_date = 2025-06-25 AND venue = 'XCIS' | 0.0% | 98.7% | 87.3% |
| symbol = 'S2407' AND trade_date = 2025-03-20 | 0.0% | 98.7% | 93.0% |

DuckDB latency in ms for `SELECT count(*), sum(price) ... WHERE pred`, median of 5 warm runs (lower is better):

| query | shuffle | lexsort | zorder |
|---|---:|---:|---:|
| symbol = 'S2407' | 13.9 | 13.2 | 3.0 |
| venue = 'XCIS' | 14.8 | 10.8 | 4.1 |
| asset_class = 'option' | 15.5 | 9.8 | 4.8 |
| trade_date = 2025-06-25 | 13.1 | 2.3 | 4.8 |
| trade_date = 2025-06-25 AND venue = 'XCIS' | 15.2 | 2.3 | 3.2 |
| symbol = 'S2407' AND trade_date = 2025-03-20 | 12.7 | 2.4 | 2.8 |

File sizes and build times:

| layout | file size | build time |
|---|---:|---:|
| shuffle | 247.4 MB | 2.5 s |
| lexsort | 225.9 MB | 11.8 s |
| zorder | 227.7 MB | 5.7 s |

Sorting improves compression over the shuffled base either way; lexsort compresses slightly better than z-order here, and both beat the shuffle.

The pattern is the expected one. Lexsort prunes 98.7% on its leading column and nothing on the others. Z-order prunes 67% to 93% on every clustered column, including the compound queries. Pruning percent is the primary metric; DuckDB wall times on a laptop are noisy and include fixed per-query overhead. Raw output of the run this table came from is in `bench/results.txt`. The bench writes about 1 GB under `bench/data/` (gitignored).

## Tests

```sh
uv run pytest
```

90 tests: hand-computed interleave vectors and randomized generic-vs-magic-path equivalence, per-column key monotonicity, bucket edge cases (values outside the cut range, all-equal columns, cardinality above and below 2^k), row multiset and schema preservation across all three rewrite modes, row group sizing, and analyzer skip sets checked against brute-force row group scans for equality, IN, and BETWEEN, plus a randomized soundness check that the analyzer never skips a group containing a match.

## Limitations

- Static clustering. `rewrite` reorders a whole file; appended data is not clustered incrementally.
- Output is a single Parquet file.
- The predicate parser covers equality, IN, and BETWEEN, joined with AND. No OR, negation, or inequalities.
- Pruning uses row group min/max statistics and null counts only. No dictionary, bloom filter, or page index pruning.
- Bucket quality bounds pruning quality: quantile cuts come from a sample, and columns with more than 2^k distinct values share buckets.
