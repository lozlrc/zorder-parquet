"""Benchmark row group pruning and DuckDB latency across three layouts.

Builds shuffle, lexsort, and zorder layouts of bench/data/base.parquet through
the same rewrite path, then reports for each layout and query:
  - percent of row groups skippable from footer min/max statistics (prune.py)
  - DuckDB wall time, median of 5 warm runs of SELECT count(*), sum(price)

Query values are picked deterministically from the data. The report goes to
stdout and bench/results.txt. Progress goes to stderr.

Run: uv run python bench/gen_data.py && uv run python bench/run_bench.py
"""

from __future__ import annotations

import datetime as dt
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

import duckdb
import numpy as np
import pyarrow as pa

from zorder.prune import Condition, analyze
from zorder.rewrite import rewrite

BENCH_DIR = Path(__file__).resolve().parent
DATA_DIR = BENCH_DIR / "data"
BASE = DATA_DIR / "base.parquet"
RESULTS = BENCH_DIR / "results.txt"

COLUMNS = ["trade_date", "asset_class", "venue", "symbol"]
BITS = 16
ROW_GROUP_SIZE = 64_000
MODES = ["shuffle", "lexsort", "zorder"]
TIMED_RUNS = 5
SHUFFLE_SEED = 13


def log(msg):
    print(msg, file=sys.stderr, flush=True)


def sysctl(key):
    try:
        return subprocess.check_output(["sysctl", "-n", key], text=True).strip()
    except Exception:
        return None


def machine_line():
    cpu = sysctl("machdep.cpu.brand_string") or platform.processor() or platform.machine()
    mem = sysctl("hw.memsize")
    mem_part = f", {int(mem) // 2**30} GB RAM" if mem else ""
    return f"{cpu}{mem_part}, macOS {platform.mac_ver()[0]} ({platform.machine()})"


def layout_path(mode):
    return DATA_DIR / f"{mode}.parquet"


def build_layouts():
    times = {}
    for mode in MODES:
        t0 = time.perf_counter()
        rewrite(
            BASE,
            layout_path(mode),
            COLUMNS,
            bits=BITS,
            mode=mode,
            row_group_size=ROW_GROUP_SIZE,
            seed=SHUFFLE_SEED,
        )
        times[mode] = time.perf_counter() - t0
        log(f"built {mode} layout in {times[mode]:.1f}s")
    return times


def pick_query_values(con):
    rel = f"read_parquet('{BASE}')"
    # Mid-frequency symbol: middle rank when symbols are ordered by row count.
    symbol = con.execute(
        f"SELECT symbol FROM (SELECT symbol, count(*) AS c FROM {rel} GROUP BY 1) "
        f"ORDER BY c DESC, symbol LIMIT 1 OFFSET 2499"
    ).fetchone()[0]
    symbol_rows = con.execute(
        f"SELECT count(*) FROM {rel} WHERE symbol = '{symbol}'"
    ).fetchone()[0]
    venue = con.execute(
        f"SELECT venue FROM (SELECT venue, count(*) AS c FROM {rel} GROUP BY 1) "
        f"ORDER BY c DESC, venue LIMIT 1 OFFSET 9"
    ).fetchone()[0]
    asset_class = con.execute(
        f"SELECT asset_class FROM (SELECT asset_class, count(*) AS c FROM {rel} GROUP BY 1) "
        f"ORDER BY c DESC, asset_class LIMIT 1 OFFSET 2"
    ).fetchone()[0]
    trade_date = con.execute(
        f"SELECT DISTINCT trade_date FROM {rel} ORDER BY 1 LIMIT 1 OFFSET 124"
    ).fetchone()[0]
    # For the symbol+date query, use the chosen symbol's busiest date so the
    # combination is guaranteed to have rows.
    symbol_date = con.execute(
        f"SELECT trade_date FROM {rel} WHERE symbol = '{symbol}' "
        f"GROUP BY 1 ORDER BY count(*) DESC, trade_date LIMIT 1"
    ).fetchone()[0]
    if isinstance(trade_date, dt.datetime):
        trade_date = trade_date.date()
    if isinstance(symbol_date, dt.datetime):
        symbol_date = symbol_date.date()
    return {
        "symbol": symbol,
        "symbol_rows": symbol_rows,
        "venue": venue,
        "asset_class": asset_class,
        "trade_date": trade_date,
        "symbol_date": symbol_date,
    }


def build_queries(v):
    def date_sql(d):
        return f"DATE '{d.isoformat()}'"

    return [
        (
            f"symbol = '{v['symbol']}'",
            [Condition("symbol", "eq", (v["symbol"],))],
            f"symbol = '{v['symbol']}'",
        ),
        (
            f"venue = '{v['venue']}'",
            [Condition("venue", "eq", (v["venue"],))],
            f"venue = '{v['venue']}'",
        ),
        (
            f"asset_class = '{v['asset_class']}'",
            [Condition("asset_class", "eq", (v["asset_class"],))],
            f"asset_class = '{v['asset_class']}'",
        ),
        (
            f"trade_date = {v['trade_date']}",
            [Condition("trade_date", "eq", (v["trade_date"],))],
            f"trade_date = {date_sql(v['trade_date'])}",
        ),
        (
            f"trade_date = {v['trade_date']} AND venue = '{v['venue']}'",
            [
                Condition("trade_date", "eq", (v["trade_date"],)),
                Condition("venue", "eq", (v["venue"],)),
            ],
            f"trade_date = {date_sql(v['trade_date'])} AND venue = '{v['venue']}'",
        ),
        (
            f"symbol = '{v['symbol']}' AND trade_date = {v['symbol_date']}",
            [
                Condition("symbol", "eq", (v["symbol"],)),
                Condition("trade_date", "eq", (v["symbol_date"],)),
            ],
            f"symbol = '{v['symbol']}' AND trade_date = {date_sql(v['symbol_date'])}",
        ),
    ]


def timed_median_ms(con, sql):
    con.execute(sql).fetchall()  # warm the OS cache and DuckDB metadata
    samples = []
    for _ in range(TIMED_RUNS):
        t0 = time.perf_counter()
        con.execute(sql).fetchall()
        samples.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(samples)


def markdown_table(header, rows):
    lines = ["| " + " | ".join(header) + " |"]
    lines.append("|" + "|".join(["---"] + ["---:"] * (len(header) - 1)) + "|")
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def main():
    if not BASE.exists():
        sys.exit("bench/data/base.parquet missing, run: uv run python bench/gen_data.py")

    build_times = build_layouts()
    con = duckdb.connect()
    values = pick_query_values(con)
    log(f"query values: {values}")
    queries = build_queries(values)

    prune_results = {}
    for label, conds, _ in queries:
        for mode in MODES:
            prune_results[(label, mode)] = analyze(layout_path(mode), conds)
    groups_total = prune_results[(queries[0][0], MODES[0])].groups_total

    timings = {}
    for label, _, where in queries:
        for mode in MODES:
            sql = (
                f"SELECT count(*), sum(price) FROM read_parquet('{layout_path(mode)}') "
                f"WHERE {where}"
            )
            timings[(label, mode)] = timed_median_ms(con, sql)
        log(f"timed: {label}")

    rows_total = con.execute(f"SELECT count(*) FROM read_parquet('{BASE}')").fetchone()[0]

    lines = []
    lines.append("# zorder-parquet benchmark")
    lines.append("")
    lines.append(f"run: {dt.datetime.now().isoformat(timespec='seconds')}")
    lines.append(f"machine: {machine_line()}")
    lines.append(
        f"versions: python {platform.python_version()}, pyarrow {pa.__version__}, "
        f"duckdb {duckdb.__version__}, numpy {np.__version__}"
    )
    lines.append(
        f"dataset: {rows_total:,} rows synthetic trades, row_group_size {ROW_GROUP_SIZE:,}, "
        f"{groups_total} row groups per layout"
    )
    lines.append(f"cluster columns: {', '.join(COLUMNS)} ({BITS} bits each)")
    lines.append(
        f"query values: symbol '{values['symbol']}' "
        f"(rank 2500 of 5000 by row count, {values['symbol_rows']:,} rows), "
        f"venue '{values['venue']}', asset_class '{values['asset_class']}', "
        f"trade_date {values['trade_date']}, "
        f"symbol_date {values['symbol_date']} (busiest date for that symbol)"
    )
    lines.append("")
    lines.append("## Layouts")
    lines.append("")
    descriptions = {
        "shuffle": "seeded random permutation",
        "lexsort": "sorted by (trade_date, asset_class, venue, symbol)",
        "zorder": "Morton key over the same 4 columns, 16 bits each",
    }
    lines.append(
        markdown_table(
            ["layout", "order", "file size", "build time"],
            [
                [
                    mode,
                    descriptions[mode],
                    f"{layout_path(mode).stat().st_size / 2**20:.1f} MB",
                    f"{build_times[mode]:.1f} s",
                ]
                for mode in MODES
            ],
        )
    )
    lines.append("")
    lines.append("## Row groups skipped via min/max statistics (higher is better)")
    lines.append("")
    lines.append(
        markdown_table(
            ["query", "shuffle", "lexsort", "zorder"],
            [
                [label] + [f"{prune_results[(label, m)].group_pct:.1f}%" for m in MODES]
                for label, _, _ in queries
            ],
        )
    )
    lines.append("")
    lines.append(
        "## DuckDB latency, ms (SELECT count(*), sum(price), median of 5 warm runs, "
        "lower is better)"
    )
    lines.append("")
    lines.append(
        markdown_table(
            ["query", "shuffle", "lexsort", "zorder"],
            [
                [label] + [f"{timings[(label, m)]:.1f}" for m in MODES]
                for label, _, _ in queries
            ],
        )
    )
    lines.append("")
    lines.append(
        "Pruning percent is the primary metric. DuckDB wall times on a laptop are "
        "noisy and include fixed per-query overhead."
    )
    lines.append("")

    report = "\n".join(lines)
    print(report)
    RESULTS.write_text(report)
    log(f"wrote {RESULTS}")


if __name__ == "__main__":
    main()
