"""Command line interface.

  zorder rewrite --input trades.parquet --output z.parquet --columns date,venue,symbol
  zorder analyze --input z.parquet --where "venue = XNAS and date = 2025-06-25"
"""

from __future__ import annotations

import argparse
import re

from zorder.keys import DEFAULT_BITS
from zorder.prune import Condition, analyze
from zorder.rewrite import DEFAULT_ROW_GROUP_SIZE, MODES, rewrite

WHERE_SYNTAX = """\
--where syntax, conditions joined with 'and':
  col = value              equality
  col in (v1, v2, ...)     membership
  col between lo hi        closed range, two literals separated by whitespace

Literals parse as int, then float, then string. Quote strings that contain
spaces ('New York'). Dates use ISO form, for example 2025-06-25.

Examples:
  zorder analyze --input z.parquet --where "symbol = S0042"
  zorder analyze --input z.parquet --where "size between 100 500 and venue in (XNAS, ARCX)"
"""

_LIT = r"'[^']*'|\"[^\"]*\"|[^\s()]+"
_AND = re.compile(r"\s+and\s+", re.IGNORECASE)
_RE_IN = re.compile(r"(\w+)\s+in\s*\(\s*(.*?)\s*\)", re.IGNORECASE)
_RE_BETWEEN = re.compile(rf"(\w+)\s+between\s+({_LIT})\s+({_LIT})", re.IGNORECASE)
_RE_EQ = re.compile(r"(\w+)\s*=\s*(.+)")


def _literal(token: str):
    token = token.strip()
    if len(token) >= 2 and token[0] == token[-1] and token[0] in "'\"":
        return token[1:-1]
    try:
        return int(token)
    except ValueError:
        pass
    try:
        return float(token)
    except ValueError:
        pass
    return token


def parse_where(text: str) -> list[Condition]:
    """Parse a --where string into a list of ANDed conditions."""
    conditions: list[Condition] = []
    parts = _AND.split(text.strip())
    for part in parts:
        part = part.strip()
        if not part:
            raise ValueError("empty condition in --where")
        if m := _RE_IN.fullmatch(part):
            raw = [t for t in (s.strip() for s in m.group(2).split(",")) if t]
            if not raw:
                raise ValueError(f"empty in-list in {part!r}")
            conditions.append(Condition(m.group(1), "in", tuple(_literal(t) for t in raw)))
        elif m := _RE_BETWEEN.fullmatch(part):
            conditions.append(
                Condition(m.group(1), "between", (_literal(m.group(2)), _literal(m.group(3))))
            )
        elif m := _RE_EQ.fullmatch(part):
            conditions.append(Condition(m.group(1), "eq", (_literal(m.group(2)),)))
        else:
            raise ValueError(f"cannot parse condition {part!r}, see --help for syntax")
    return conditions


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="zorder",
        description="Z-order clustering and row group pruning analysis for Parquet files.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_rw = sub.add_parser(
        "rewrite",
        help="rewrite a Parquet file or dataset directory into a clustered layout",
    )
    p_rw.add_argument("--input", required=True, help="input Parquet file or directory")
    p_rw.add_argument("--output", required=True, help="output Parquet file")
    p_rw.add_argument("--columns", required=True, help="comma separated clustering columns")
    p_rw.add_argument("--bits", type=int, default=DEFAULT_BITS, help="bucket bits per column")
    p_rw.add_argument("--mode", choices=MODES, default="zorder")
    p_rw.add_argument("--row-group-size", type=int, default=DEFAULT_ROW_GROUP_SIZE)
    p_rw.add_argument("--seed", type=int, default=0, help="permutation seed for shuffle mode")

    p_an = sub.add_parser(
        "analyze",
        help="report row groups a predicate can skip using footer min/max statistics",
        epilog=WHERE_SYNTAX,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p_an.add_argument("--input", required=True, help="Parquet file to analyze")
    p_an.add_argument("--where", required=True, help="predicate, see epilog for syntax")

    args = parser.parse_args(argv)

    if args.command == "rewrite":
        columns = [c.strip() for c in args.columns.split(",") if c.strip()]
        if not columns and args.mode != "shuffle":
            parser.error("--columns must name at least one column")
        info = rewrite(
            args.input,
            args.output,
            columns,
            bits=args.bits,
            mode=args.mode,
            row_group_size=args.row_group_size,
            seed=args.seed,
        )
        print(
            f"wrote {info['rows']} rows in {info['row_groups']} row groups to {info['output']} "
            f"(mode={args.mode}, columns={','.join(columns)}, bits={args.bits})"
        )
    else:
        try:
            conditions = parse_where(args.where)
        except ValueError as exc:
            parser.error(str(exc))
        result = analyze(args.input, conditions)
        print(f"input: {args.input}")
        print(f"predicate: {' and '.join(c.describe() for c in conditions)}")
        print(
            f"row groups: {result.groups_total} total, "
            f"{result.groups_skippable} skippable ({result.group_pct:.1f}%)"
        )
        print(
            f"rows: {result.rows_total} total, "
            f"{result.rows_skippable} skippable ({result.row_pct:.1f}%)"
        )
    return 0
