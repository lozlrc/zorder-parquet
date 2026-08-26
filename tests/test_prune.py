import datetime as dt

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from zorder import cli
from zorder.cli import parse_where
from zorder.prune import Condition, analyze, coerce


def matches(value, cond: Condition) -> bool:
    """Reference predicate evaluation on a single python value."""
    if value is None:
        return False
    if cond.op == "eq":
        return value == coerce(cond.values[0], value)
    if cond.op == "in":
        return any(value == coerce(v, value) for v in cond.values)
    lo = coerce(cond.values[0], value)
    hi = coerce(cond.values[1], value)
    return lo <= value <= hi


def empty_groups(path, conditions) -> set:
    """Ground truth: groups with no row satisfying all conditions, by scanning."""
    pf = pq.ParquetFile(path)
    empty = set()
    for g in range(pf.metadata.num_row_groups):
        tbl = pf.read_row_group(g)
        cols = {c.column: tbl[c.column].to_pylist() for c in conditions}
        found = False
        for i in range(tbl.num_rows):
            if all(matches(cols[c.column][i], c) for c in conditions):
                found = True
                break
        if not found:
            empty.add(g)
    return empty


@pytest.fixture(scope="module")
def known_file(tmp_path_factory):
    # Three row groups of 10 rows with known per-group ranges:
    #   group 0: x 0..9,   s a0..a9, d 2025-01-01..2025-01-10
    #   group 1: x 10..19, s b0..b9, d 2025-01-11..2025-01-20
    #   group 2: x 20..29, s c0..c9, d 2025-01-21..2025-01-30
    path = tmp_path_factory.mktemp("prune") / "known.parquet"
    table = pa.table(
        {
            "x": np.arange(30, dtype=np.int64),
            "s": [f"{chr(97 + i // 10)}{i % 10}" for i in range(30)],
            "d": [dt.date(2025, 1, 1) + dt.timedelta(days=i) for i in range(30)],
        }
    )
    pq.write_table(table, path, row_group_size=10)
    return path


def check(path, conditions, expected_skippable):
    result = analyze(path, conditions)
    assert set(result.skippable_groups) == expected_skippable
    assert result.skippable_groups == tuple(sorted(expected_skippable))
    assert result.groups_skippable == len(expected_skippable)
    assert set(result.skippable_groups) == empty_groups(path, conditions)
    return result


class TestEquality:
    def test_hit_one_group(self, known_file):
        result = check(known_file, [Condition("x", "eq", (15,))], {0, 2})
        assert result.groups_total == 3
        assert result.rows_total == 30
        assert result.rows_skippable == 20

    def test_miss_everywhere(self, known_file):
        check(known_file, [Condition("x", "eq", (100,))], {0, 1, 2})

    def test_boundary_values(self, known_file):
        check(known_file, [Condition("x", "eq", (0,))], {1, 2})
        check(known_file, [Condition("x", "eq", (29,))], {0, 1})

    def test_string_equality(self, known_file):
        check(known_file, [Condition("s", "eq", ("b5",))], {0, 2})


class TestIn:
    def test_values_in_two_groups(self, known_file):
        check(known_file, [Condition("x", "in", (5, 25))], {1})

    def test_all_values_outside(self, known_file):
        check(known_file, [Condition("x", "in", (100, 200))], {0, 1, 2})

    def test_string_in(self, known_file):
        check(known_file, [Condition("s", "in", ("a1", "c7"))], {1})


class TestBetween:
    def test_range_spans_two_groups(self, known_file):
        check(known_file, [Condition("x", "between", (8, 12))], {2})

    def test_range_covers_everything(self, known_file):
        check(known_file, [Condition("x", "between", (0, 29))], set())

    def test_range_outside(self, known_file):
        check(known_file, [Condition("x", "between", (50, 60))], {0, 1, 2})

    def test_date_between_iso_strings(self, known_file):
        # String literals against date32 statistics exercise coercion.
        conds = [Condition("d", "between", ("2025-01-13", "2025-01-16"))]
        check(known_file, conds, {0, 2})


class TestConjunction:
    def test_union_of_exclusions(self, known_file):
        # x = 15 excludes groups 0 and 2, s = a3 excludes groups 1 and 2.
        conds = [Condition("x", "eq", (15,)), Condition("s", "eq", ("a3",))]
        check(known_file, conds, {0, 1, 2})

    def test_consistent_conditions(self, known_file):
        conds = [Condition("x", "between", (10, 19)), Condition("s", "eq", ("b5",))]
        check(known_file, conds, {0, 2})


class TestSoundness:
    def test_never_skips_a_group_with_matches(self, tmp_path):
        # Random data, random predicates: skippable must be a subset of the
        # groups that are truly empty for the predicate.
        rng = np.random.default_rng(5)
        path = tmp_path / "fuzz.parquet"
        table = pa.table(
            {
                "a": rng.integers(0, 50, 400),
                "b": rng.choice([f"t{i}" for i in range(12)], 400),
            }
        )
        pq.write_table(table, path, row_group_size=16)
        predicates = [
            [Condition("a", "eq", (int(rng.integers(0, 60)),))] for _ in range(10)
        ]
        predicates += [
            [Condition("a", "between", tuple(sorted(rng.integers(0, 60, 2).tolist())))]
            for _ in range(10)
        ]
        predicates += [
            [Condition("b", "in", tuple(rng.choice([f"t{i}" for i in range(15)], 3).tolist()))]
            for _ in range(5)
        ]
        for conds in predicates:
            result = analyze(path, conds)
            truly_empty = empty_groups(path, conds)
            assert set(result.skippable_groups) <= truly_empty
            assert result.rows_skippable <= 400


class TestApi:
    def test_single_condition_accepted(self, known_file):
        result = analyze(known_file, Condition("x", "eq", (15,)))
        assert result.groups_skippable == 2

    def test_unknown_column(self, known_file):
        with pytest.raises(KeyError):
            analyze(known_file, [Condition("nope", "eq", (1,))])

    def test_empty_conditions(self, known_file):
        with pytest.raises(ValueError):
            analyze(known_file, [])

    def test_condition_validation(self):
        with pytest.raises(ValueError):
            Condition("x", "gt", (1,))
        with pytest.raises(ValueError):
            Condition("x", "between", (1,))
        with pytest.raises(ValueError):
            Condition("x", "in", ())


class TestParser:
    def test_eq_int(self):
        assert parse_where("x = 5") == [Condition("x", "eq", (5,))]

    def test_eq_quoted_string(self):
        assert parse_where("city = 'New York'") == [Condition("city", "eq", ("New York",))]

    def test_eq_bare_string(self):
        assert parse_where("venue = XNAS") == [Condition("venue", "eq", ("XNAS",))]

    def test_in_list(self):
        assert parse_where("x in (1, 2, 3)") == [Condition("x", "in", (1, 2, 3))]

    def test_between_floats(self):
        assert parse_where("price between 1.5 2.5") == [
            Condition("price", "between", (1.5, 2.5))
        ]

    def test_between_dates_stay_strings(self):
        assert parse_where("d between 2025-01-01 2025-02-01") == [
            Condition("d", "between", ("2025-01-01", "2025-02-01"))
        ]

    def test_conjunction(self):
        assert parse_where("x = 5 and venue = XNAS") == [
            Condition("x", "eq", (5,)),
            Condition("venue", "eq", ("XNAS",)),
        ]

    def test_bad_operator(self):
        with pytest.raises(ValueError):
            parse_where("x <> 5")

    def test_empty_in_list(self):
        with pytest.raises(ValueError):
            parse_where("x in ()")

    def test_empty_predicate(self):
        with pytest.raises(ValueError):
            parse_where("   ")


class TestCli:
    def test_analyze_smoke(self, known_file, capsys):
        rc = cli.main(["analyze", "--input", str(known_file), "--where", "x = 15"])
        assert rc == 0
        out = capsys.readouterr().out
        assert "row groups: 3 total, 2 skippable (66.7%)" in out
        assert "rows: 30 total, 20 skippable (66.7%)" in out
