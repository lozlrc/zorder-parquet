import datetime as dt

import numpy as np
import pyarrow as pa
import pytest

from zorder.keys import bucket_column, compute_cut_points, numeric_buckets


class TestCategorical:
    def test_rank_and_scale(self):
        # uniques sorted: a, b, c; ranks 0, 1, 2; scaled by * 2**2 // 3.
        arr = pa.array(["b", "a", "c", "a"])
        assert bucket_column(arr, bits=2).tolist() == [1, 0, 2, 0]

    def test_deterministic_under_permutation(self):
        rng = np.random.default_rng(0)
        vocab = [f"w{i:03d}" for i in range(40)]
        vals = rng.choice(vocab, 5000)
        buckets_a = bucket_column(pa.array(vals), bits=8)
        perm = rng.permutation(5000)
        buckets_b = bucket_column(pa.array(vals[perm]), bits=8)
        assert np.array_equal(buckets_a[perm], buckets_b)

    def test_equal_values_get_equal_buckets(self):
        arr = pa.array(["x", "y", "x", "y", "x"])
        b = bucket_column(arr, bits=4)
        assert b[0] == b[2] == b[4]
        assert b[1] == b[3]

    def test_chunked_and_dictionary_agree(self):
        vals = ["c", "a", "b", "a", "d", "c"]
        plain = bucket_column(pa.array(vals), bits=3)
        chunked = bucket_column(pa.chunked_array([vals[:3], vals[3:]]), bits=3)
        dictionary = bucket_column(pa.array(vals).dictionary_encode(), bits=3)
        assert np.array_equal(plain, chunked)
        assert np.array_equal(plain, dictionary)

    def test_vocab_larger_than_bucket_space(self):
        # 10 distinct values into 2**2 buckets: collisions expected, order kept.
        vals = [f"v{i}" for i in range(10)]
        b = bucket_column(pa.array(vals), bits=2)
        assert b.max() < 4
        assert np.all(np.diff(b.astype(np.int64)) >= 0)  # input already sorted

    def test_all_equal(self):
        assert bucket_column(pa.array(["x"] * 5), bits=8).tolist() == [0] * 5

    def test_ordering_matches_value_order(self):
        arr = pa.array(["delta", "alpha", "echo", "bravo", "charlie"])
        b = bucket_column(arr, bits=8)
        order_by_bucket = np.argsort(b, kind="stable")
        assert [arr[int(i)].as_py() for i in order_by_bucket] == [
            "alpha",
            "bravo",
            "charlie",
            "delta",
            "echo",
        ]


class TestNumeric:
    def test_bucket_edges(self):
        cuts = np.array([10, 20, 30])
        vals = np.array([5, 10, 15, 25, 30, 99])
        # raw indices [0, 0, 0, 1, 2, 2] scaled by * 2**2 // 3
        assert numeric_buckets(vals, cuts, bits=2).tolist() == [0, 0, 0, 1, 2, 2]

    def test_below_first_and_above_last_cut(self):
        cuts = np.array([0.0, 1.0])
        b = numeric_buckets(np.array([-100.0, 0.5, 100.0]), cuts, bits=4)
        assert b[0] == 0
        assert b[2] == b.max()

    def test_exact_uniques_small(self):
        # uniques [1, 2, 3], ranks scaled by * 2**4 // 3 -> 0, 5, 10.
        b = bucket_column(pa.array([3, 1, 2, 3]), bits=4)
        assert b.tolist() == [10, 0, 5, 10]

    def test_all_equal(self):
        assert bucket_column(pa.array([7.5] * 6), bits=8).tolist() == [0] * 6

    def test_distinct_count_below_bucket_space(self):
        vals = np.arange(100, dtype=np.int64)
        b = bucket_column(pa.array(vals), bits=16)
        assert len(np.unique(b)) == 100
        assert np.all(np.diff(b.astype(np.int64)) > 0)
        assert b.max() == 99 * (1 << 16) // 100

    def test_quantile_path(self):
        rng = np.random.default_rng(1)
        vals = rng.standard_normal(50_000)
        b = bucket_column(pa.array(vals), bits=4)
        assert b.max() < 16
        assert len(np.unique(b)) >= 8
        # buckets are non-decreasing along the value order
        order = np.argsort(vals, kind="stable")
        sorted_buckets = b[order].astype(np.int64)
        assert np.all(np.diff(sorted_buckets) >= 0)

    def test_cut_points_capped(self):
        rng = np.random.default_rng(2)
        vals = rng.standard_normal(10_000)
        cuts = compute_cut_points(vals, bits=3)
        assert len(cuts) <= 8
        assert np.all(np.diff(cuts) > 0)

    def test_cut_points_exact_when_small(self):
        vals = np.array([5, 1, 5, 3, 1])
        assert compute_cut_points(vals, bits=8).tolist() == [1, 3, 5]

    def test_sampling_is_deterministic(self):
        rng = np.random.default_rng(3)
        vals = rng.standard_normal(30_000)
        a = compute_cut_points(vals, bits=6, sample_cap=1_000)
        b = compute_cut_points(vals, bits=6, sample_cap=1_000)
        assert np.array_equal(a, b)

    def test_date_column(self):
        days = [dt.date(2025, 1, 1) + dt.timedelta(days=i) for i in range(20)]
        b = bucket_column(pa.array(days), bits=8)
        assert len(np.unique(b)) == 20
        assert np.all(np.diff(b.astype(np.int64)) > 0)


class TestGeneral:
    def test_returns_uint64(self):
        assert bucket_column(pa.array([1, 2, 3]), bits=4).dtype == np.uint64
        assert bucket_column(pa.array(["a", "b"]), bits=4).dtype == np.uint64

    def test_empty_column(self):
        assert len(bucket_column(pa.array([], type=pa.int64()), bits=4)) == 0

    def test_nulls_map_to_zero(self):
        b = bucket_column(pa.array([10, None, 30]), bits=4)
        assert b[1] == 0
        s = bucket_column(pa.array(["x", None, "z"]), bits=4)
        assert s[1] == 0

    def test_bad_bits(self):
        with pytest.raises(ValueError):
            bucket_column(pa.array([1]), bits=0)
        with pytest.raises(ValueError):
            bucket_column(pa.array([1]), bits=33)

    def test_unsupported_type(self):
        with pytest.raises(TypeError):
            bucket_column(pa.array([[1, 2], [3]]), bits=4)
