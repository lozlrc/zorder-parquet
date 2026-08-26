import numpy as np
import pytest

from zorder import morton
from zorder.morton import interleave_bits


def u64(*vals):
    return np.array(vals, dtype=np.uint64)


class TestKnownVectors:
    def test_two_cols_hand_computed(self):
        # cols (0b10, 0b01), k=2. Bit i of col j goes to position 2i + j.
        # col0 bit1 -> position 2, col1 bit0 -> position 1: 0b110 = 6.
        key = interleave_bits([u64(0b10), u64(0b01)], 2)
        assert key.dtype == np.uint64
        assert key.tolist() == [6]

    def test_three_cols_hand_computed(self):
        # cols (0b11, 0b00, 0b01), k=2. Positions: col0 -> 3i, col1 -> 3i+1, col2 -> 3i+2.
        # col0 bits 0,1 -> positions 0,3; col2 bit 0 -> position 2: 1 + 8 + 4 = 13.
        key = interleave_bits([u64(0b11), u64(0b00), u64(0b01)], 2)
        assert key.tolist() == [13]

    def test_single_col_is_identity(self):
        vals = u64(0, 1, 5, 7)
        assert interleave_bits([vals], 3).tolist() == [0, 1, 5, 7]

    def test_all_zero_and_all_ones(self):
        assert interleave_bits([u64(0), u64(0)], 4).tolist() == [0]
        assert interleave_bits([u64(3), u64(3)], 2).tolist() == [0b1111]

    def test_full_width_four_cols(self):
        # 4 cols x 16 bits = 64 bits exactly, all ones fills the key.
        cols = [u64(0xFFFF)] * 4
        assert interleave_bits(cols, 16).tolist() == [0xFFFFFFFFFFFFFFFF]

    def test_full_width_two_cols(self):
        cols = [u64(0xFFFFFFFF)] * 2
        assert interleave_bits(cols, 32).tolist() == [0xFFFFFFFFFFFFFFFF]


class TestMagicEqualsGeneric:
    @pytest.mark.parametrize("bits", [1, 7, 16, 31, 32])
    def test_two_cols(self, bits):
        rng = np.random.default_rng(42)
        cols = [rng.integers(0, 2**bits, 2000, dtype=np.uint64) for _ in range(2)]
        assert np.array_equal(interleave_bits(cols, bits), morton._generic(cols, bits))
        assert np.array_equal(morton._magic2(cols), morton._generic(cols, bits))

    @pytest.mark.parametrize("bits", [1, 5, 11, 16])
    def test_four_cols(self, bits):
        rng = np.random.default_rng(43)
        cols = [rng.integers(0, 2**bits, 2000, dtype=np.uint64) for _ in range(4)]
        assert np.array_equal(interleave_bits(cols, bits), morton._generic(cols, bits))
        assert np.array_equal(morton._magic4(cols), morton._generic(cols, bits))


class TestMonotonicity:
    def test_monotonic_in_each_column(self):
        # With the other columns fixed, increasing one column strictly
        # increases the key. Checked on a grid for every column position.
        bits, ncols = 4, 3
        span = np.arange(16, dtype=np.uint64)
        for j in range(ncols):
            for fixed in (0, 3, 9, 15):
                cols = []
                for pos in range(ncols):
                    if pos == j:
                        cols.append(span)
                    else:
                        cols.append(np.full(16, fixed, dtype=np.uint64))
                key = interleave_bits(cols, bits)
                assert np.all(key[1:] > key[:-1])


class TestValidation:
    def test_too_many_total_bits(self):
        cols = [u64(0)] * 5
        with pytest.raises(ValueError):
            interleave_bits(cols, 13)  # 65 bits

    def test_value_does_not_fit(self):
        with pytest.raises(ValueError):
            interleave_bits([u64(4)], 2)

    def test_mismatched_lengths(self):
        with pytest.raises(ValueError):
            interleave_bits([u64(1, 2), u64(1)], 4)

    def test_empty_column_list(self):
        with pytest.raises(ValueError):
            interleave_bits([], 4)

    def test_negative_values(self):
        with pytest.raises(ValueError):
            interleave_bits([np.array([-1], dtype=np.int64)], 4)

    def test_float_input_rejected(self):
        with pytest.raises(TypeError):
            interleave_bits([np.array([1.0])], 4)

    def test_signed_nonnegative_accepted(self):
        key = interleave_bits([np.array([2], dtype=np.int64), np.array([1], dtype=np.int64)], 2)
        assert key.tolist() == [6]
