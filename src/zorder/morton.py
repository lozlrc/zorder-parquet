"""Vectorized Morton (Z-order) bit interleaving.

Bit i of column j lands at key bit i * ncols + j, so all columns contribute
to the high bits of the key at the same rate. Column order only decides which
column wins ties at equal bit depth. Requires bits * ncols <= 64.

The generic path loops over bits * ncols shift/mask operations applied to the
whole array, never over rows. Magic-mask fast paths cover the common shapes
ncols=2 (bits <= 32) and ncols=4 (bits <= 16).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

_U = np.uint64

# (shift, mask) pairs that spread bit i of a 32-bit value to bit 2i.
_SPREAD2 = (
    (16, 0x0000FFFF0000FFFF),
    (8, 0x00FF00FF00FF00FF),
    (4, 0x0F0F0F0F0F0F0F0F),
    (2, 0x3333333333333333),
    (1, 0x5555555555555555),
)

# (shift, mask) pairs that spread bit i of a 16-bit value to bit 4i.
_SPREAD4 = (
    (24, 0x000000FF000000FF),
    (12, 0x000F000F000F000F),
    (6, 0x0303030303030303),
    (3, 0x1111111111111111),
)


def _validate(cols: Sequence[np.ndarray], bits: int) -> list[np.ndarray]:
    if len(cols) == 0:
        raise ValueError("at least one column is required")
    if bits < 1:
        raise ValueError("bits must be >= 1")
    if bits * len(cols) > 64:
        raise ValueError(
            f"bits * ncols must be <= 64, got {bits} * {len(cols)} = {bits * len(cols)}"
        )
    out = []
    n = None
    for j, c in enumerate(cols):
        a = np.asarray(c)
        if a.ndim != 1:
            raise ValueError(f"column {j} is not 1-dimensional")
        if n is None:
            n = len(a)
        elif len(a) != n:
            raise ValueError("columns have mismatched lengths")
        if a.dtype.kind == "i":
            if len(a) and int(a.min()) < 0:
                raise ValueError(f"column {j} contains negative values")
            a = a.astype(np.uint64)
        elif a.dtype.kind == "u":
            a = a.astype(np.uint64, copy=False)
        else:
            raise TypeError(f"column {j} must be an integer array, got {a.dtype}")
        if bits < 64 and len(a) and bool((a >> _U(bits)).any()):
            raise ValueError(f"column {j} has values that do not fit in {bits} bits")
        out.append(a)
    return out


def _spread(x: np.ndarray, table, in_mask: int) -> np.ndarray:
    x = x & _U(in_mask)
    for shift, mask in table:
        x = (x | (x << _U(shift))) & _U(mask)
    return x


def _magic2(cols: Sequence[np.ndarray]) -> np.ndarray:
    a = _spread(cols[0], _SPREAD2, 0xFFFFFFFF)
    b = _spread(cols[1], _SPREAD2, 0xFFFFFFFF)
    return a | (b << _U(1))


def _magic4(cols: Sequence[np.ndarray]) -> np.ndarray:
    out = _spread(cols[0], _SPREAD4, 0xFFFF)
    for j in range(1, 4):
        out = out | (_spread(cols[j], _SPREAD4, 0xFFFF) << _U(j))
    return out


def _generic(cols: Sequence[np.ndarray], bits: int) -> np.ndarray:
    ncols = len(cols)
    out = np.zeros(len(cols[0]), dtype=np.uint64)
    one = _U(1)
    for i in range(bits):
        for j, c in enumerate(cols):
            out |= ((c >> _U(i)) & one) << _U(i * ncols + j)
    return out


def interleave_bits(cols: Sequence[np.ndarray], bits: int) -> np.ndarray:
    """Interleave the low `bits` bits of each column into one uint64 key.

    cols: sequence of equal-length unsigned integer arrays, each value < 2**bits.
    Returns a np.uint64 array of the same length.
    """
    cols = _validate(cols, bits)
    if len(cols) == 2 and bits <= 32:
        return _magic2(cols)
    if len(cols) == 4 and bits <= 16:
        return _magic4(cols)
    return _generic(cols, bits)
