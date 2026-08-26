"""Map columns to unsigned k-bit bucket ids for Morton interleaving.

Categorical columns (string, binary, dictionary of either): unique values are
sorted, each value gets its rank, and ranks are scaled onto [0, 2**k) as
rank * 2**k // n_unique.

Numeric and temporal columns: values are bucketed with np.searchsorted over
sorted cut points. Cut points are the exact sorted uniques when there are at
most 2**k of them, otherwise up to 2**k evenly spaced quantiles computed from
a deterministic strided sample. Bucket indices are scaled onto [0, 2**k) the
same way as categorical ranks so low cardinality columns still populate high
key bits.

All paths are vectorized, deterministic for a given input, and return
np.uint64 arrays. Nulls map to bucket 0.
"""

from __future__ import annotations

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

DEFAULT_BITS = 16
SAMPLE_CAP = 1_000_000


def _as_single_array(arr: pa.ChunkedArray | pa.Array) -> pa.Array:
    if isinstance(arr, pa.ChunkedArray):
        if arr.num_chunks == 0:
            return pa.array([], type=arr.type)
        if arr.num_chunks == 1:
            return arr.chunk(0)
        return pa.concat_arrays(arr.chunks)
    return arr


def _is_categorical(t: pa.DataType) -> bool:
    return (
        pa.types.is_string(t)
        or pa.types.is_large_string(t)
        or pa.types.is_binary(t)
        or pa.types.is_large_binary(t)
    )


def _numeric_cast_type(t: pa.DataType) -> pa.DataType | None:
    """Physical integer type for temporal and boolean columns, None to keep as is."""
    if pa.types.is_date32(t) or pa.types.is_time32(t):
        return pa.int32()
    if pa.types.is_date64(t) or pa.types.is_timestamp(t) or pa.types.is_time64(t):
        return pa.int64()
    if pa.types.is_duration(t):
        return pa.int64()
    if pa.types.is_boolean(t):
        return pa.uint8()
    return None


def _scale_to_bits(idx: np.ndarray, n: int, bits: int) -> np.ndarray:
    """Scale indices in [0, n) onto [0, 2**bits). Distinct when n <= 2**bits."""
    return (idx.astype(np.uint64) * np.uint64(1 << bits)) // np.uint64(n)


def categorical_buckets(arr: pa.Array, bits: int) -> np.ndarray:
    """Rank values by sorted order of the uniques, scaled onto [0, 2**bits)."""
    enc = pc.dictionary_encode(arr)
    vocab = enc.dictionary
    n = len(vocab)
    if n == 0:
        return np.zeros(len(arr), dtype=np.uint64)
    idx = enc.indices.to_numpy(zero_copy_only=False).astype(np.int64)
    sort_idx = pc.sort_indices(vocab).to_numpy(zero_copy_only=False).astype(np.int64)
    rank_for_slot = np.empty(n, dtype=np.uint64)
    rank_for_slot[sort_idx] = np.arange(n, dtype=np.uint64)
    return _scale_to_bits(rank_for_slot[idx], n, bits)


def compute_cut_points(vals: np.ndarray, bits: int, sample_cap: int = SAMPLE_CAP) -> np.ndarray:
    """Sorted cut points: exact uniques when few, else up to 2**bits quantiles."""
    n = len(vals)
    if n == 0:
        return np.zeros(1, dtype=np.float64)
    if n <= sample_cap:
        sample = vals
    else:
        sample = vals[np.linspace(0, n - 1, sample_cap).astype(np.int64)]
    uniq = np.unique(sample)
    limit = 1 << bits
    if len(uniq) <= limit:
        return uniq
    qs = np.linspace(0.0, 1.0, limit)
    return np.unique(np.quantile(sample, qs))


def numeric_buckets(vals: np.ndarray, cuts: np.ndarray, bits: int) -> np.ndarray:
    """Bucket values against sorted cut points, scaled onto [0, 2**bits).

    A value in [cuts[i], cuts[i+1]) gets index i. Values below the first cut
    clamp to 0 and values at or above the last cut clamp to len(cuts) - 1.
    """
    m = len(cuts)
    if m == 0:
        return np.zeros(len(vals), dtype=np.uint64)
    idx = np.searchsorted(cuts, vals, side="right") - 1
    np.clip(idx, 0, m - 1, out=idx)
    return _scale_to_bits(idx, m, bits)


def bucket_column(
    arr: pa.ChunkedArray | pa.Array,
    bits: int = DEFAULT_BITS,
    sample_cap: int = SAMPLE_CAP,
) -> np.ndarray:
    """Map one pyarrow column to k-bit bucket ids as a np.uint64 array."""
    if not 1 <= bits <= 32:
        raise ValueError(f"bits must be in [1, 32], got {bits}")
    if isinstance(arr, pa.Array):
        arr = pa.chunked_array([arr])
    t = arr.type
    if pa.types.is_dictionary(t):
        arr = arr.cast(t.value_type)
        t = arr.type
    if pa.types.is_string_view(t):
        arr = arr.cast(pa.string())
        t = arr.type
    if len(arr) == 0:
        return np.zeros(0, dtype=np.uint64)

    null_mask = None
    if arr.null_count:
        null_mask = _as_single_array(pc.is_null(arr)).to_numpy(zero_copy_only=False)

    if _is_categorical(t):
        fill = "" if (pa.types.is_string(t) or pa.types.is_large_string(t)) else b""
        if arr.null_count:
            arr = pc.fill_null(arr, fill)
        buckets = categorical_buckets(_as_single_array(arr), bits)
    elif pa.types.is_integer(t) or pa.types.is_floating(t) or _numeric_cast_type(t) is not None:
        cast_to = _numeric_cast_type(t)
        if cast_to is not None:
            arr = arr.cast(cast_to)
        if arr.null_count:
            arr = pc.fill_null(arr, 0)
        vals = _as_single_array(arr).to_numpy(zero_copy_only=False)
        cuts = compute_cut_points(vals, bits, sample_cap)
        buckets = numeric_buckets(vals, cuts, bits)
    else:
        raise TypeError(f"unsupported column type for z-order key: {t}")

    if null_mask is not None:
        buckets[null_mask] = 0
    return buckets
