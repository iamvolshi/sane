"""Serialized state packing with verified decode (Gate 2 accounting).

Every serialized arm must decode back to the exact ticks and codes it
claims to represent. pack_bits/unpack_bits are exact inverses;
ticks_from_codes refuses unmapped codes instead of silently emitting
tick 0 (the reserved unaddressed-zero position).

Domain validation lives at this boundary (Cain delta D2): float or
bool values, negative or over-width values, duplicate or out-of-range
table entries, out-of-range codes/ticks, and nonzero padding bits are
all rejected with ValueError. Nothing is truncated, wrapped, or
silently reinterpreted. For valid inputs the serialized bytes are
identical to the pre-validation implementation.

The table must be strictly increasing (Cain delta-2 hardening): tick
is rank in the sorted table (the manifest's state mapping), so an
unsorted table would silently assign positional ranks that disagree
with sorted-table rank semantics. Unsorted tables raise ValueError.
"""
from __future__ import annotations

import numpy as np


def _require_width(width) -> int:
    if isinstance(width, bool) or not isinstance(width, (int, np.integer)):
        raise ValueError(f"width must be an integer, got {type(width).__name__}")
    width = int(width)
    if not 1 <= width <= 64:
        raise ValueError(f"width must be in [1, 64], got {width}")
    return width


def _require_int_array(values, name: str) -> np.ndarray:
    arr = np.asarray(values)
    if arr.dtype.kind not in "iu":
        raise ValueError(
            f"{name} must have an integer dtype, got {arr.dtype} "
            f"(float/bool values are rejected, never truncated)")
    return arr


def _require_table(table) -> np.ndarray:
    table = _require_int_array(table, "table")
    if table.ndim != 1 or table.size == 0:
        raise ValueError("table must be a nonempty 1-D array of BF16 codes")
    if int(table.min()) < 0 or int(table.max()) > 65535:
        raise ValueError("table entries must be BF16 codes in [0, 65535]")
    if np.unique(table).size != table.size:
        raise ValueError(
            "table contains duplicate codes; rank would be ambiguous "
            "(last-rank-wins is rejected)")
    if table.size > 1 and not bool(
            (np.diff(table.astype(np.int64)) > 0).all()):
        raise ValueError(
            "table must be strictly increasing: tick is rank in the "
            "sorted table (manifest state mapping); an unsorted table "
            "would assign positional ranks, not sorted-table ranks")
    return table


def pack_bits(values, width: int) -> bytes:
    """Pack integer values at fixed bit width; return serialized bytes.

    Rejects (ValueError): non-integer width or width outside [1, 64];
    float/bool/non-integer values; negative values; values >= 2**width.
    """
    width = _require_width(width)
    values = _require_int_array(values, "values")
    if values.size:
        if values.dtype.kind == "i" and int(values.min()) < 0:
            raise ValueError("values must be >= 0; negatives never wrap")
        values = values.astype(np.uint64).ravel()
        if width < 64 and int(values.max()) >= (1 << width):
            raise ValueError(f"value does not fit in {width} bits")
    else:
        values = values.astype(np.uint64).ravel()
    # Chunked packing: byte-identical output, bounded workspace.
    # The unchunked form materializes len(values)*width bytes of
    # bit planes (35 GB at 2.35B values), which dominated seat
    # time on the box. Chunk size is a multiple of 8 values, so
    # every chunk boundary is byte-aligned for any width.
    chunk = 8 * (1 << 17)
    out = bytearray()
    for start in range(0, len(values), chunk):
        part = values[start:start + chunk]
        bits = np.zeros(len(part) * width, dtype=np.uint8)
        for b in range(width):
            bits[b::width] = ((part >> (width - 1 - b)) & 1).astype(np.uint8)
        out += np.packbits(bits).tobytes()
    return bytes(out)


def unpack_bits(data: bytes, width: int, count: int) -> np.ndarray:
    """Inverse of pack_bits: decode `count` values of `width` bits.

    Rejects (ValueError): non-integer width/count, width outside
    [1, 64], negative count, serialized length mismatch, and nonzero
    padding bits beyond count*width (a repack must reproduce the
    input bytes exactly).
    """
    width = _require_width(width)
    if isinstance(count, bool) or not isinstance(count, (int, np.integer)):
        raise ValueError(f"count must be an integer, got {type(count).__name__}")
    count = int(count)
    if count < 0:
        raise ValueError(f"count must be >= 0, got {count}")
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise ValueError(f"data must be bytes-like, got {type(data).__name__}")
    data = bytes(data)
    expected = (count * width + 7) // 8
    if len(data) != expected:
        raise ValueError(
            f"serialized length {len(data)} != expected {expected} "
            f"for {count} values at {width} bits")
    padding = expected * 8 - count * width
    if padding and data[-1] & ((1 << padding) - 1):
        raise ValueError(
            f"nonzero padding bits in final byte (low {padding} bits "
            f"must be zero); serialized form is not canonical")
    bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8))[:count * width]
    bits = bits.reshape(count, width).astype(np.uint64)
    shifts = np.arange(width - 1, -1, -1, dtype=np.uint64)
    return (bits << shifts).sum(axis=1)


def ticks_from_codes(table: np.ndarray, codes: np.ndarray) -> np.ndarray:
    """Map BF16 codes to 1-based ticks via the address table.

    Raises ValueError if any code is absent from the table, if codes
    or table are non-integer (float/bool rejected, never truncated),
    if any code or table entry is outside [0, 65535], or if the table
    contains duplicate codes or is not strictly increasing (tick is
    sorted-table rank). Tick 0 is the reserved unaddressed-zero
    position and is never emitted here.
    """
    table = _require_table(table)
    codes = _require_int_array(codes, "codes")
    if codes.size and (int(codes.min()) < 0 or int(codes.max()) > 65535):
        raise ValueError("codes must be BF16 codes in [0, 65535]")
    rank = np.full(65536, -1, dtype=np.int64)
    rank[table.astype(np.int64)] = np.arange(1, len(table) + 1)
    ticks = rank[codes.astype(np.int64)]
    unmapped = int((ticks < 1).sum())
    if unmapped:
        bad = np.unique(codes[ticks < 1])[:5]
        raise ValueError(
            f"{unmapped} codes absent from address table "
            f"(first: {[int(c) for c in bad]})")
    return ticks.astype(np.int32)


def codes_from_ticks(table: np.ndarray, ticks: np.ndarray) -> np.ndarray:
    """Resolve ticks to BF16 codes: w = T[k-1].

    Raises ValueError on non-integer ticks (bool/float rejected),
    ticks outside 1..len(table), or an invalid table.
    """
    table = _require_table(table)
    ticks = _require_int_array(ticks, "ticks")
    if ticks.size and (int(ticks.min()) < 1 or int(ticks.max()) > len(table)):
        raise ValueError("tick out of range 1..len(table)")
    return table[ticks.astype(np.int64) - 1]
