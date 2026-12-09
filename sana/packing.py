"""Serialized state packing with verified decode (Gate 2 accounting).

Every serialized arm must decode back to the exact ticks and codes it
claims to represent. pack_bits/unpack_bits are exact inverses;
ticks_from_codes refuses unmapped codes instead of silently emitting
tick 0 (the reserved unaddressed-zero position).
"""
from __future__ import annotations

import numpy as np


def pack_bits(values, width: int) -> bytes:
    """Pack integer values at fixed bit width; return serialized bytes."""
    values = np.asarray(values).astype(np.uint64).ravel()
    if width < 1:
        raise ValueError("width must be >= 1")
    if values.size and int(values.max()) >= (1 << width):
        raise ValueError(f"value does not fit in {width} bits")
    bits = np.zeros(len(values) * width, dtype=np.uint8)
    for b in range(width):
        bits[b::width] = ((values >> (width - 1 - b)) & 1).astype(np.uint8)
    return np.packbits(bits).tobytes()


def unpack_bits(data: bytes, width: int, count: int) -> np.ndarray:
    """Inverse of pack_bits: decode `count` values of `width` bits."""
    if width < 1:
        raise ValueError("width must be >= 1")
    expected = (count * width + 7) // 8
    if len(data) != expected:
        raise ValueError(
            f"serialized length {len(data)} != expected {expected} "
            f"for {count} values at {width} bits")
    bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8))[:count * width]
    bits = bits.reshape(count, width).astype(np.uint64)
    shifts = np.arange(width - 1, -1, -1, dtype=np.uint64)
    return (bits << shifts).sum(axis=1)


def ticks_from_codes(table: np.ndarray, codes: np.ndarray) -> np.ndarray:
    """Map BF16 codes to 1-based ticks via the address table.

    Raises ValueError if any code is absent from the table. Tick 0 is
    the reserved unaddressed-zero position and is never emitted here.
    """
    table = np.asarray(table)
    rank = np.full(65536, -1, dtype=np.int64)
    rank[table.astype(np.int64)] = np.arange(1, len(table) + 1)
    ticks = rank[np.asarray(codes).astype(np.int64)]
    unmapped = int((ticks < 1).sum())
    if unmapped:
        bad = np.unique(np.asarray(codes)[ticks < 1])[:5]
        raise ValueError(
            f"{unmapped} codes absent from address table "
            f"(first: {[int(c) for c in bad]})")
    return ticks.astype(np.int32)


def codes_from_ticks(table: np.ndarray, ticks: np.ndarray) -> np.ndarray:
    """Resolve ticks to BF16 codes: w = T[k-1]. Raises on invalid ticks."""
    ticks = np.asarray(ticks)
    if ticks.size and (int(ticks.min()) < 1 or int(ticks.max()) > len(table)):
        raise ValueError("tick out of range 1..len(table)")
    return np.asarray(table)[ticks - 1]
