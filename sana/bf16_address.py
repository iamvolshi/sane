"""Exact BF16 code addressing driven by a KTN standing numerical state.

This module addresses BF16 codes, NOT a Nemotron layer: torch integration,
record provenance, neuron firing, and model parity remain separate gates.
"""
from __future__ import annotations

from dataclasses import dataclass
import struct
from typing import Iterable

GRID = 100_000
MAX_TICK = 100_000


def bf16_to_float(code: int) -> float:
    """BF16 bit pattern -> exact Python float32-representable value."""
    if not 0 <= code < (1 << 16):
        raise ValueError("BF16 code out of range")
    return struct.unpack(">f", struct.pack(">I", code << 16))[0]


def float_to_bf16_exact(value: float) -> int:
    """Reject non-BF16-representable values instead of rounding them."""
    bits = struct.unpack(">I", struct.pack(">f", value))[0]
    if bits & 0xFFFF:
        raise ValueError("Value is not exactly representable as BF16")
    return bits >> 16


@dataclass(frozen=True)
class AddressTable:
    """A single table of BF16 codes, with a 1-based numerical tick index.

    Tick 0 is reserved by the original position/fire prototype for an
    unaddressed zero weight; zero in a table remains representable at a
    nonzero tick. The exact state mapping is tick / GRID.
    """

    codes: tuple[int, ...]

    @classmethod
    def from_codes(cls, codes: Iterable[int]) -> "AddressTable":
        values = tuple(int(c) for c in codes)
        if not values or len(values) > MAX_TICK:
            raise ValueError("Table must contain 1..100000 addresses")
        if len(values) != len(set(values)):
            raise ValueError("Duplicate BF16 codes")
        if any(c < 0 or c > 0xFFFF for c in values):
            raise ValueError("BF16 code out of range")
        return cls(values)

    def position_for_code(self, code: int) -> float:
        try:
            idx = self.codes.index(code)
        except ValueError as exc:
            raise KeyError(f"BF16 code not in address table: {code}") from exc
        return (idx + 1) / GRID

    def code_at_position(self, position: float) -> int:
        tick = round(position * GRID)
        if not (1 <= tick <= len(self.codes)) or position != tick / GRID:
            raise ValueError("Invalid seated position")
        return self.codes[tick - 1]

    def weight_at_position(self, position: float) -> float:
        return bf16_to_float(self.code_at_position(position))
