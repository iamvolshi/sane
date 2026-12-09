"""SANA native state-addressed linear layer (build slice 1).

The neuron's standing numerical state (tick) resolves its weight from
the shared table: w = T[k-1]. The layer stores packed tick states
(15-bit ranks, serialized), never a dense weight matrix. Execution
resolves one tile of rows at a time into the original linear
operator; resident workspace is one tile, measured, not asserted.

Mechanism (Darren, Dec 8, 2026): pointers are neuron states inside
the 10,001-state space (ticks 1..16633 here, tick 0 reserved
unaddressed zero); the table is written once and shared; resolution
is exact BF16 by construction. No hash chain in the math path (the
chain is the record layer's security lock, Dec 8, 9:22 PM EST).
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

from sana.packing import codes_from_ticks, pack_bits, ticks_from_codes, unpack_bits

RANK_BITS = 15
DEFAULT_TILE_ROWS = 64


def bf16_codes_to_f32(codes: np.ndarray) -> np.ndarray:
    return (codes.astype(np.uint32) << 16).view(np.float32)


class StateAddressedLinear:
    """Linear operator over state-addressed weights.

    Standing state: packed 15-bit ranks (tick - 1), serialized bytes.
    forward() tile-decodes ranks to ticks, resolves w = T[k-1] to
    exact BF16 codes, widens to float32, and applies the original
    linear operator (matvec) per tile.
    """

    def __init__(self, table: np.ndarray, packed_ranks: bytes,
                 shape: tuple[int, int], tile_rows: int = DEFAULT_TILE_ROWS):
        rows, cols = shape
        if rows <= 0 or cols <= 0:
            raise ValueError("shape must be positive")
        if tile_rows <= 0:
            raise ValueError("tile_rows must be positive")
        self.table = np.asarray(table, dtype=np.uint16)
        self.packed_ranks = bytes(packed_ranks)
        self.shape = (int(rows), int(cols))
        self.tile_rows = int(tile_rows)
        # Validate serialized length and padding at construction.
        unpack_bits(self.packed_ranks, RANK_BITS, rows * cols)
        self._table_f32 = bf16_codes_to_f32(self.table)
        # Big-endian word view of the packed stream (zero-copy view of
        # a padded buffer built once; tile extraction gathers from it).
        raw = np.frombuffer(self.packed_ranks, dtype=np.uint8)
        pad = (-len(raw)) % 8
        if pad:
            raw = np.concatenate([raw, np.zeros(pad, dtype=np.uint8)])
        self._words = raw.view(">u8").astype(np.uint64)

    @classmethod
    def seat(cls, codes: np.ndarray, table: np.ndarray,
             tile_rows: int = DEFAULT_TILE_ROWS) -> "StateAddressedLinear":
        """Seat BF16 codes as standing tick states (import at birth)."""
        codes = np.asarray(codes)
        if codes.ndim != 2:
            raise ValueError("codes must be a 2-D tensor")
        ticks = ticks_from_codes(table, codes)
        packed = pack_bits((ticks - 1).ravel().astype(np.uint64), RANK_BITS)
        return cls(table, packed, codes.shape, tile_rows)

    @property
    def state_bytes(self) -> int:
        return len(self.packed_ranks)

    @property
    def table_bytes(self) -> int:
        return int(self.table.nbytes)

    def tile_workspace_bytes(self) -> int:
        """Resident execution workspace model, per tile.

        Components (all tile- or chunk-bounded, none scale with the
        full tensor): resolved BF16 codes (2 B/elem), float32
        widening (4 B/elem), decoded ranks (8 B/elem), decode index
        arrays bounded by DECODE_CHUNK (9 arrays x 8 B x chunk).
        The packed state and table are resident storage, counted
        separately (state_bytes, table_bytes), not workspace.
        """
        rows, cols = self.shape
        tile = min(self.tile_rows, rows)
        elems = tile * cols
        return int(elems * (2 + 4 + 8) + 9 * 8 * min(self.DECODE_CHUNK, elems))

    DECODE_CHUNK = 8192  # values per decode chunk; bounds index workspace

    def _tile_ranks(self, start: int, count: int) -> np.ndarray:
        """Decode only ranks [start, start+count) from the packed stream.

        Chunked word-sliced extraction: index arrays are bounded by
        DECODE_CHUNK, not by tile size, so decode workspace stays
        chunk-sized. The full rank array is never materialized on
        the execution path. Bits are MSB-first per value (pack_bits).
        """
        words = self._words
        ranks = np.empty(count, dtype=np.uint64)
        mask = np.uint64((1 << RANK_BITS) - 1)
        for c0 in range(0, count, self.DECODE_CHUNK):
            c1 = min(c0 + self.DECODE_CHUNK, count)
            n = c1 - c0
            pos = np.arange(n, dtype=np.int64) * RANK_BITS + (start + c0) * RANK_BITS
            wi = (pos // 64).astype(np.intp)
            shift = 64 - RANK_BITS - (pos % 64)
            hi = words[wi]
            nxt = words[np.minimum(wi + 1, len(words) - 1)]
            sh_pos = np.clip(shift, 0, 63).astype(np.uint64)
            sh_neg = np.clip(-shift, 0, 63).astype(np.uint64)
            sh_cross = np.clip(64 + shift, 0, 63).astype(np.uint64)
            ranks[c0:c1] = np.where(
                shift >= 0,
                (hi >> sh_pos) & mask,
                ((hi << sh_neg) | (nxt >> sh_cross)) & mask)
        return ranks

    def _tile_weights_f32(self, r0: int, r1: int) -> np.ndarray:
        rows, cols = self.shape
        start = r0 * cols
        count = (r1 - r0) * cols
        ranks = self._tile_ranks(start, count)
        if int(ranks.max(initial=0)) >= len(self.table):
            raise ValueError("tick out of range 1..len(table)")
        codes = self.table[ranks.astype(np.intp)]
        return bf16_codes_to_f32(codes).reshape(r1 - r0, cols)

    def resolve_codes(self) -> np.ndarray:
        """Resolve every standing state to its BF16 code (verification)."""
        rows, cols = self.shape
        ranks = unpack_bits(self.packed_ranks, RANK_BITS, rows * cols)
        ticks = (ranks + 1).astype(np.int64)
        return codes_from_ticks(self.table, ticks).reshape(rows, cols)

    def verify_resolution(self, expected_codes: np.ndarray) -> int:
        """Count BF16 bit mismatches against the seated tensor. 0 = exact.

        States outside the table count as mismatches (resolution
        failure), so a corrupted state fails the check instead of
        raising past it. forward() still rejects out-of-range states.
        """
        rows, cols = self.shape
        expected = np.asarray(expected_codes, dtype=np.uint16)
        if expected.shape != (rows, cols):
            raise ValueError("shape mismatch in resolution check")
        mismatches = 0
        chunk_rows = max(1, (1 << 22) // cols)
        for r0 in range(0, rows, chunk_rows):
            r1 = min(r0 + chunk_rows, rows)
            ranks = self._tile_ranks(r0 * cols, (r1 - r0) * cols)
            valid = ranks < len(self.table)
            resolved = np.zeros((r1 - r0) * cols, dtype=np.uint16)
            resolved[valid] = self.table[ranks[valid].astype(np.intp)]
            mismatch = (resolved.reshape(r1 - r0, cols) != expected[r0:r1]) \
                | (~valid).reshape(r1 - r0, cols)
            mismatches += int(mismatch.sum())
        return mismatches

    def forward(self, x: np.ndarray, accumulation: str = "float32") -> np.ndarray:
        """Apply the original linear operator tile by tile.

        accumulation="float32": BLAS matvec per tile (production path).
        accumulation="float64": pinned float64 sequential accumulation
        (parity reference; identical order tiled and dense).
        """
        rows, cols = self.shape
        x = np.asarray(x, dtype=np.float32)
        if x.shape != (cols,):
            raise ValueError(f"x must have shape ({cols},), got {x.shape}")
        if accumulation == "float32":
            y = np.empty(rows, dtype=np.float32)
            for r0 in range(0, rows, self.tile_rows):
                r1 = min(r0 + self.tile_rows, rows)
                y[r0:r1] = self._tile_weights_f32(r0, r1) @ x
            return y
        if accumulation == "float64":
            y = np.empty(rows, dtype=np.float64)
            xf = x.astype(np.float64)
            for r0 in range(0, rows, self.tile_rows):
                r1 = min(r0 + self.tile_rows, rows)
                w = self._tile_weights_f32(r0, r1).astype(np.float64)
                y[r0:r1] = w @ xf
            return y
        raise ValueError(f"unknown accumulation {accumulation!r}")


def read_safetensors_tensor(path: str | Path, tensor_name: str) -> np.ndarray:
    """Read one BF16 tensor's codes from a safetensors file (memmap copy)."""
    path = Path(path)
    with path.open("rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len))
    if tensor_name not in header:
        raise KeyError(f"tensor {tensor_name!r} not in {path}")
    spec = header[tensor_name]
    if spec["dtype"] != "BF16":
        raise ValueError(f"tensor {tensor_name!r} dtype {spec['dtype']}, expected BF16")
    start, end = spec["data_offsets"]
    codes = np.memmap(path, dtype="<u2", mode="r",
                      offset=8 + header_len + start, shape=(end - start) // 2)
    return np.array(codes).reshape(spec["shape"]).copy()


def build_global_table(paths: list[str | Path]) -> np.ndarray:
    """Sorted table of every distinct BF16 code across the shards."""
    present = np.zeros(65536, dtype=bool)
    for path in paths:
        path = Path(path)
        with path.open("rb") as f:
            header_len = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(header_len))
        for name, spec in header.items():
            if name == "__metadata__":
                continue
            start, end = spec["data_offsets"]
            codes = np.memmap(path, dtype="<u2", mode="r",
                              offset=8 + header_len + start, shape=(end - start) // 2)
            for offset in range(0, codes.size, 4_000_000):
                present |= np.bincount(codes[offset:offset + 4_000_000],
                                       minlength=65536) > 0
    return np.flatnonzero(present).astype(np.uint16)
