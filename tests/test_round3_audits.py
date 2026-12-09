"""Round-3 audit tests: BF16 geometry parity + derived-trim exactness.

GePeTto's bf16_geometry board must preserve the pinned sorted-table
rank semantics of sana.bf16_address.AddressTable: board rank(code)
equals the 1-based sorted-table tick for every vocabulary code, and
the coordinate inverse returns the code. The derived-trim audit must
reconstruct exactly with corrections counted, recover exact repeated
patterns when the sample admits them, and detect a corrupted
correction stream.

Discrimination: each parity/exactness check is paired with a targeted
mutation (flipped membership mask bit; semantically corrupted
correction digit) that must break the check. Run with:
    ~/workspace/.fwvenv/bin/python -m unittest discover -s tests
"""
import importlib.util
import json
import os
import struct
import unittest
import zlib
from pathlib import Path

import numpy as np

from sana.bf16_address import AddressTable, GRID
from sana.packing import ticks_from_codes

ROOT = Path(__file__).resolve().parents[1]


def _load(name, relpath):
    spec = importlib.util.spec_from_file_location(name, ROOT / relpath)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


geo = _load("bf16_geometry", "experiments/bf16_geometry.py")
der = _load("derived_trim_audit", "experiments/derived_trim_audit.py")

# Pinned subset of the real Nemotron vocabulary: distinct gate_proj
# BF16 codes at sorted indices [0,1,2,3,10,100,500,1000,2000,3000,
# 4000,4725] of the hash-verified checkpoint (4,726 in-tensor codes).
PINNED_REAL_SUBSET = (
    0x32A2, 0x3302, 0x3306, 0x3327, 0x3409, 0x3581,
    0x3764, 0x3958, 0x3D40, 0xB7EE, 0xBBD6, 0xBEDC,
)


def _parity_ok(board, codes):
    """True iff board rank/coordinate agree with sorted-table ticks."""
    codes = [int(c) for c in codes]
    table = AddressTable.from_codes(codes)
    ticks = ticks_from_codes(np.array(codes, dtype=np.uint16),
                             np.array(codes, dtype=np.uint16))
    try:
        restored = geo.VocabularyBoard.restore(board.serialize())
        for i, code in enumerate(codes, 1):
            if board.rank(code) != i or restored.rank(code) != i:
                return False
            if geo.code_at(*restored.coordinate(i)) != code:
                return False
            if int(ticks[i - 1]) != i:
                return False
            if table.code_at_position(i / GRID) != code:
                return False
    except (ValueError, RuntimeError):
        return False
    return True


class TestBF16GeometryParity(unittest.TestCase):
    def test_pinned_real_subset_parity(self):
        board = geo.VocabularyBoard(PINNED_REAL_SUBSET)
        self.assertTrue(_parity_ok(board, PINNED_REAL_SUBSET))
        # Rank zero is reserved; the first code stands at rank 1.
        self.assertEqual(board.rank(PINNED_REAL_SUBSET[0]), 1)
        with self.assertRaises(ValueError):
            board.coordinate(0)

    def test_full_real_vocabulary_parity(self):
        candidates = [
            os.environ.get("SANA_BF16_CODES_NPY"),
            str(Path.home() / "workspace/sana-data/nemotron_bf16_codes.npy"),
            "/tmp/abel-sana3/nemotron_bf16_codes.npy",
        ]
        path = next((p for p in candidates if p and Path(p).exists()), None)
        if path is None:
            self.skipTest("real Nemotron codes .npy not present")
        codes = np.load(path, allow_pickle=False)
        self.assertEqual(codes.dtype, np.dtype("uint16"))
        self.assertEqual(len(codes), 16633)
        self.assertTrue(bool((np.diff(codes.astype(np.int64)) > 0).all()))
        board = geo.VocabularyBoard(codes.tolist())
        self.assertTrue(_parity_ok(board, codes.tolist()))

    def test_flipped_mask_bit_breaks_parity(self):
        board = geo.VocabularyBoard(PINNED_REAL_SUBSET)
        self.assertTrue(_parity_ok(board, PINNED_REAL_SUBSET))
        # Clear one occupied membership bit: parity must now fail
        # (the mutated board can no longer rank that code).
        code = PINNED_REAL_SUBSET[5]
        row, col = divmod(code, geo.COLS)
        board.masks[row] ^= (1 << col)
        self.assertFalse(_parity_ok(board, PINNED_REAL_SUBSET))

    def test_format_self_test_counts(self):
        result = geo.self_test()
        self.assertEqual(result["coordinate_checks"], 65536)
        total = (result["finite_bit_exact"] + result["infinity_bit_exact"]
                 + result["nan_class_checks"])
        self.assertEqual(total, 65536)


def _synthetic_pattern_ranks():
    rng = np.random.default_rng(7)
    patterns = rng.integers(0, 10, size=(8, der.B), dtype="u1")
    rows, cols = 128, 128
    d = np.empty((rows, cols), dtype="u1")
    for r in range(rows):
        for b in range(cols // der.B):
            d[r, b * der.B:(b + 1) * der.B] = patterns[(r * 2 + b) % 8]
    # Cast wide before arithmetic: numpy 2.x strict promotion rejects
    # Python int + uint8 when the scalar overflows uint8 (round-4 fix).
    return (d.astype(np.int64) + 1000).astype("<u2"), d, patterns


def _rebuild_with_stream(data, stream_index, new_stream):
    hlen, = struct.unpack_from("<I", data)
    method, shape, sizes = json.loads(data[4:4 + hlen])
    pos = 4 + hlen
    streams = []
    for size in sizes:
        streams.append(zlib.decompress(data[pos:pos + size]))
        pos += size
    streams[stream_index] = new_stream
    parts = [zlib.compress(s, 9) for s in streams]
    header = json.dumps([method, shape, [len(p) for p in parts]],
                        separators=(",", ":")).encode()
    return struct.pack("<I", len(header)) + header + b"".join(parts)


class TestDerivedTrimAudit(unittest.TestCase):
    def test_fit_recovers_exact_repeated_patterns(self):
        ranks, d, patterns = _synthetic_pattern_ranks()
        blocks = der.blocks(d.astype("u1"))
        p, ids = der.fit(blocks)
        # Every known pattern is recovered and assignment is exact.
        self.assertEqual({tuple(row) for row in p.tolist()},
                         {tuple(row) for row in patterns.tolist()})
        self.assertTrue(bool((p[ids] == blocks).all()))
        result = der.audit(ranks)
        for method in ("pattern", "base_pattern"):
            self.assertTrue(result["arms"][method]["exact"], method)
            self.assertEqual(
                result["arms"][method]["correction_fraction"], 0.0, method)

    def test_random_ranks_exact_with_corrections_counted(self):
        ranks = np.random.default_rng(29).integers(
            1, 16634, size=(64, 192)).astype("<u2")
        result = der.audit(ranks)
        for method, arm in result["arms"].items():
            self.assertTrue(arm["exact"], method)
            data, misses = der.encode(ranks, method)
            self.assertTrue(bool((der.decode(data) == ranks).all()), method)
            if method in ("rank", "direct_trim"):
                self.assertEqual(misses, 0, method)
            else:
                self.assertGreater(misses, 0, method)
                self.assertAlmostEqual(
                    arm["correction_fraction"], misses / ranks.size, places=12)

    def test_corrupted_correction_stream_breaks_decode(self):
        ranks = np.random.default_rng(29).integers(
            1, 16634, size=(32, 128)).astype("<u2")
        data, misses = der.encode(ranks, "base_mode")
        self.assertGreater(misses, 0)
        self.assertTrue(bool((der.decode(data) == ranks).all()))
        # Semantically corrupt the first correction digit, then
        # re-serialize with valid framing and compression. Decode
        # must now disagree with the original ranks.
        hlen, = struct.unpack_from("<I", data)
        _, _, sizes = json.loads(data[4:4 + hlen])
        pos = 4 + hlen
        streams = []
        for size in sizes:
            streams.append(zlib.decompress(data[pos:pos + size]))
            pos += size
        corrections = der.unpack(streams[-1], misses, 4).copy()
        corrections[0] = (int(corrections[0]) + 1) % 10
        bad = _rebuild_with_stream(data, len(streams) - 1,
                                   der.packed(corrections, 4))
        try:
            detected = not bool((der.decode(bad) == ranks).all())
        except Exception:
            detected = True
        self.assertTrue(detected)


if __name__ == "__main__":
    unittest.main()
