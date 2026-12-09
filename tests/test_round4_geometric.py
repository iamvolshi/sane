"""Round-4 geometric row audit tests (GePeTto 18aa650).

The board-row inheritance audit must reconstruct exactly, inherit
exactly where board-row structure exists (parent and implicit arms),
count exceptions where it does not, and detect a corrupted parent
stream. The modes() padding sentinel (512) must never win a group:
the [:, :512] argmax guard is tested with a group whose pad count
exceeds every real value count.

row_inherited_fraction semantics, from the code: encode returns
miss = mask.mean() with mask = (pred != board_row); the receipt
field is 1 - miss, the HIT fraction (positions where the predicted
board row equals the actual board row). Tests pin that meaning.

Discrimination: corrupted parent stream must break decode equality;
the sentinel test fails if the argmax guard is removed. Run with:
    ~/workspace/.fwvenv/bin/python -m unittest discover -s tests
"""
import importlib.util
import json
import struct
import unittest
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _load(name, relpath):
    spec = importlib.util.spec_from_file_location(name, ROOT / relpath)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


gra = _load("geometric_row_audit", "experiments/geometric_row_audit.py")


def _codes(rows, cols_seed=29):
    """uint16 codes from board rows (9-bit) and random columns (7-bit)."""
    rng = np.random.default_rng(cols_seed)
    cols = rng.integers(0, 128, rows.shape, dtype=np.int64)
    return ((rows.astype(np.int64) << 7) | cols).astype("<u2")


def _rebuild_with_stream(data, stream_index, new_stream):
    hlen, = struct.unpack_from("<I", data)
    method, shape, width, sizes = json.loads(data[4:4 + hlen])
    pos = 4 + hlen
    streams = []
    for size in sizes:
        streams.append(zlib.decompress(data[pos:pos + size]))
        pos += size
    streams[stream_index] = new_stream
    parts = [zlib.compress(s, 9) for s in streams]
    header = json.dumps([method, shape, width, [len(p) for p in parts]],
                        separators=(",", ":")).encode()
    return struct.pack("<I", len(header)) + header + b"".join(parts)


class TestModesSentinelGuard(unittest.TestCase):
    def test_padding_sentinel_never_wins_group(self):
        # Width 8, 5 real columns -> 3 pads of sentinel 512. Real
        # counts: 7 appears twice, 9 twice, 11 once. Pad count (3)
        # exceeds every real count, so an unguarded argmax over the
        # 513-wide histogram would return 512. The [:, :512] guard
        # must return the real mode instead.
        a = np.array([[7, 7, 9, 9, 11]], dtype="<u2")
        out = gra.modes(a, 8)
        self.assertEqual(out.shape, (1, 1))
        self.assertEqual(int(out[0, 0]), 7)
        self.assertNotEqual(int(out[0, 0]), 512)

    def test_modes_exact_multiple_no_padding(self):
        a = np.array([[3, 3, 3, 5, 5, 5, 5, 9]], dtype="<u2")
        self.assertEqual(int(gra.modes(a, 8)[0, 0]), 5)

    def test_modes_per_group_independence(self):
        # Two groups in one row; second group pads 3 of 8.
        a = np.array([[1, 1, 2, 2, 2, 2, 2, 2, 40, 40, 41, 41, 42]],
                     dtype="<u2")
        out = gra.modes(a, 8)
        self.assertEqual([int(x) for x in out[0]], [2, 40])


class TestInheritanceExactness(unittest.TestCase):
    def test_parent_inherits_exactly_where_structure_exists(self):
        # Board row constant within each width-32 group: parent:32
        # must inherit every position and decode exactly.
        rng = np.random.default_rng(11)
        groups = rng.integers(0, 510, size=(16, 4), dtype=np.int64)
        groups = groups + (groups >= 255)
        rows = np.repeat(groups, 32, axis=1)
        a = _codes(rows)
        blob, miss = gra.encode(a, "parent", 32)
        self.assertEqual(miss, 0.0)
        self.assertTrue(np.array_equal(a, gra.decode(blob)))
        result = gra.audit(a)
        self.assertEqual(
            result["arms"]["parent:32"]["row_inherited_fraction"], 1.0)

    def test_implicit_inherits_exactly_on_tensor_row_geometry(self):
        # Board row determined by tensor row index (skip nonfinite
        # row 255): implicit arm must inherit every position. With
        # >= 512 tensor rows the skip is actually exercised: tensor
        # row 254 predicts board row 254, row 255 predicts 256 (255
        # skipped), row 509 predicts 510, row 510 wraps to 0; board
        # rows 255 and 511 never appear in the prediction.
        n, m = 600, 32
        y = np.arange(n, dtype=np.int64) % 510
        pred_rows = y + (y >= 255)
        self.assertEqual(int(pred_rows[254]), 254)
        self.assertEqual(int(pred_rows[255]), 256)
        self.assertEqual(int(pred_rows[509]), 510)
        self.assertEqual(int(pred_rows[510]), 0)
        self.assertNotIn(255, set(pred_rows.tolist()))
        self.assertNotIn(511, set(pred_rows.tolist()))
        rows = np.broadcast_to(pred_rows[:, None], (n, m)).copy()
        a = _codes(rows)
        blob, miss = gra.encode(a, "implicit")
        self.assertEqual(miss, 0.0)
        self.assertTrue(np.array_equal(a, gra.decode(blob)))

    def test_implicit_misses_board_row_255_positions(self):
        # Codes whose board row is 255 (nonfinite exponent row) can
        # never be predicted by the implicit arm: those positions
        # must be counted as exceptions and still decode exactly.
        n, m = 600, 32
        y = np.arange(n, dtype=np.int64) % 510
        rows = np.broadcast_to((y + (y >= 255))[:, None], (n, m)).copy()
        rows[255, :8] = 255  # tensor row 255 predicts 256; force 255
        a = _codes(rows)
        blob, miss = gra.encode(a, "implicit")
        self.assertAlmostEqual(miss, 8 / (n * m), places=12)
        self.assertTrue(np.array_equal(a, gra.decode(blob)))

    def test_noisy_structure_exact_with_exceptions_counted(self):
        # Shared width-64 rows with 10% noise: parent:64 decodes
        # exactly and the inherited fraction equals the true hit
        # fraction computed independently.
        rng = np.random.default_rng(29)
        shared = np.repeat(rng.integers(0, 510, size=(32, 2)), 64, axis=1)
        shared = shared + (shared >= 255)
        noisy = shared.copy()
        flip = rng.random(shared.shape) < 0.1
        noisy[flip] = (noisy[flip] + 37) % 510
        noisy = noisy + (noisy >= 255) * 0  # keep finite rows as built
        a = _codes(noisy)
        blob, miss = gra.encode(a, "parent", 64)
        self.assertTrue(np.array_equal(a, gra.decode(blob)))
        pred = np.repeat(gra.modes(noisy.astype("<u2"), 64), 64, axis=1)
        expected_hit = float((pred == noisy).mean())
        self.assertAlmostEqual(1.0 - miss, expected_hit, places=12)
        self.assertLess(expected_hit, 1.0)
        self.assertGreater(expected_hit, 0.8)

    def test_inherited_fraction_is_hit_fraction(self):
        # Half the positions match the width-1536-style single parent
        # per row by construction: row 0 all board-row 100 except a
        # quarter at 200; parent mode is 100, hits = 3/4.
        rows = np.full((1, 128), 100, dtype=np.int64)
        rows[0, :32] = 200
        a = _codes(rows)
        result = gra.audit(a)
        frac = result["arms"]["parent:128"]["row_inherited_fraction"]
        self.assertAlmostEqual(frac, 0.75, places=12)

    def test_all_arms_roundtrip_on_random_codes(self):
        rng = np.random.default_rng(3)
        rows = rng.integers(0, 510, size=(24, 100))
        rows = rows + (rows >= 255)
        a = _codes(rows)
        result = gra.audit(a)  # raises on any roundtrip failure
        for name, arm in result["arms"].items():
            self.assertGreater(arm["bytes"], 0, name)


class TestCorruptionDiscrimination(unittest.TestCase):
    def test_corrupted_parent_stream_breaks_decode(self):
        rng = np.random.default_rng(11)
        groups = rng.integers(0, 510, size=(16, 4), dtype=np.int64)
        groups = groups + (groups >= 255)
        a = _codes(np.repeat(groups, 32, axis=1))
        blob, _ = gra.encode(a, "parent", 32)
        self.assertTrue(np.array_equal(a, gra.decode(blob)))
        # Corrupt the parent stream (stream 0): flip one parent's
        # low bit. Decode must no longer reproduce the input (the
        # mask/exception streams were built for the true parents).
        hlen, = struct.unpack_from("<I", blob)
        _, _, _, sizes = json.loads(blob[4:4 + hlen])
        pos = 4 + hlen
        parent_stream = zlib.decompress(blob[pos:pos + sizes[0]])
        parents = gra.unpack(parent_stream, 16 * 4, 9)
        parents[0] = (int(parents[0]) + 1) % 512
        bad = _rebuild_with_stream(blob, 0, gra.pack(parents, 9))
        self.assertFalse(np.array_equal(a, gra.decode(bad)))

    def test_corrupted_exception_stream_breaks_decode(self):
        rng = np.random.default_rng(5)
        rows = rng.integers(0, 510, size=(8, 64))
        rows = rows + (rows >= 255)
        a = _codes(rows)
        blob, miss = gra.encode(a, "parent", 32)
        self.assertGreater(miss, 0.0)
        hlen, = struct.unpack_from("<I", blob)
        _, _, _, sizes = json.loads(blob[4:4 + hlen])
        pos = 4 + hlen + sizes[0] + sizes[1]
        exc_stream = zlib.decompress(blob[pos:pos + sizes[2]])
        n_exc = int(round(miss * a.size))
        exc = gra.unpack(exc_stream, n_exc, 9)
        exc[0] = (int(exc[0]) + 1) % 512
        bad = _rebuild_with_stream(blob, 2, gra.pack(exc, 9))
        self.assertFalse(np.array_equal(a, gra.decode(bad)))


if __name__ == "__main__":
    unittest.main()
