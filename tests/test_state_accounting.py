"""Gate-2 accounting discrimination tests (Abel round 2).

Covers the serialized-form verification boundary: pack/unpack are
exact inverses, a corrupted serialized stream is detected by decode
comparison, and an unmapped BF16 code raises instead of silently
mapping to tick 0. Run with:
    python -m unittest discover -s tests -v
"""
import unittest

import numpy as np

from sana.packing import codes_from_ticks, pack_bits, ticks_from_codes, unpack_bits


class TestPacking(unittest.TestCase):
    def test_pack_unpack_roundtrip(self):
        rng = np.random.default_rng(29)
        for width in (1, 5, 15, 17, 20):
            values = rng.integers(0, 1 << width, size=1000)
            decoded = unpack_bits(pack_bits(values, width), width, len(values))
            self.assertTrue((decoded == values).all(), f"width {width}")

    def test_unpack_rejects_wrong_length(self):
        data = pack_bits([1, 2, 3], 15)
        with self.assertRaises(ValueError):
            unpack_bits(data[:-1], 15, 3)
        with self.assertRaises(ValueError):
            unpack_bits(data + b"\x00", 15, 3)

    def test_pack_rejects_overflow(self):
        with self.assertRaises(ValueError):
            pack_bits([1 << 15], 15)

    def test_corrupted_stream_detected_by_decode(self):
        # The shipped verification decodes serialized bytes and compares
        # against ground truth; a single flipped byte must be caught.
        table = np.array([0xBF80, 0x0000, 0x3F80, 0x4000], dtype=np.uint16)
        codes = np.array([0x3F80, 0xBF80, 0x4000, 0x0000], dtype=np.uint16)
        ticks = ticks_from_codes(table, codes)
        stream = bytearray(pack_bits((ticks - 1).astype(np.uint64), 15))
        clean = codes_from_ticks(
            table, unpack_bits(bytes(stream), 15, len(codes)) + 1)
        self.assertTrue((clean == codes).all())
        stream[0] ^= 0xFF
        # Detection takes either form: decode raises on an out-of-range
        # tick, or the decoded codes differ from ground truth. Silent
        # equality is the only failure.
        try:
            corrupted = codes_from_ticks(
                table, unpack_bits(bytes(stream), 15, len(codes)) + 1)
            detected = not (corrupted == codes).all()
        except ValueError:
            detected = True
        self.assertTrue(detected)


class TestTicksFromCodes(unittest.TestCase):
    TABLE = np.array([0xBF80, 0x0000, 0x3F80, 0x4000], dtype=np.uint16)

    def test_mapped_codes_get_ticks_from_1(self):
        ticks = ticks_from_codes(self.TABLE, np.array([0x3F80, 0xBF80]))
        self.assertEqual(ticks.tolist(), [3, 1])

    def test_unmapped_code_raises(self):
        # 0x1234 is absent from the table. The pre-fix mapping
        # (zero-initialized rank array) silently returned tick 0, the
        # reserved unaddressed-zero position; that must now raise.
        with self.assertRaises(ValueError):
            ticks_from_codes(self.TABLE, np.array([0x3F80, 0x1234]))

    def test_codes_from_ticks_rejects_invalid(self):
        with self.assertRaises(ValueError):
            codes_from_ticks(self.TABLE, np.array([0]))
        with self.assertRaises(ValueError):
            codes_from_ticks(self.TABLE, np.array([len(self.TABLE) + 1]))


if __name__ == "__main__":
    unittest.main()
