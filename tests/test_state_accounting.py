"""Gate-2 accounting discrimination tests (Abel rounds 2 and 5).

Covers the serialized-form verification boundary: pack/unpack are
exact inverses, a corrupted serialized stream is detected by decode
comparison, and an unmapped BF16 code raises instead of silently
mapping to tick 0. Round 5 (Cain delta D2) adds one discrimination
test per invalid-domain case Cain reproduced against the pre-fix
packing module: each case silently truncated, wrapped, or was
accepted (or raised the wrong exception type) before the fix and
must raise ValueError now. Run with:
    ~/workspace/.fwvenv/bin/python -m unittest discover -s tests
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
        table = np.array([0x0000, 0x3F80, 0x4000, 0xBF80], dtype=np.uint16)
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
    # Sorted table: tick is rank in the sorted table (manifest
    # semantics). Round 6 hardening rejects unsorted tables, so the
    # positional-rank table used in rounds 2-5 is replaced here.
    TABLE = np.array([0x0000, 0x3F80, 0x4000, 0xBF80], dtype=np.uint16)

    def test_mapped_codes_get_ticks_from_1(self):
        ticks = ticks_from_codes(self.TABLE, np.array([0x3F80, 0xBF80]))
        self.assertEqual(ticks.tolist(), [2, 4])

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


class TestPackingDomainBoundaries(unittest.TestCase):
    """Cain delta D2: invalid domains raise ValueError, never wrap.

    Pre-fix behavior (reproduced against git-show of the old module):
    pack_bits([1.9], 15) truncated to 1; pack_bits([-1], 64) wrapped
    to 2**64 - 1; pack_bits([True], 15) packed as 1; width 65 was
    accepted; unpack_bits accepted nonzero padding bits (repack
    differed); ticks_from_codes truncated float code 16256.9 to tick
    3, accepted a duplicate table (last-rank-wins), and raised
    IndexError for code 65536; codes_from_ticks accepted bool True
    as tick 1 and raised IndexError for float ticks.
    """

    TABLE = np.array([0x0000, 0x3F80, 0x4000, 0xBF80], dtype=np.uint16)

    def test_pack_rejects_float_values(self):
        with self.assertRaises(ValueError):
            pack_bits([1.9], 15)

    def test_pack_rejects_negative_no_wrap(self):
        with self.assertRaises(ValueError):
            pack_bits([-1], 64)
        with self.assertRaises(ValueError):
            pack_bits(np.array([-1], dtype=np.int64), 15)

    def test_pack_rejects_bool_values(self):
        with self.assertRaises(ValueError):
            pack_bits([True], 15)

    def test_pack_rejects_width_out_of_range(self):
        with self.assertRaises(ValueError):
            pack_bits([1], 0)
        with self.assertRaises(ValueError):
            pack_bits([1], 65)
        with self.assertRaises(ValueError):
            pack_bits([1], 15.0)

    def test_pack_width64_max_value_roundtrips(self):
        v = np.array([2**64 - 1], dtype=np.uint64)
        self.assertEqual(
            unpack_bits(pack_bits(v, 64), 64, 1).tolist(), v.tolist())

    def test_unpack_rejects_nonzero_padding(self):
        data = bytearray(pack_bits([0], 15))
        data[-1] |= 1  # the single padding bit
        with self.assertRaises(ValueError):
            unpack_bits(bytes(data), 15, 1)

    def test_unpack_rejects_bad_width_and_count(self):
        with self.assertRaises(ValueError):
            unpack_bits(b"\x00" * 9, 65, 1)
        with self.assertRaises(ValueError):
            unpack_bits(b"\x00\x00", 15, 1.0)
        with self.assertRaises(ValueError):
            unpack_bits(b"", 15, -1)

    def test_unpack_repack_identity_on_valid(self):
        rng = np.random.default_rng(29)
        for width, n in ((15, 7), (17, 5), (1, 9), (64, 3)):
            v = rng.integers(0, 1 << min(width, 62), size=n, dtype=np.uint64)
            data = pack_bits(v, width)
            self.assertEqual(pack_bits(unpack_bits(data, width, n), width), data)

    def test_ticks_rejects_float_codes(self):
        with self.assertRaises(ValueError):
            ticks_from_codes(self.TABLE, np.array([16256.9]))

    def test_ticks_rejects_duplicate_table(self):
        dup = np.array([0x3F80, 0x3F80, 0x4000], dtype=np.uint16)
        with self.assertRaises(ValueError):
            ticks_from_codes(dup, np.array([0x3F80]))

    def test_ticks_rejects_unsorted_table(self):
        # Cain delta-2 hardening: tick is sorted-table rank. Pre-fix,
        # an unsorted table was accepted and assigned positional
        # ranks (0x3F80 -> tick 3 below), silently disagreeing with
        # sorted-table rank semantics (0x3F80 -> rank 2).
        unsorted = np.array([0xBF80, 0x0000, 0x3F80, 0x4000], dtype=np.uint16)
        with self.assertRaises(ValueError):
            ticks_from_codes(unsorted, np.array([0x3F80]))
        with self.assertRaises(ValueError):
            codes_from_ticks(unsorted, np.array([1]))
        # A single descent anywhere rejects, even at the tail.
        tail = np.array([0x0000, 0x3F80, 0xBF80, 0x4000], dtype=np.uint16)
        with self.assertRaises(ValueError):
            ticks_from_codes(tail, np.array([0x4000]))
        # Sorted and single-entry tables still work.
        self.assertEqual(
            ticks_from_codes(self.TABLE, np.array([0x4000])).tolist(), [3])
        self.assertEqual(
            ticks_from_codes(
                np.array([0x3F80], dtype=np.uint16),
                np.array([0x3F80])).tolist(), [1])

    def test_ticks_rejects_out_of_range_codes_valueerror(self):
        # Pre-fix: code 65536 raised IndexError; code -1 wrapped to
        # rank[65535]. Both must now raise ValueError explicitly.
        with self.assertRaises(ValueError):
            ticks_from_codes(self.TABLE, np.array([65536]))
        with self.assertRaises(ValueError):
            ticks_from_codes(self.TABLE, np.array([-1]))

    def test_ticks_rejects_bool_codes(self):
        # Table contains code 1, so bool True would silently map to
        # its tick if bool were treated as integer 1.
        table = np.array([1, 2], dtype=np.uint16)
        with self.assertRaises(ValueError):
            ticks_from_codes(table, np.array([True]))

    def test_codes_from_ticks_rejects_bool_and_float(self):
        with self.assertRaises(ValueError):
            codes_from_ticks(self.TABLE, np.array([True]))
        with self.assertRaises(ValueError):
            codes_from_ticks(self.TABLE, np.array([1.9]))

    def test_codes_from_ticks_rejects_negative(self):
        with self.assertRaises(ValueError):
            codes_from_ticks(self.TABLE, np.array([-3]))


class TestRecordUpperAnalytic(unittest.TestCase):
    """Cain delta-2 E1/E2: the record upper is the analytic protocol
    maximum, dominates every sampled row, and projections ceiling.

    Pre-fix failure (round 5 receipt): upper basis was the spread-row
    max 818.502 B/state, below the sampled constant-tick-16633
    extreme 818.596 in the same receipt; projections used round()
    under a "byte counts ceilinged" kind string.
    """

    @classmethod
    def setUpClass(cls):
        import json
        import math
        from pathlib import Path
        cls.math = math
        path = (Path(__file__).resolve().parent.parent
                / "receipts" / "gate2-receipt.json")
        cls.receipt = json.loads(path.read_text())
        cls.sample = cls.receipt["record_metadata_accounting"]["record_sample"]
        cls.cols = cls.receipt["shape"][1]
        cls.rows = cls.receipt["shape"][0]
        cls.n_weights = cls.receipt["weights"]

    def test_upper_dominates_every_sampled_row(self):
        upper = self.sample["analytic_upper"]
        for row in self.sample["sampled_rows"]:
            self.assertGreaterEqual(
                upper["row_bytes_upper_full_record"],
                row["full_record_json_bytes"], f"row {row['row']}")
            self.assertGreaterEqual(
                upper["row_bytes_upper_standing_only"],
                row["standing_rows_json_bytes"], f"row {row['row']}")

    def test_analytic_model_from_receipt_rows(self):
        # Re-derive C and the maximum from the receipt's own sampled
        # rows: bytes = C + sum of standing-value repr lengths.
        grid = 100_000
        repr_len = {t: len(repr(t / grid)) for t in range(1, 16634)}
        self.assertEqual(min(repr_len.values()), 3)
        self.assertEqual(max(repr_len.values()), 7)
        upper = self.sample["analytic_upper"]
        self.assertEqual(upper["repr_len_max_chars"], 7)
        witness = next(r for r in self.sample["sampled_rows"]
                       if r["row"] == "constant_tick_16633")
        self.assertEqual(upper["row_bytes_upper_full_record"],
                         witness["full_record_json_bytes"])
        self.assertEqual(upper["row_bytes_upper_standing_only"],
                         witness["standing_rows_json_bytes"])
        self.assertEqual(
            upper["c_full_record_bytes"] + self.cols * 7,
            witness["full_record_json_bytes"])
        self.assertEqual(
            upper["c_standing_bytes"] + self.cols * 7,
            witness["standing_rows_json_bytes"])

    def test_gate_proj_and_projection_uppers_exact_and_ceilinged(self):
        upper = self.sample["analytic_upper"]
        self.assertEqual(
            self.sample["gate_proj_record_bytes_upper_full_analytic_max_based"],
            upper["row_bytes_upper_full_record"] * self.rows)
        self.assertEqual(
            self.sample["gate_proj_record_bytes_upper_standing_analytic_max_based"],
            upper["row_bytes_upper_standing_only"] * self.rows)
        proj = self.receipt["full_model_projections"]
        full_n = proj["N_full"]
        expect_upper = -(-upper["row_bytes_upper_full_record"] * full_n
                         // self.cols)
        self.assertEqual(
            proj["record_bytes_upper_full_record_analytic_max_based"],
            expect_upper)
        mean_bps = self.sample["bytes_per_state_full_record_spread_rows"]["mean"]
        self.assertEqual(
            proj["record_bytes_estimate_full_record_mean_based"],
            self.math.ceil(mean_bps * full_n))

    def test_arm_combined_uppers_use_analytic_record_upper(self):
        record_upper = self.sample[
            "gate_proj_record_bytes_upper_full_analytic_max_based"]
        arms = self.receipt["state_accounting_measured_gate_proj"]
        for name, arm in arms.items():
            if not isinstance(arm, dict) or "combined_total_bytes_upper" not in arm:
                continue
            self.assertEqual(
                arm["record_bytes_upper_full_record_analytic_max_based"],
                record_upper, name)
            self.assertEqual(
                arm["combined_total_bytes_upper"],
                arm["state_plus_table_bytes"] + record_upper
                + arm["metadata_bytes"], name)


if __name__ == "__main__":
    unittest.main()
