"""Gate-1 discrimination tests (Abel extension; ChatGPT tests untouched).

Each headline check must FAIL when a table entry is mutated or a position
is off-grid, and pass on the true table. Run with:
    ~/workspace/.fwvenv/bin/python -m unittest discover -s tests
"""
import unittest

from sana.bf16_address import AddressTable, GRID, bf16_to_float


def resolution_mismatches(table, expected_codes):
    bad = 0
    for code in expected_codes:
        if table.code_at_position(table.position_for_code(code)) != code:
            bad += 1
    return bad


def headline_mismatches(table, expected_codes):
    """Headline-style check: seated position i+1 must resolve to the
    expected direct code at that seat. Unlike roundtrip identity
    (position_for_code then code_at_position), this compares against
    ground truth per seat, so a mutated table entry is caught."""
    bad = 0
    for i, code in enumerate(expected_codes):
        if table.code_at_position((i + 1) / GRID) != code:
            bad += 1
        if table.weight_at_position((i + 1) / GRID) != bf16_to_float(code):
            bad += 1
    return bad


def weight_mismatches(table, expected_codes):
    bad = 0
    for code in expected_codes:
        if table.weight_at_position(table.position_for_code(code)) != bf16_to_float(code):
            bad += 1
    return bad


class TestMutationDiscrimination(unittest.TestCase):
    CODES = (0xBF80, 0x0000, 0x3F80, 0x4000, 0xC000, 0x3DCC)

    def test_true_table_passes(self):
        table = AddressTable.from_codes(self.CODES)
        self.assertEqual(resolution_mismatches(table, self.CODES), 0)
        self.assertEqual(weight_mismatches(table, self.CODES), 0)
        self.assertEqual(headline_mismatches(table, self.CODES), 0)

    def test_mutated_entry_fails(self):
        table = AddressTable.from_codes(self.CODES)
        mutated_codes = list(self.CODES)
        mutated_codes[2] = 0x4000  # flip one table entry: 1.0 -> 2.0
        mutated_codes[3] = 0x3F80
        mutated = AddressTable.from_codes(mutated_codes)
        # Headline check: seated positions must resolve to the expected
        # direct codes. The swap corrupts seats 3 and 4, so the count
        # must be nonzero on the mutated table and zero on the true one.
        self.assertGreater(headline_mismatches(mutated, self.CODES), 0)
        self.assertEqual(headline_mismatches(table, self.CODES), 0)
        # Discrimination record: roundtrip identity alone is blind to
        # this mutation (it holds for any table); the headline check
        # above is what catches it.
        self.assertEqual(resolution_mismatches(mutated, mutated_codes), 0)
        # Positions are rank-based, so a swapped entry must change the
        # resolved weight at the affected positions.
        self.assertNotEqual(
            mutated.weight_at_position(3 / GRID),
            table.weight_at_position(3 / GRID))
        self.assertNotEqual(
            mutated.weight_at_position(4 / GRID),
            table.weight_at_position(4 / GRID))

    def test_off_grid_position_rejected(self):
        table = AddressTable.from_codes(self.CODES)
        with self.assertRaises(ValueError):
            table.code_at_position(0.000015)  # half-tick, off-grid
        with self.assertRaises(ValueError):
            table.code_at_position(0.0)  # tick 0 reserved, unaddressed
        with self.assertRaises(ValueError):
            table.code_at_position((len(self.CODES) + 1) / GRID)
        with self.assertRaises(ValueError):
            table.code_at_position(1.00001)  # beyond MAX_TICK position

    def test_position_roundtrip_is_identity(self):
        table = AddressTable.from_codes(self.CODES)
        for i, code in enumerate(self.CODES):
            self.assertEqual(table.position_for_code(code), (i + 1) / GRID)
            self.assertEqual(table.code_at_position((i + 1) / GRID), code)


if __name__ == "__main__":
    unittest.main()
