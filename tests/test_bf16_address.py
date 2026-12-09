"""CPU-only address-resolution tests. Run with ~/workspace/.fwvenv/bin/python -m unittest discover -s tests."""
import math
import unittest

from sana.bf16_address import AddressTable, GRID, bf16_to_float, float_to_bf16_exact


class TestStateAddress(unittest.TestCase):
    def test_known_codes(self):
        self.assertEqual(bf16_to_float(0x3F80), 1.0)
        self.assertEqual(bf16_to_float(0xBF80), -1.0)
        self.assertEqual(bf16_to_float(0x0000), 0.0)
        self.assertEqual(float_to_bf16_exact(1.0), 0x3F80)
        self.assertEqual(float_to_bf16_exact(-1.0), 0xBF80)

    def test_exact_address_and_revisit(self):
        table = AddressTable.from_codes((0xBF80, 0x0000, 0x3F80))
        positions = [table.position_for_code(c) for c in (0xBF80, 0x3F80, 0xBF80)]
        self.assertEqual(positions, [1 / GRID, 3 / GRID, 1 / GRID])
        self.assertEqual([table.weight_at_position(p) for p in positions], [-1.0, 1.0, -1.0])

    def test_table_rejects_alias_and_wrong_tick(self):
        table = AddressTable.from_codes((0x3F80, 0x4000))
        with self.assertRaises(ValueError):
            table.code_at_position(0.0)
        with self.assertRaises(ValueError):
            table.code_at_position(3 / GRID)
        with self.assertRaises(ValueError):
            table.code_at_position(0.000015)
        with self.assertRaises(KeyError):
            table.position_for_code(0xBF80)

    def test_reject_duplicate_and_over_capacity(self):
        with self.assertRaises(ValueError):
            AddressTable.from_codes((0x3F80, 0x3F80))
        with self.assertRaises(ValueError):
            AddressTable.from_codes(list(range(65536)) + [0])

    def test_bitpatterns(self):
        # Address all 16-bit BF16 codes as bits, including signed zero and NaNs.
        table = AddressTable.from_codes(range(65536))
        for idx, code in enumerate(table.codes):
            position = (idx + 1) / GRID
            self.assertEqual(table.code_at_position(position), code)
        self.assertEqual(table.code_at_position(table.position_for_code(0x8000)), 0x8000)
        self.assertTrue(math.isnan(table.weight_at_position(table.position_for_code(0x7FC1))))


if __name__ == "__main__":
    unittest.main()
