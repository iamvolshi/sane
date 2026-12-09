import unittest
from sana.trim_handoff import State, MAX_TICK

class HandoffTests(unittest.TestCase):
    def test_down(self):
        s = State(2290, 1)
        self.assertIsNone(s.buffer)
        s = s.step(-1)
        self.assertEqual((s.tick, s.buffer), (2290, 2280))
        s = s.step(-1)
        self.assertEqual(s, State(2280, 9))

    def test_up(self):
        s = State(2280, 8).step(1)
        self.assertEqual((s.tick, s.buffer), (2289, 2290))
        self.assertEqual(s.step(1), State(2290, 0))

    def test_all_positions_and_both_directions(self):
        for k in range(MAX_TICK + 1):
            s = State.from_tick(k)
            self.assertEqual(s.tick, k)
            if k > 0:
                self.assertEqual(s.step(-1).step(1), s)
            if k < MAX_TICK:
                self.assertEqual(s.step(1).step(-1), s)

    def test_grid_edges(self):
        with self.assertRaises(ValueError): State(0, 0).step(-1)
        with self.assertRaises(ValueError): State(100000, 0).step(1)
        self.assertEqual(State(99990, 9).step(1), State(100000, 0))
        self.assertEqual(State(100000, 0).step(-1), State(99990, 9))

    def test_invalid(self):
        for b, t in [(2291,0),(2290,10),(2290,-1),(100000,1),(-10,9)]:
            with self.assertRaises(ValueError): State(b,t)
        for d in (0,2,-2,True):
            with self.assertRaises(ValueError): State(2290,5).step(d)

    def test_reversal_at_boundary(self):
        s = State(2290, 1).step(-1)
        self.assertEqual(s.buffer, 2280)
        self.assertEqual(s.step(1), State(2290, 1))
        self.assertIsNone(s.step(1).buffer)
