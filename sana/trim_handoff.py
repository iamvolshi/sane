"""Reference one-tick buffer handoff for SANA numerical states.

This is a control-state oracle, not a production neural kernel. A requested
unit step determines direction; no automatic movement is inferred from trim.
"""
from dataclasses import dataclass

MAX_TICK = 100_000

@dataclass(frozen=True)
class State:
    base: int
    trim: int

    def __post_init__(self):
        if type(self.base) is not int or type(self.trim) is not int:
            raise TypeError('base and trim must be integers')
        if self.base % 10 or not 0 <= self.trim <= 9 or not 0 <= self.tick <= MAX_TICK:
            raise ValueError('invalid state')

    @property
    def tick(self):
        return self.base + self.trim

    @property
    def position(self):
        return self.tick / MAX_TICK

    @property
    def buffer(self):
        # Both neighbor links are implicit and fixed by base geometry.
        # At the edge digit, a neighbor is ready before the crossing.
        if self.trim == 0 and self.base >= 10:
            return self.base - 10
        if self.trim == 9 and self.base + 10 <= MAX_TICK:
            return self.base + 10
        return None

    @classmethod
    def from_tick(cls, tick):
        if type(tick) is not int or not 0 <= tick <= MAX_TICK:
            raise ValueError('tick outside grid')
        q, r = divmod(tick, 10)
        return cls(10*q, r)

    def step(self, direction):
        if type(direction) is not int or direction not in (-1, 1):
            raise ValueError('unit step required')
        nxt = State.from_tick(self.tick + direction)
        if nxt.base != self.base and self.buffer != nxt.base:
            raise RuntimeError('unprepared handoff')
        return nxt
