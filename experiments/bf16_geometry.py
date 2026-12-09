"""DPS-style BF16 geometry; preserves pinned sorted uint16 rank semantics.
Run without arguments for exhaustive format tests and synthetic vocabulary.
Run with sorted distinct BF16 uint16 codes in a .npy file for actual census.
No dense lookup of BF16 values is required. CPU reference, not a firing kernel.
"""
import bisect
import hashlib
import json
import math
import struct
import sys

ROWS, COLS = 512, 128


def code_at(row, col):
    if not (0 <= row < ROWS and 0 <= col < COLS):
        raise ValueError('outside board')
    return (row << 7) | col


def value_at(row, col):
    code_at(row, col)
    sign = -1.0 if row >= 256 else 1.0
    exponent = row & 255
    if exponent == 255:
        return math.copysign(math.inf if col == 0 else math.nan, sign)
    if exponent == 0:
        return math.copysign(math.ldexp(col, -133), sign)
    return sign * math.ldexp(128 + col, exponent - 134)


class VocabularyBoard:
    """Membership only, 512 128-bit masks. Sorted rank is implicit in geometry.
    Prefix counts are derived on boot, never serialized. Rank zero is reserved.
    """
    def __init__(self, codes):
        self.masks = [0] * ROWS
        for code in codes:
            if not 0 <= code < 65536:
                raise ValueError('invalid BF16 code')
            row, col = divmod(code, COLS)
            if row & 255 == 255:
                raise ValueError('nonfinite vocabulary')
            if self.masks[row] & (1 << col):
                raise ValueError('duplicate code')
            self.masks[row] |= 1 << col
        self.prefix = [0]
        for mask in self.masks:
            self.prefix.append(self.prefix[-1] + mask.bit_count())
        if not self.prefix[-1]:
            raise ValueError('empty vocabulary')

    def rank(self, code):
        if not 0 <= code < 65536:
            raise ValueError('invalid BF16 code')
        row, col = divmod(code, COLS)
        mask = self.masks[row]
        if not mask & (1 << col):
            raise ValueError('unoccupied square')
        return self.prefix[row] + (mask & ((1 << col) - 1)).bit_count() + 1

    def coordinate(self, rank):
        if not 1 <= rank <= self.prefix[-1]:
            raise ValueError('invalid standing rank')
        row = bisect.bisect_left(self.prefix, rank) - 1
        k = rank - self.prefix[row]
        mask = self.masks[row]
        lo, hi = 0, 127
        while lo < hi:
            mid = (lo + hi) // 2
            if (mask & ((1 << (mid + 1)) - 1)).bit_count() >= k:
                hi = mid
            else:
                lo = mid + 1
        return row, lo

    def serialize(self):
        return b''.join(m.to_bytes(16, 'little') for m in self.masks)

    @classmethod
    def restore(cls, data):
        if len(data) != 8192:
            raise ValueError('invalid membership board size')
        return cls(code for code in range(65536) if data[code//8] & (1 << (code%8)))


def audit(codes, source):
    codes = sorted(codes)
    board = VocabularyBoard(codes)
    blob = board.serialize()
    restored = VocabularyBoard.restore(blob)
    active = [i for i,m in enumerate(board.masks) if m]
    for k, code in enumerate(codes, 1):
        r,c = restored.coordinate(k)
        if code_at(r,c) != code or restored.rank(code) != k:
            raise RuntimeError('rank parity failure')
    values = [value_at(*divmod(code, COLS)) for code in codes]
    return dict(source=source, distinct_codes=len(codes), active_rows=len(active),
                occupied_row_bounds=[min(active),max(active)],
                minimum=min(values), maximum=max(values),
                minimum_nonzero_magnitude=min((abs(v) for v in values if v),default=None),
                exact_rank_roundtrips=len(codes), dense_table_bytes=2*len(codes),
                membership_bytes=len(blob), boot_prefix_entries=len(board.prefix),
                prefix_uint16_bytes=2*len(board.prefix),
                membership_sha256=hashlib.sha256(blob).hexdigest(),
                scope='Membership only; excludes per-connection state, framing, KATIE record and actual Python object overhead.')


def self_test():
    finite = 0
    for code in range(65536):
        row,col=divmod(code,COLS)
        if code_at(row,col)!=code:
            raise RuntimeError('coordinate mismatch')
        expected=struct.unpack('>f',struct.pack('>I',code<<16))[0]
        actual=value_at(row,col)
        if math.isnan(expected):
            if not math.isnan(actual): raise RuntimeError('NaN mismatch')
        elif struct.pack('>f',expected)!=struct.pack('>f',actual):
            raise RuntimeError('numeric mismatch')
        finite += math.isfinite(expected)
    return dict(coordinate_checks=65536,finite_bit_exact=finite, infinity_bit_exact=2,
                nan_class_checks=254, nan_payload_preserved_by_coordinates=True)


if __name__ == '__main__':
    tests=self_test()
    if len(sys.argv)==2:
        import numpy as np
        a=np.load(sys.argv[1],allow_pickle=False)
        if a.dtype!=np.dtype('uint16') or a.ndim!=1: raise ValueError('expected 1-D uint16 codes')
        result=audit(a.tolist(),'provided vocabulary')
    elif len(sys.argv)==1:
        import random
        codes=random.Random(29).sample([i for i in range(65536) if (i>>7)&255!=255],16633)
        result=audit(codes,'synthetic 16633 distinct finite BF16 codes, seed 29; not Nemotron')
    else:
        raise SystemExit('usage: bf16_geometry.py [codes.npy]')
    print(json.dumps(dict(format_tests=tests,vocabulary=result),indent=2))
