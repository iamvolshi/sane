"""Packing equivalence harness (committed with the chunked
pack_bits fix per Cain's record note, Dec 9): chunked pack_bits
must be byte-identical to the unchunked reference and round-trip
exactly, across every width 1..64, counts below/at/above chunk
boundaries, counts not divisible by eight, and min/max/midpoint
plus randomized values.

Run: python3 experiments/packing_equivalence.py
Writes receipts/packing-equivalence.json.
"""
import datetime
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sana.packing import pack_bits, unpack_bits


def ref(values, width):
    bits = np.zeros(len(values) * width, dtype=np.uint8)
    for b in range(width):
        bits[b::width] = ((values >> (width - 1 - b)) & 1).astype(np.uint8)
    return np.packbits(bits).tobytes()


def main():
    chunk = 8 * (1 << 17)
    rng = np.random.default_rng(20261209)
    counts = [0, 1, 2, 7, 8, 9, 15, 16, 17, 63, 64, 65, 100, 1000,
              chunk - 9, chunk - 8, chunk - 1, chunk, chunk + 1,
              chunk + 8, chunk + 9, 2 * chunk + 3]
    cases = 0
    fails = []
    for width in range(1, 65):
        maxv = (1 << width) - 1 if width < 64 else 2 ** 64 - 1
        for n in counts:
            if n > 2000 and width not in (1, 7, 8, 15, 16, 17, 31, 32,
                                          33, 63, 64):
                continue
            if n == 0:
                v = np.zeros(0, dtype=np.uint64)
            else:
                v = rng.integers(0, maxv, size=n, dtype=np.uint64) \
                    if width < 64 else rng.integers(
                        0, 2 ** 64, size=n, dtype=np.uint64)
                v[0] = 0
                v[-1] = maxv
                if n >= 3:
                    v[1] = maxv // 2
            a, b = pack_bits(v, width), ref(v, width)
            cases += 1
            if a != b:
                fails.append((width, n, "byte-mismatch"))
            elif n and not (unpack_bits(a, width, n) == v).all():
                fails.append((width, n, "roundtrip"))
    receipt = {
        "what": "chunked pack_bits byte-equivalence vs unchunked "
                "reference + exact unpack round-trip",
        "when_utc": datetime.datetime.now(
            datetime.timezone.utc).isoformat(),
        "chunk_values": chunk,
        "widths_tested": "1..64 (small counts); representative "
                         "widths at chunk-boundary counts",
        "counts": counts,
        "values": "random full-range per width, with min 0, max "
                  "2^width-1, midpoint forced",
        "cases": cases, "failures": fails,
        "verdict": "PASS" if not fails else "FAIL",
        "packing_sha256": hashlib.sha256(
            open("sana/packing.py", "rb").read()).hexdigest(),
        "harness": "experiments/packing_equivalence.py",
    }
    Path("receipts").mkdir(exist_ok=True)
    with open("receipts/packing-equivalence.json", "w") as f:
        json.dump(receipt, f, indent=2)
    print(f"cases={cases} fails={fails[:5]} verdict={receipt['verdict']}")


if __name__ == "__main__":
    main()
