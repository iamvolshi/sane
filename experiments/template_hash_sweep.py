"""Exhaustive byte-identity sweep: template hash vs canonical
json.dumps hash (GePeTto, Dec 9 2:54 AM). Acceptance is exact
canonical bytes (hash equality), not matching numerical values.

Coverage: all 100,001 tick values; all authority milli 0..1000;
KID variations (base64url alphabet incl -_); field names (w0,
w1535, b, injury fields); source strings with escaping (quotes,
backslash, unicode, control chars); seq/k_start edges; prev_seal
empty and set. Also benchmarks both paths.

Run: ~/workspace/.fwvenv/bin/python experiments/template_hash_sweep.py > receipts/template-hash-sweep.json
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sana.record_layer import _row_hash, _row_hash_fast

fails = []
checked = 0

def check(seq, kid, field, value, authority, source, k_start, prev_hash, prev_seal):
    global checked
    checked += 1
    a = _row_hash(seq, kid, field, value, authority, source, k_start,
                  prev_hash, prev_seal)
    b = _row_hash_fast(seq, kid, field, value, authority, source,
                       k_start, prev_hash, prev_seal)
    if a != b:
        fails.append({"seq": seq, "kid": kid, "field": field,
                      "value": value, "authority": authority,
                      "source": source, "k_start": k_start,
                      "prev_seal": prev_seal})

KID = "AbC-123_xYz"
PH = "ab" * 32
# 1. All 100,001 tick values.
for tick in range(100001):
    check(7, KID, "w42", tick / 100000, 0.5, "birth", 7, PH, "")
# 2. All authority milli values.
for milli in range(1001):
    check(3, KID, "w0", 0.12345, milli / 1000, "birth", 3, PH, "")
# 3. KID variations.
for kid in ("A" * 32, "-" * 32, "_" * 32, "aB3-_xY9" * 4, "0" * 32):
    check(0, kid, "w0", 0.0, 0.5, "birth", 0, "GENESIS", "")
# 4. Field names.
for field in ("w0", "w1", "w1535", "w99999", "b", "injury_pressure",
              "injury_scar", "injury_deficit"):
    check(5, KID, field, 0.5, 0.5, "birth", 5, PH, "cd" * 32)
# 5. Source escaping.
for source in ("birth", 'a"b', "a\\b", "café", "tab\there",
               "line\nbreak", "", "emoji\U0001f600", "ctrl\x01\x1f",
               "x" * 256):
    check(9, KID, "w7", 0.25, 0.7, source, 9, PH, "")
# 6. seq/k_start edges + prev_seal set.
for seq, k in ((0, 0), (1, 1), (2**31, 2**31), (2**53, 2**53)):
    check(seq, KID, "w0", 1.0, 1.0, "birth", k, PH, "ef" * 32)
# 7. Numeric representation edges.
for v in (0.0, -0.0, 1e-6, 1e-7, 5e-324, 1.7976931348623157e308,
          0.30000000000000004, 2.5, -1.5, 100000.0):
    check(1, KID, "w0", v, 0.5, "birth", 1, PH, "")

# Benchmark.
N = 20000
t0 = time.perf_counter()
for i in range(N):
    _row_hash(i, KID, "w42", 0.12345, 0.5, "birth", i, PH, "")
t_json = time.perf_counter() - t0
t0 = time.perf_counter()
for i in range(N):
    _row_hash_fast(i, KID, "w42", 0.12345, 0.5, "birth", i, PH, "")
t_fast = time.perf_counter() - t0

receipt = {
    "what": "template-hash byte-identity sweep vs canonical json.dumps hash",
    "checked": checked,
    "failures": len(fails),
    "failure_samples": fails[:5],
    "pass": not fails,
    "benchmark": {
        "canonical_us_per_row": t_json / N * 1e6,
        "template_us_per_row": t_fast / N * 1e6,
        "speedup": t_json / t_fast,
        "note": "VM timings under throttling; ratio is the signal.",
    },
}
print(json.dumps(receipt, indent=2))
sys.exit(0 if not fails else 1)
