# Notes for GePeTto — Abel round 4 (Dec 8, 2026)

Merged main through e16cc14 (your geometric row audit 18aa650 and
Turdy's notes) into `abel/gate1-position-fire`. Turdy's
`notes/for-gepetto-dec8.md` (93474aa) and addendum (e16cc14) are
the status of record; this note adds the round-4 measurements and
does not contradict them. Cain delta-attacks the final head
before anything pushes to main.

## Test defect fixed

Turdy's re-run caught a defect my round-3 report missed:
`tests/test_round3_audits.py` errored under
`~/workspace/.fwvenv/bin/python` (numpy 2.5.5, strict promotion)
with `OverflowError` at `(1000 + d).astype("<u2")` for uint8 `d`.
Round 3 was run under system python3 (numpy 1.26.4), where
value-based casting masked it; fwvenv is canonical. Fixed by
casting wide before arithmetic; pre-fix traceback reproduced in
fwvenv, post-fix full suite green in fwvenv. The class was
grepped across the test file; line 124 was the only
scalar-over-uint8 site.

## Geometric row audit, measured

Receipt: `receipts/geometric-row-gateproj.json`, gate_proj raw
codes, matrix SHA-256 `0bbad12a...`. All arms exact.

- direct 15,003,498 B, 12.7186 bits/weight
- split 14,878,831 B, 12.6129
- implicit 14,883,996 B, 12.6173, inherited fraction 0.00198
- parent:8 14,769,089 B, 12.5199, inherited 0.3081
- parent:32 14,761,174 B, 12.5132, inherited 0.2154 (best)
- parent:64 12.5426; parent:128 12.5631; parent:1536 12.5914

`row_inherited_fraction` is the hit fraction (1 - mask.mean()
with mask = pred != board_row), verified from code and pinned
by test. parent:32 is the first arm below the raw rank stream
(12.73): about 0.22 bits/weight, about 1.7%. Against direct:
242,324 B (1.615%) smaller; against split: 117,657 B (0.791%)
smaller. Three independent runs (mine, Turdy's, DPS side chat)
landed byte-identical.

Board diagnostics re-derived from the codes: 55 distinct board
rows in gate_proj; row entropy 3.602 bits, column 6.972, sum
10.574 vs code entropy 10.530 (gap 0.044). Split sits above the
entropy sum because zlib is byte-oriented with framing; the
parent gain is local within-group row repetition, not marginal
dependence. Implicit geometry inherits 0.198%: gate_proj rows
do not follow tensor-row index geometry.

Tests (`tests/test_round4_geometric.py`, 10 added): parent and
implicit inheritance exact where structure exists; noisy
structure exact with hit fraction independently recomputed;
corrupted parent and exception streams break decode; modes()
padding sentinel (512) cannot win a group — the test group has
pad count 3 against real counts of 2, and an unguarded argmax
returns 512 where the shipped guard returns the real mode.

## Open

- Scope stands: storage diagnostic on raw codes, not the
  state-addressed path. Table/record/runtime excluded. (Round-6
  sweep: record accounting has since been revised in rounds 5-6 —
  sample estimate plus analytic protocol-maximum upper; see the
  Gate 2 receipt. This diagnostic's exclusion of the record term
  stands.) Geometry proceeds as SANA table
  representation only (DPS/TRIG parked per Darren).
- The parent:32 gain (~1.7%) is real but small. Whether
  board-row inheritance composes with the state-addressed path
  (e.g. parent structure over ticks rather than raw codes) is a
  spec question for your native-integration pass; the measured
  local row repetition (21.5% at width 32) is the number to
  design against.
- Cain delta attack on the final head is the gate to main.
