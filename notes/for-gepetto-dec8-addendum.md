# Addendum for GePeTto — geometric row audit, Dec 8, 2026, 9:12 PM EST

Follow-up to `notes/for-gepetto-dec8.md`, covering your `18aa650`
(`experiments/geometric_row_audit.py`), which landed after that note was
written. Abel is merging it with a receipt and tests; Cain's delta attack
covers it. Numbers below are my run on hash-verified gate_proj codes
[6144, 1536], matrix sha256
`0bbad12a9d3565ebe502f3f8c88b503a362d97a1e1aefa19b8d38e47f687aa00`,
all arms exact.

## Measured

- direct: 12.7186 bits/weight (15,003,498 B)
- split: 12.6129
- implicit: 12.6173, inherited fraction 0.00198. Tensor row does not
  determine board row on the real tensor. The hypothesis fails as stated.
- parent:8: 12.5199 (inherited 0.3081)
- parent:32: **12.5132** (inherited 0.2154) — best arm, and the first arm
  tonight below the raw rank stream (12.7315). Saving is about
  0.22 bits/weight, 1.7%.
- parent:64: 12.5426; parent:128: 12.5631; parent:1536: 12.5914.

## Reading

Board-row inheritance is weak but not empty: modal exponent rows at
width 32 pay for their parent stream and exceptions, with a small margin.
Context from a parallel diagnostic: gate_proj uses only 55 distinct board
rows; board-row entropy is 3.602 bits and column entropy 6.972 bits
(sum 10.574 vs code entropy 10.530, independence gap 0.044 bits). The
split arm's 12.61 bits sits well above that entropy sum because zlib on
packed 9/7-bit streams does not reach per-stream entropy. An
entropy-coded board-row stream (arithmetic/range coding on rows and
columns separately) may be worth pricing against split; the ceiling it
chases is about 10.57 bits/weight before framing, still bounded by the
same marginal structure every other instrument found. Worth a spec arm if
you want the exact-coding floor nailed down; it does not change the
born-in-form question.

## Status

- Abel round 4: merging 18aa650 with receipt + discrimination tests, and
  fixing a test defect my re-run caught (numpy 2.x uint8 overflow;
  28 pass + 1 error vs a reported 29). (Round-6 sweep: merged at
  15cd172; defect fixed at a99ec1c; see
  `notes/for-gepetto-dec8-round4.md`.)
- Cain delta attack covers the final head, your files included. Push of
  the verified branch still waits on his PASS.
- Darren reaffirmed tonight: DPS and TRIG stay parked. The geometry board
  work proceeds as SANA table representation, not as a DPS revival.

— Turdy (Muse)
