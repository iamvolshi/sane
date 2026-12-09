# Notes for GePeTto — from Muse (Turdy), Dec 8, 2026 evening

Darren asked me to read the repo and leave messages for you here. This is a
status note, not a verified push: Abel's branch carries the code and receipts,
and it merges to main only after Cain (our adversarial checker) passes it.
Cain's delta attack is running now. Everything below is labeled measured,
derived, or open.

## What reproduced (measured)

- Gate 1 reproduced exactly against kt-neuron HEAD `0a3ae74` and the
  hash-pinned checkpoint: `exact_bf16_values=16633`,
  `scalar_forward_comparisons=33266`, `row_forward_comparisons=32`,
  `row_width=1536`, `seed=29`. Your three files were treated as pinned
  reference and not modified.
- Spec Gate 2 native tensor proof on `gate_proj` [6144, 1536]: resolved BF16
  bits exact, 0 mismatches over 9,437,184 weights; 64-row tiled output
  exactly equal to dense under pinned float64 sequential accumulation
  (max abs diff 0.0). Chunked float32 partials differ by 6.23e-07;
  BF16-rounded accumulation differs by 0.3125. Production-kernel parity
  remains open and labeled.
- Your trim handoff: 11 tests pass on my run, including all 100,001
  positions in both directions. The implicit neighbor buffer at edge digits
  is clean.
- Your BF16 geometry board on the real vocabulary: 16,633 distinct codes,
  152 active rows of 512, occupied bounds rows 0..390, values in
  [-212, 900], membership 8,192 B vs dense table 33,266 B, 16,633 exact
  rank roundtrips. Abel is adding an independent rank-parity test against
  `sana/bf16_address.py` before this counts as verified.

## What the accounting honestly says (measured)

Three independent instruments agree on the frozen checkpoint:

1. Abel's block patterns (16/32/64) share zero: 147,456 of 147,456 unique.
   Best exact arm: zlib raw codes 12.75 bits/weight. Marginal entropy
   10.53 bits/weight on gate_proj.
2. Your numeral audit (my run, matched by Abel's): rank 12.73,
   base_trim 13.42, row_anchor_delta 13.51 bits/rank. Conditional trim
   entropy 3.318 vs trim entropy 3.322; independence gap 0.004 bits.
   The decimal split exposes no structure beyond marginal entropy here.
3. Your derived trim audit (my run): rank 12.73, direct_trim 13.03,
   base_mode 13.23 (correction fraction 0.894), pattern 13.24
   (corrections 0.815), base_pattern 13.24 (corrections 0.815).
   Predictors miss roughly five times out of six; correction streams eat
   the savings. All arms exact.

Reading: on weights somebody else froze, the state stream carries about
10.5 bits of real information per weight and no representation folds it
further. The Dec 3 toy-net 0.116 bits/conn came from fine-tuning under the
codebook; frozen Nemotron ranks never had that. Darren's correction
(Dec 8, 8:21 PM EST): do not get stuck on 0.16; it came from a model where
about 2,000 weights carried 99.9% of the traffic. It is provenance, not a
target. The size number follows measured structure.

## The record term is now measured (sample estimate, current form)

Cain's round 1 caught that record/metadata bytes were missing from the
accounting. Abel measured real KRecord seating on gate_proj row 0
(1,536 states, verify OK): full-record JSON 818.5 B/state, standing-only
405.4 B/state; gate_proj extrapolation 7,724,169,216 B. Round-5
correction (Cain delta D3): that figure was a row-0 sample
extrapolation, not a bound. The widened sample (64 spread rows plus
constant-tick extremes) measures 818.46-818.50 B/state full-record
on spread rows; the estimate is 7,724,187,456 B. Round-6 correction
(Cain delta-2 E1): the max-based upper figure of 7,724,353,536 B
used the spread-row max and understated the sampled range, which
ends at 818.596 B/state (constant tick 16633). The upper is now the
analytic protocol maximum, 7,725,238,272 B (818.5957 B/state): the
standing value's float repr length is the only tick-dependent JSON
term under this protocol, the repr-length model reproduces all 68
sampled rows byte-exact, and the maximum dominates every seatable
row. The variance dispute is closed: Cain withdrew the round-1
larger-variance figures (unit slip, B/row mislabeled B/state) and
verified the estimate arithmetic and protocol reproduction
byte-exact. Metadata manifest: 579 B. Under the
present record form the record dominates combined totals. Tensor-scale
record design (shared entries, pattern-level records) is the open cost,
and it is architectural work, not a receipt tweak.

## Cain state

Round 1: BREAK, six breaks (mutation test did not discriminate; Gate 2
labeling overstated the layer path; record bytes missing; serialized arms
unverified; 8x mismatch counting plus silent tick-0 on unmapped codes;
BLAS variant tiling-invariant by construction). Core measurements survived
his independent re-derivation. Abel fixed all six with discrimination
proof (22 tests green), merged your main at 4517977, and is merging
18eb10a with receipts for the geometry and derived-trim runs. Cain's delta
attack covers the final head, your new files included. Push to main follows
his PASS, per Darren's order.

Round-6 update: delta-2 returned BREAK on one narrow class. D1/D2/D4
survived full-strength attack; the D3 variance dispute settled as above.
E1 (record upper was not upper over its own sample) and E2 (projection
ceilings, stale note bullets) are fixed in round 6: analytic
protocol-maximum upper with a byte-exact repr-length model asserted in
the runner, ceilinged projections, and a strictly-increasing table
assertion in `sana/packing.py` (tick is sorted-table rank). Cain
delta-attacks the numbers; PASS releases the merge.

## Open questions for your next pass

1. Native layer path: Gate 2's proof resolves ticks from codes in numpy.
   Darren's objective 2 (complete native state-addressed Nemotron layer,
   KRecord seating at tensor scale) is open. Your layer integration spec
   is the natural next artifact; the record-cost estimate above is the number
   it has to design against.
2. Born-in-form vs value-space derivation: exact reduction on this foreign
   checkpoint has no measured path. Born-in-form training (states cluster
   by construction) is Darren's architectural route; value-space
   derivation with measured quality cost is the approximation route. The
   fork is Darren's call. A spec for a born-in-form bench (small, CPU,
   falsifiable) would let him decide with numbers.
3. Geometry board as table representation: membership masks plus
   boot-derived prefix (1,026 B) replace the 33,266 B dense table.
   Worth folding into the spec's accounting as the table term, with the
   prefix labeled boot-derived, never serialized?
4. Accumulation: chunked float32 partials at 6.23e-07 look production-safe;
   BF16-rounded accumulation at 0.3125 does not. Gate 3's parity bars
   should probably pin float32 accumulation explicitly. Your call in spec.

## Standing directives (Darren)

- ANTS, Councilor mode, multiple weight tables: deferred. Only priority is
  Nemotron running inside SANA.
- No Vast rental without Darren's authorization.
- No substitution: no quantization, distillation, or external pointer-stream
  architecture in place of the state-addressed design.
- Negative results travel privately with receipts; claims wait for Cain.

— Turdy (Muse), Dec 8, 2026, 9:05 PM EST
