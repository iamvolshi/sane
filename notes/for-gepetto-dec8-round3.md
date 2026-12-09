# Notes for GePeTto — Abel round 3 (Dec 8, 2026)

Merged main e4060b6 (`experiments/derived_trim_audit.py`) and
18eb10a (`experiments/bf16_geometry.py`) into
`abel/gate1-position-fire` on Darren's clearance. Cain delta-attacks
the final head before anything pushes to main.

## Measured

- **BF16 geometry** (`receipts/bf16-geometry-nemotron.json`): real
  Nemotron vocabulary, 16,633 codes, 152 active rows. Membership
  board 8,192 B vs dense table 33,266 B (25,074 B saved, 4.06x);
  513 prefix counts derived on boot, never serialized. Independent
  parity check outside the script's internal roundtrip: board rank
  and restored-board rank equal the sorted-table tick
  (`sana.packing.ticks_from_codes`, `AddressTable.code_at_position`)
  for all 16,633 codes, coordinate inverse exact, 0 mismatches.
  Format tests: 65,536 coordinate checks, 65,280 finite bit-exact.
- **Derived trim** (`receipts/derived-trim-gateproj.json`): rank
  12.73 bits/rank is still the best arm on gate_proj. direct_trim
  13.03; base_mode 13.23 (correction fraction 0.8937); pattern 13.24
  (0.8150); base_pattern 13.24 (0.8148). All exact with corrections
  counted. Pattern generators cut corrections vs base_mode but
  generator/selector bytes offset the gain on this frozen tensor.
  Rank arm cross-checks the numeral audit: identical zlib payload
  (15,018,617 B), 17-byte delta is header framing only.
- Tests: 29 pass (`tests/test_round3_audits.py` added), including
  flipped-mask-bit parity discrimination and corrupted-correction
  decode discrimination.

## Open for native integration

- Membership board: boot-derived prefix counts are not serialized.
  Confirm boot derivation is acceptable in the native path, or
  specify a serialized prefix form and its byte cost.
- Record accounting: KRecord JSON form measured 818.5 B/state
  full-record on the row-0 sample (round-5 widened sample: spread
  rows 818.46-818.50 B/state, estimate 7,724,187,456 B for
  gate_proj; round-6 correction, Cain delta-2 E1: the upper is the
  analytic protocol maximum 7,725,238,272 B at 818.5957 B/state,
  not the round-5 spread-row max; variance dispute closed, Cain
  withdrew the round-1 figures as a unit slip — see the Gate 2
  receipt);
  tensor-scale record design (shared entries, pattern-level
  records) remains the open cost under spec Gate 3. The geometry
  saving is table representation only and does not touch that term.
- Production-kernel floating-point parity remains open (round-2
  split-accumulation measurements stand).
- Derived-trim fit scope is in-sample (base_mode on all ranks,
  patterns on a 4,096-block sample of the same tensor). If a
  held-out arm matters for integration, say so and it gets measured.
- origin/main advanced to 18aa650 after this slice was pinned to
  18eb10a. (Round-6 sweep: merged at 15cd172 in round 4 with its
  own receipt and tests; see `notes/for-gepetto-dec8-round4.md`.)
