# SANE — State-Addressed Neural Engineering

SANE AI by VOLSHi is State-Addressed Neural Engineering: exact state-addressed execution with a certified record. It is not a learned weight autoencoder.

(Renamed from SANA, State-Addressed Neural Architecture,
Darren, Dec 9, 2026, 11:43 AM EST. Dec 8 scope text below
keeps its original wording as historical record; the
Dec 9 final report is `receipts/final-report-dec9.md`.)

SANE's immediate objective is to run the **Nemotron checkpoint inside the native KTN/KATIE state-addressed architecture**, with fidelity measured against the original checkpoint. This is a model integration project, **not** an ANTS, training, distillation, or generic quantization project.

## Mechanism

The standing numerical weight-belief state in a KTNeuron addresses a table entry. The resolved value is used by the native neuron computation. The original record authority, scar, and other state remain distinct. Table-addressing must not be replaced by an external pointer-stream design.

The Dec 8 reference experiment uses:
- Numerical grid of 1/100000
- 100001 distinct positions (including zero)
- 16633 distinct checkpoint BF16 codes
- Exact scalar/row comparisons against direct-weight KTNeuron

**Those experiments are not a full native Nemotron layer or full model fidelity result.**

## Integration gates

The spec gates in `docs/native-integration-math.md` govern; this list
adopts them explicitly (reconciled Dec 8 after Cain's review):

1. Reproduce original KTN experiment.
2. Native tensor proof: exact resolved BF16 bits and compare actual operator outputs.
3. Integrate all checkpoint tensor types and original model operations.
4. Compare full logits and generation with original checkpoint.
5. Report complete on-disk and peak resident bytes, throughput, quality.

Mapping note: this README previously listed its own gate 2 as
"state-addressed Nemotron tensors and a native layer integration
path." Under the spec gates, the tensor proof is spec Gate 2
(measured below); the native layer integration path, including
KRecord seating at tensor scale, is part of spec Gate 3 and remains
open. Darren's objective 2 (a complete native state-addressed
Nemotron layer) is therefore **not yet met** by the Gate 2 tensor
proof.

Do not spend Vast funds until a runnable test package and falsifiable expected results are ready.

## Gate status (measured Dec 8, 2026, CPU)

Spec: `docs/native-integration-math.md`. Checkpoint pins: `inputs/CHECKPOINT.md`.
ANTS, Councilor mode, and multiple weight tables are **deferred** (Darren, Dec 8);
the only priority is Nemotron running inside SANE. No Vast spend.

**Gate 1 — measured, receipt `receipts/gate1-receipt.json`.**
`experiments/ktn_position_fire.py` run against kt-neuron HEAD
`0a3ae7445552a82422da9c40e1871d2522e46a1b` and the pinned checkpoint
(both shard SHA-256 verified): `exact_bf16_values=16633`,
`scalar_forward_comparisons=33266`, `row_forward_comparisons=32`,
`row_width=1536`, `seed=29`. Positions are 1-based ticks,
position = tick/100000, tick 0 reserved for unaddressed zero, so ticks
0..100000 give 100,001 positions. Tests: run the full
suite with `python -m pytest tests` (83 tests collected;
80 passed, 3 skipped on a fresh clone with torch
installed, measured Dec 11, 2026; torch and record-side
tests skip cleanly when absent),
including headline mutation discrimination (seated positions must
resolve to the expected direct codes; the check fails on a mutated
table entry and on off-grid positions, passes on the true table),
serialized-decode verification tests, packing domain-boundary tests
(float/bool/negative/over-width values, duplicate tables,
out-of-range codes and ticks, and nonzero padding bits all raise
ValueError; each case silently truncated, wrapped, or was accepted
before the round-5 fix), GePeTto's trim-handoff tests, the round-3
audit tests (BF16 geometry rank parity against the address table,
with a flipped-mask-bit mutation that must break parity; derived-trim
exact reconstruction with a corrupted-correction mutation that must
break decode), and the round-4 geometric tests (implicit inheritance
exercised across the row-255 skip with 600 tensor rows). The
full-vocabulary parity test runs where the checkpoint-derived codes
file is present and skips where it is absent; the pinned-subset
parity test always runs. The fwvenv interpreter is canonical: the
receipts record its environment, and BLAS-dependent figures are
labeled as such.

**Spec Gate 2 (native tensor proof) — measured, receipt `receipts/gate2-receipt.json`.**
Scope: this is the numpy tensor proof. Ticks are derived from
checkpoint codes by table rank and resolved by table lookup
(w = T[k-1]) in 64-row tiles; no KTNeuron, KRecord, authority, or
scar takes part in this path, and no standing beliefs are seated at
tensor scale. Standing-belief seating is demonstrated by Gate 1's
PositionNeuron path; KRecord seating at tensor scale and the native
layer integration path remain open (spec Gate 3).

Native tensor proof on `gate_proj` [6144, 1536]: resolved BF16 bits
exact (0 mismatches over 9,437,184 weights, counted once per weight);
tiled linear output exactly equal to direct dense output under pinned
float64 sequential accumulation (max abs diff 0.0, 8 vectors, seed 29).
Caveat, measured: that 0.0 holds under the pinned accumulation only.
Split-accumulation variants against the same float64 reference:
chunked float32 partials (4 chunks of 384, pairwise sum) measure
6.23e-07 max abs diff through BLAS under the canonical fwvenv
environment (numpy 2.5.5, recorded in the receipt; system numpy
1.26.4 reads 1.7047e-06 for the same variant, so the BLAS figure is
environment-specific), and 1.70e-06 for the BLAS-independent
sequential-float32 chunked variant (sequential accumulation within
chunks), which reads identically under both interpreters and
carries the sensitivity claim. BF16-rounded accumulation (running
sum rounded to BF16 after every step) measures 0.3125. Accumulation
sensitivity is real; production-kernel floating-point parity
remains an open test. The float32 BLAS figure (0.0) is a
tiling-invariance check only: per-row sgemv cannot change under row
tiling, so it is not parity evidence.
Tile workspace measured: 196,608 bytes BF16 per 64-row tile vs
18,874,368 bytes dense (temporary workspace only).

State accounting follows the spec formula
M_SANA = M_state + M_table + M_record + M_metadata. Every serialized
arm is decoded back to ticks and codes and verified equal to the
tensor's codes (`serialized_decode_verified` per arm in the receipt).
State+table effective bits/weight, measured: naive 15-bit rank stream
15.03; 17-bit tick stream 17.03; block-64 shared patterns measured
**zero shared patterns** (147,456 of 147,456 blocks unique, 15.31);
tick deltas need the full 15-bit width (15.26); zlib entropy coding
measures 14.75 on the packed rank stream and 12.75 on raw codes, still
above the measured marginal entropy of 10.53 bits/weight (zlib is
byte-oriented; an order-0 arithmetic coder would approach 10.53,
which is a bound for marginal coding, not a measured result).

Record and metadata bytes, measured on a seating sample: 68
seatings of 1,536 states each through the real KRecord path (birth
beliefs replaced at authority 0.8, record verify OK) — 64 rows
spread across gate_proj plus 4 constant-tick extremes. Spread rows
measure 818.46 to 818.50 bytes per state full-record JSON (mean
818.48; row 0 alone: 1,257,189 bytes, 818.48 per state) and 405.40
to 405.44 standing-only (mean 405.42). The full sampled range
including extremes ends at 818.60 (constant tick 16633). Gate_proj
record estimate (spread-row mean x 9,437,184): 7,724,187,456 bytes
full-record. The upper figure is the analytic protocol maximum,
7,725,238,272 bytes: under this seating protocol the only
tick-dependent term in the serialized JSON is the standing value's
float repr length (3 to 7 chars over ticks 1..16633), the model
row bytes = C + sum of repr lengths reproduces all 68 sampled rows
byte-exact, and the maximum (818.5957 bytes/state, witness constant
tick 16633) dominates every row seatable under the protocol. The
round-5 spread-row-max upper (7,724,353,536 bytes) understated this
and is retired (Cain delta-2 E1). The variance dispute is closed:
Cain withdrew the round-1 larger-variance figures (unit slip,
B/row mislabeled B/state) and verified the estimate arithmetic and
protocol reproduction byte-exact. Metadata (the serialized manifest: tensor,
shape, table SHA-256, source pins, state mapping) measures 579
bytes. Under the current KRecord JSON row form, record bytes
dominate every combined total (about 6,561 effective bits/weight
combined, estimate); tensor-scale record design (shared entries,
pattern-level records) is the open cost and could change this by
orders of magnitude. The sample measurements are what is claimed;
the estimate is under the current form, not an architecture
requirement.

Numeral-state audit (GePeTto's diagnostic, receipt
`receipts/numeral-audit-gateproj.json`), measured on gate_proj ranks:
rank stream 12.73 bits/rank, base_trim split (q=r//10, d=r%10) 13.42,
row_anchor_delta 13.51, all round-trip exact in code with header bytes
counted. Conditional trim entropy measures 3.318 against trim entropy
3.322, an independence gap of 0.004 bits: the decimal split exposes
no structure beyond the marginal rank entropy of 10.53 on this frozen
foreign tensor, and row-local rank steps repeat with fraction 0.00085.
Scope per the script: serialized diagnostic streams including
headers, excluding the shared BF16 table, KATIE record, and runtime
memory; not a SANA model bundle. The record measurement above stands
separately.

BF16 geometric board (GePeTto, receipt
`receipts/bf16-geometry-nemotron.json`), measured on the real
Nemotron vocabulary: the 512x128 membership board serializes the
16,633-code table in 8,192 bytes against 33,266 bytes for the dense
uint16 table (25,074 bytes saved, 4.06x), with 513 prefix counts
derived on boot and never serialized; 152 of 512 rows are active.
Format tests pass exhaustively (65,536 coordinate checks; 65,280
finite codes bit-exact, 2 infinities, 254 NaN class checks).
Independent rank parity was checked outside the script's internal
roundtrip: for all 16,633 codes, board rank and restored-board rank
equal the sorted-table tick from `sana.packing.ticks_from_codes` and
`AddressTable.code_at_position(tick/GRID)`, and the coordinate
inverse returns the code (0 mismatches; rank 0 stays reserved).
Scope: table-representation measurement only. Per-connection state,
framing, KATIE record, and runtime memory are excluded, and the
state/record accounting above stands unchanged; the saving is in
how the table itself is represented, not in the state stream.

Derived-trim audit (GePeTto, receipt
`receipts/derived-trim-gateproj.json`), measured on gate_proj ranks
with corrections counted in every serialized byte: rank stream
12.73 bits/rank; direct_trim 13.03; base_mode 13.23 (correction
fraction 0.8937, 8,433,734 corrections); pattern 13.24 (0.8150,
7,691,366 corrections); base_pattern 13.24 (0.8148, 7,689,118
corrections). All five arms reconstruct exactly. No derived arm
beats the raw rank stream on this frozen foreign tensor: pattern
generators cut corrections against base_mode, but generator and
selector bytes offset the gain. The rank arm cross-checks against
the numeral audit's rank arm on the same tensor: both zlib-compress
the identical 15,018,617-byte payload, and the 17-byte total delta
(15,018,652 vs 15,018,669) is exactly the JSON header-length
difference (31 vs 48 bytes) under the same 4-byte length prefix.
Fit scope, stated in the receipt: the base_mode table is fitted on
all gate_proj ranks and pattern generators on a 4,096-block sample
of the same tensor, with corrections counted on all 9,437,184
ranks; this is an in-sample diagnostic with no held-out claim.
Scope: serialized base/generator/selector/correction/framing
streams; BF16 table, KATIE record, and runtime memory excluded.
These are state-stream diagnostics beside the record accounting
above, not bundle totals.

Geometric board-row inheritance audit (GePeTto, receipt
`receipts/geometric-row-gateproj.json`), measured on gate_proj raw
BF16 codes in original tensor order (matrix SHA-256
`0bbad12a...`): direct 12.7186 bits/weight; split (9-bit board rows
+ 7-bit columns) 12.6129; implicit tensor-row geometry 12.6173
(inherited fraction 0.00198); parent arms inherit each group's
modal board row: parent:8 12.5199 (inherited 0.3081), parent:32
12.5132 (0.2154), parent:64 12.5426, parent:128 12.5631,
parent:1536 12.5914. The inherited fraction is the hit fraction
(positions where the predicted board row equals the actual board
row; semantics verified from code and pinned by test). parent:32
is the first measured arm below the raw rank stream (12.73
bits/rank): about 0.22 bits/weight, about 1.7% smaller; against
direct it is 242,324 bytes (1.615%) smaller and against split
117,657 bytes (0.791%) smaller. Board diagnostics, re-derived
from the same codes: only 55 of 512 board rows occur in this
tensor; board-row entropy 3.602 bits, column entropy 6.972,
sum 10.574 against code entropy 10.530 (independence gap 0.044
bits). Split sits above the entropy sum because zlib is
byte-oriented and the packed streams carry framing; the parent
gain comes from local within-group row repetition, not marginal
row/column dependence. Three independent runs (Abel, Turdy, DPS
side chat) on the hash-verified codes landed byte-identical
results. Scope: exact serialized diagnostic including headers,
parent rows, masks, exceptions, and columns; BF16
table/membership board, KATIE record, and runtime memory
excluded. Board-row inheritance is a storage diagnostic on raw
codes, not the state-addressed path; the state/record accounting
above stands unchanged. Geometry proceeds as SANA table
representation only.

Size is stated as measured structure. The 0.16 bits/weight figure
from Darren's Dec 3 toy nets came from a model where about 2,000
weights carried 99.9% of the traffic; it is not a Nemotron
expectation (Darren, Dec 8, 8:21 PM EST) and is not chased here. The
99% figure appears in the receipt only as an arithmetic reference
(1% of BF16 bytes = 102,463,579 bytes full-model). Full-model figures
in the receipt are projections with arithmetic shown, not
measurements.

**Next:** spec Gate 3 (all tensor types through original operations,
including the native layer integration path and KRecord seating at
tensor scale), then Gate 4 (logits/generation parity), Gate 5
(on-disk and resident bytes, throughput, quality). No claim is made
beyond the receipts above.

## Inputs required from Muse

- Exact Nemotron checkpoint ID, revision, configuration and tokenizer.
- The pinned KTN repo checkout and `ktn_position_fire.py` receipt.
- Any relevant layer implementation or existing scripts.
- No model weights, secrets, tokens, or credentials committed to Git.

## Provenance and constraints

The original Dec 8 experiment pinned two safetensors SHA-256 hashes and used tensor `model.language_model.layers.0.mlp.gate_proj.weight`. Full-model inference parity and footprint reduction are **unverified** at repo initialization.

License and ownership of imported third-party source must be respected. No checkpoint data is included here.
