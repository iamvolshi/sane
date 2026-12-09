# SANA codec accounting, Nemotron 3.5 Bolt E2B (Dec 9, 2026)

Stored footprint and peak execution memory are separate results.
Generation parity is established for the tested prompts, not
universal quality equivalence. All numbers from receipts named
below; Cain validation pending on the completed bundle.

## Canonical basis: fully seated model (Gate A)

Source: receipts/gate-a-all-tensors.json. Every checkpoint
tensor seated through SANA and decoded back bit-exact:
2,011/2,011 tensors, 5,123,178,979 BF16 weight values,
0 mismatches. All checkpoint tensors are BF16; nothing is
unrepresented on this basis.

- Encoded neuron states (15-bit packed ranks, exact):
  9,605,960,706 B (resident int64 words form: 9,605,966,488 B;
  the 5,782 B difference is per-tensor word padding)
- Shared table, counted once: 33,266 B
  (16,633 distinct values; sha256
  2ca69123f46139c9577f1f103fa59ebfc4bd888f0a302cabda62b603ce7aa7b0)
- Weight representation total: 9,605,993,972 B
- Dense BF16 checkpoint: 10,246,357,958 B
- The fully seated SANA weight representation is 6.25% smaller
  than dense, saving 640,363,986 B (640.36 MB). At 15 bits per
  state against 16 bits per value, that is the expected scale
  of the naive rank form; it is not the reduction claim.
  Reduction beyond the naive form comes from derivation and
  state structure, measured separately (parent:32 full-model
  7,725,567,877 B at 12.06 bits/weight on Cain-reproduced
  evidence; born-in-form untested at this scale).
- This basis covers the weight representation only. The
  complete package (record, identity, provenance) and resident
  execution memory are separate results below.

## Implementation measurement: current execution form

Source: receipts/consolidated-dec9.json. Current execution
seats 528 modules (527 checkpoint Linear/Embedding modules
plus the tied lm_head seated from embed_tokens codes; the
528-vs-527 delta is exactly the tied head).

- Resident packed words, per-seat counting: 10,295,009,280 B
  (double-counts tied embed words, 754,974,720 B, once for the
  embedding seat and once for the lm_head seat).
- Resident packed words, tied counted once: 9,540,034,560 B.
- Dense-retained in current execution: 461 tensors,
  32,558,144 B (norm weights and Linear biases remain dense
  module parameters; listed by name in the consolidated
  receipt). On the Gate A basis these tensors are
  state-addressable and included in the packed states above.
- Execution-form stored total, once-counted: 9,572,625,970 B
  (words + table + dense retained), 6.58% smaller than dense.
- Resident lookup buffers, counted once, shared by reference
  across all modules (runtime representations of the
  canonical BF16 table): float32 66,532 B and BF16 33,266 B
  (Cain delta 4 accounting fix).

## Record / identity / provenance storage

- Birth registry: genesis + allocations + import + birth seal,
  O(100) events. Per-neuron birth rows derive from (kid, state)
  and are not stored.
- Mutation storage: 218 B/event in the WAL (214 B serialized +
  4 B framing, measured Dec 9). Anchor: 288 B as built.
- Slice-2 record receipt (gate_proj seat seconds, WAL bytes,
  mutation rate) pending the persistent seat at
  ~/workspace/slice2-seat (reseated Dec 9 after two VM-restart
  losses; WAL recovery test passed on an isolated copy: 5
  events recovered, heads recomputed from parsed events
  (parse-recovery scope; Ledger.load performs no signature,
  linkage, or sequence verification); in-memory seating progress
  is not WAL-recoverable until birth seal, stated plainly).

## Peak execution memory (separate from stored footprint)

- Reference: 10,224,130,560 B. SANA: 11,786,763,264 B
  (consolidated run; window: reset after swap and diag3 in the
  same process, before SANA parity prompts, read after).
  Earlier corrected run: 10,981,981,184 B (window: reset
  before SANA prompts in a fresh process, read after).
- Reconciliation (Cain C2/D1, corrected): the tied lm_head
  words (754,974,720 B) were resident twice in both SANA runs
  (embedding seat + lm_head seat), so the duplication cancels
  in the inter-run difference and instead explains the
  SANA-vs-reference excess: corrected run 10,981,981,184 −
  10,224,064,000 = 757,917,184 B ≈ 754,974,720 (duplicated
  tied words) + 2,942,464 remainder, unallocated (Cain E5:
  no attribution of the remainder is claimed; the profile
  receipt measures decode time split, not this byte
  remainder, and no GPU time is spent on historical
  accounting). The inter-run delta of
  804,782,080 B (11,786,763,264 − 10,981,981,184) is process
  history and measurement window: the consolidated process
  ran reference captures, diag3 cumulative swaps, and speed
  runs before its peak window, carrying allocator state the
  fresh-process rerun did not. The inter-run remainder
  beyond process history is unallocated (Cain E5); no direct
  allocator measurement is claimed.
- Reference peaks differ by 66,560 B between receipts
  (10,224,130,560 consolidated vs 10,224,064,000 rerun): the
  consolidated process allocated the 66,532 B float32 lookup
  buffer before its reference window; the rerun measured
  reference before seating. 66,560 − 66,532 = 28 B allocator
  rounding.
- Optimization step 1 (receipts/opt-measure-dec9.json, landed
  Dec 9): tied words shared resident once, block-unpack tile
  decode, tile_rows 4096. Peak 10,583,266,304 B (window:
  reset after swap, before parity prompts, read after),
  decode 2.45 tok/s median, prefill 417.5 ms median, parity
  top1/gen 4/4 (logit max diffs 0.5625-0.9375; tile-size
  change shifts GEMM kernel selection, hence rounding).
- Tile workspace is bounded by tile size, not tensor size
  (slice-1 allocation trace: tile-64 peak 1,795,116 B flat
  against rows; native peak 1,795,396 B vs dense
  reconstruction 2,340,423,064 B on gate_proj).

## Throughput (measured, pending Cain validation)

- Reference decode: 17.55 tok/s median; prefill 60.9 ms.
- SANA decode: 0.90 tok/s median; prefill 1128.1 ms.
- Same protocol both arms (256-token greedy, warm, median of
  3). SANA decode measured about 19.5x slower than reference
  in the first implementation: per-token tile decode through
  Python dispatch. Compute asymmetry disclosed: SanaLinear
  accumulates in float32 while the reference linear computes
  in BF16, so the comparison is not compute-matched.
  Optimization step 1 (block unpack + tied sharing, landed in
  receipts/opt-measure-dec9.json): decode 2.45 tok/s, prefill
  417.5 ms, parity preserved 4/4. Recoverable share beyond
  step 1 is measured by the decode profile
  (receipts/profile-decode-dec9.json, landed: decode+lookup
  76.5% of decode wall, unpack ops top GPU consumers) and
  the one-process A/B/C arms (receipts/abc-arms-dec9.json:
  A 14.42, B 2.47, C 2.53 tok/s; C bit-identical logits vs
  A, so precision path is not the gap; fused
  state-resolution matmul is the prioritized follow-on,
  bounded by the 11:15 AM EST change freeze).

## Parity (corrected revision)

- Top-1 agreement 4/4; 48-token greedy generations identical
  4/4. Logit max diffs 0.375-0.5, mean diffs 0.045-0.083.
- Diag3: embeddings-only step diff exactly 0.0 (BF16-rounded
  scale makes the embedding operator bit-identical); residual
  diffs enter through Linear accumulation dtype and order
  (SANA accumulates float32, reference BF16; tile order also
  differs), max 0.90625 across all 35 cumulative steps, no
  diverging layer.
- Gate A: every BF16 tensor resolves bit-exact
  (receipts/gate-a-all-tensors.json).

## Limitations

- Parity established for four tested prompts under greedy
  decoding; not universal quality equivalence.
- Naive stored form is 6.25% smaller than dense on the
  canonical basis; no 99%-class claim attaches to this
  seating.
- Decode throughput: first implementation measured 19.5x
  slower than reference (0.90 vs 17.55 tok/s, consolidated
  protocol). Optimization step 1 measured 2.45 tok/s in its
  own process; the claimable ratio comes only from the
  one-process A/B/C re-measure (receipts/abc-arms-dec9.json,
  Cain E3). Float32-vs-BF16 accumulation asymmetry disclosed
  above; recoverable share under measurement.
- Slice-2 record receipt pending; record-layer full-model
  costs remain projections until it lands.
- The model's introduction text is a historical artifact of
  the run, not evidence of consciousness.
