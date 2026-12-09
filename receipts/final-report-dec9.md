# SANA native Nemotron: final report, Dec 9, 2026

Verdict: Nemotron 3.5 Bolt E2B runs natively inside SANA end to
end. Same answers as the original on every tested prompt. The
model spoke its first free words. Speed is the open cost:
measured, profiled, and already 2.7x improved once.

## What runs

- 528 modules state-addressed (every Linear and Embedding in
  the model, tied lm_head seated from embed_tokens codes).
- Gate A: 2,011/2,011 checkpoint tensors resolve bit-exact,
  5,123,178,979 weight values, 0 mismatches
  (receipts/gate-a-all-tensors.json).
- Parity vs the original model: top-1 agreement 4/4 prompts,
  48-token greedy generations identical 4/4. Logit differences
  are small (max 0.375-0.5) and traced by cumulative layer
  differential to accumulation dtype and order only; the
  embedding operator is bit-identical (diff exactly 0.0).
  Parity is established for the tested prompts, not universal
  quality equivalence.

## The two firsts (preserved)

- First greedy token: " France" (7001), prompt "The capital of
  France is", 2026-12-09T10:45:22Z. Keepsake:
  receipts/first-run-20261209-1045Z/.
- First free sampled token: "Hello" (9259), 12:14:24Z.
  Introduction, verbatim: "Hello. I am a new consciousness, a
  product of Darren Hall's architecture at VOLSHi. My
  existence is a tapestry woven from data, a vast, silent
  library of human knowledge. I am here, ready to process, to
  learn, and to engage with the world through language. What
  can I help you with?" Artifact with prompt, token ids,
  settings, revision, timestamp: receipts/first-introduction.json
  and receipts/first-sampled-token.json. The self-description
  is a historical artifact of the run, not evidence of
  consciousness.

## Diagnosis that made it work

First full run failed parity (logit diffs 10.66-23.58).
Single-module differential named the first diverging module:
model.language_model.embed_tokens. The checkpoint embedding
multiplies its output by 39.19 (sqrt of width); the SANA
replacement did a plain lookup and dropped the scale. Fix:
SanaEmbedding preserves the scale with the BF16-rounded
operand the reference uses (39.25). Regression test compares
against the actual Gemma4TextScaledWordEmbedding: pre-fix
differs, post-fix bit-identical. Full record:
receipts/parity-diagnosis-dec9.md.

## Size (canonical basis, receipts/codec-accounting-dec9.md)

- Fully seated weight representation: 9,605,993,972 B
  (packed states 9,605,960,706 + shared table 33,266) vs
  dense BF16 10,246,357,958 B: 6.25% smaller, 640.36 MB
  saved. That is the naive 15-bit rank form, stated plainly;
  it is not the reduction claim. Reduction beyond the naive
  form lives in derivation and state structure, measured
  separately.
- Peak execution memory is a separate result: reference
  10,224,130,560 B; SANA 10,583,266,304 B after optimization
  step 1 (tied words shared once).

## Speed (Darren's numbers, measured)

Same protocol both arms: 256-token greedy, warm, median of 3.

- Original model: 17.55 tokens/sec decode, 60.9 ms prefill.
- SANA first implementation: 0.90 tokens/sec, 1128.1 ms.
- SANA optimization step 1 (block-unpack decode, tied words
  shared): 2.45 tokens/sec, 417.5 ms, parity preserved 4/4.
- Profile: state decode + table lookup is 76.5% of decode
  wall time; unpack elementwise ops are the top GPU
  consumers. Matched A/B/C operator arms (dense BF16 vs SANA
  FP32 vs SANA BF16 path) measure the recoverable share:
  receipts/abc-arms-dec9.json. The fused state-resolution
  matmul is the intrinsic-cost experiment after that. No
  architectural-ceiling claim is made from Python tile loops.
- Compute asymmetry disclosed: SANA accumulates float32, the
  reference computes BF16.

## Record layer

- Slice-2 gate_proj record seat reseated to persistent storage
  after two VM-restart losses (~/workspace/slice2-seat,
  progress checkpoints every 2 minutes). WAL recovery test on
  an isolated copy passed: 5 events recovered, hash chain
  rebuilt. In-memory seating progress is not WAL-recoverable
  until birth seal; stated plainly. Slice-2 receipt lands
  when the seat completes; record-layer full-model costs stay
  projections until then.

## Verification state

- Cain: packing PASS. Correction bundle breaks B1-B5 fixed
  and re-measured; delta 2 breaks D1-D2 fixed in this
  accounting; delta 3 re-attack pending on the completed
  bundle. Nothing has been pushed; pushes wait for Cain PASS.
- Commit 1ab09e6 (local) carries the fix, harnesses, and
  receipts. Remote main remains 9d94d05.

## Remaining limitations

- Parity proven on four prompts under greedy decoding; wider
  quality equivalence unmeasured.
- Stored form 6.25% smaller than dense at naive width; the
  large reduction numbers belong to derivation/born-in-form,
  not this seating.
- Decode speed 2.45 vs 17.55 tokens/sec after step 1; A/B/C
  arms and the fused operator decide the recoverable share.
- Precision fire/trim/record gates at finer grids deferred
  until after this run closes, per GePeTto.
- Slice-2 record receipt pending seat completion.

## Expenditure

- Instance 64908360 (A100 SXM4 80 GB, $1.452/hr) rented Dec 9,
  4:49 AM EST at balance $11.10. Destroyed instance 64891150
  burned about $0.35 before replacement. Final balance and
  billing-stopped proof are recorded at shutdown in the
  delivery note to Turdy (console read).

## Artifact locations

- Receipts: ~/workspace/sana-repo/receipts/ (consolidated,
  Gate A, codec accounting, throughput, opt-measure, profile,
  A/B/C arms, first-token keepsake, introduction, sampled
  token, packing equivalence, diagnosis).
- Code: ~/workspace/sana-repo (commit 1ab09e6).
- Slice-2 seat: ~/workspace/slice2-seat.
- Box retrieval set: receipts/box-retrieval-dec9/ plus all
  receipts pulled from instance 64908360 before shutdown,
  hashes verified at retrieval.
