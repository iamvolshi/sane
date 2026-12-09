# SANA native Nemotron: final report, Dec 9, 2026

Verdict: Nemotron 3.5 Bolt E2B runs natively inside SANA end to
end. Same answers as the original on every tested prompt. The
model spoke its first free words. Speed is the open cost:
measured on matched arms, profiled, with the fused operator
and boot-preload mode as the two speed paths.

## What runs

- 528 modules state-addressed (every Linear and Embedding in
  the model, tied lm_head seated from embed_tokens codes).
- Gate A: 2,011/2,011 checkpoint tensors resolve bit-exact,
  5,123,178,979 weight values, 0 mismatches
  (receipts/gate-a-all-tensors.json).
- Parity vs the original model: top-1 agreement 4/4 prompts,
  48-token greedy generations identical 4/4. On the
  reference-equivalent BF16 path, logits are bit-identical to
  the reference (diff exactly 0.0, receipts/abc-arms-dec9.json).
  On the float32 path, small diffs (max 0.375-0.5) trace by
  cumulative layer differential to accumulation dtype and
  order; the embedding operator is bit-identical (diff 0.0).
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
  separately (parent:32 12.0637 bits/weight,
  receipts/parent32-accounting-dec9.json, resident-bound
  failure recorded separately there).
- Peak execution memory is a separate axis from stored size.
  Reference 10,225,066,496 B; SANA BF16 tile path
  10,587,064,832 B (both A/B/C process, same windows).
  Boot-preload mode keeps
  stored size and pays dense-sized resident memory, labeled
  as its own axis in receipts/preload-measure-dec9.json.

## Speed (matched arms, one process, receipts/abc-arms-dec9.json)

Same protocol: 256-token greedy, warm, median of 3, eager
attention in all arms.

- A, original model dense BF16: 14.42 tokens/sec decode,
  70.2 ms prefill.
- B, SANA float32 path: 2.47 tokens/sec, 414.8 ms.
- C, SANA reference-equivalent BF16 path (now the default):
  2.53 tokens/sec, 401.6 ms, logits bit-identical to A.
- C proves the precision path is not the gap; profile shows
  state decode + table lookup at 76.5% of decode wall
  (receipts/profile-decode-dec9.json). Attention disclosure:
  the consolidated run measured the reference at 17.55
  tokens/sec under default sdpa attention; eager measures
  14.42 (ratio 0.8213). Ratios inside the A/B/C receipt are
  same-process and claimable.
- Fused Triton state-resolution matmul (resident-small path):
  receipts/fused-measure-dec9.json (pending). Target 75% of matched
  reference = 10.81 tokens/sec (0.75 x 14.416).
- Boot-preload mode (Darren's ruling), measured
  (receipts/preload-measure-dec9.json): boot resolve 311.6 s
  for 528 modules; decode 15.53 tokens/sec vs matched A 15.51
  in the same process (ratio 1.0013, dense-class decode);
  logits bit-identical to A on all four prompts (diff 0.0),
  generations 4/4; peak 10,224,164,352 B after releasing the
  resolve-time second copies (first measurement held them and
  peaked at 20,408,163,328 B; steady-state resident is the
  dense-sized 10.22 GB figure, a separate axis from stored
  size).

## Record layer

- Slice-2 gate_proj record seat: stopped per GePeTto Dec 9
  9:02 (three VM-restart losses; resume only after genuine
  incremental recovery). WAL parse-recovery test passed on an
  isolated copy (5 events recovered, heads recomputed;
  signature/linkage/sequence verification not performed by
  Ledger.load and not claimed). In-memory seating progress is
  not WAL-recoverable until birth seal; stated plainly.
  Record-layer full-model costs stay projections until a
  recovered seat lands.

## Verification state

- Cain: packing PASS. Deltas 1-4 breaks fixed and
  re-measured (B1-B5, C1-C4, D1-D2, E1-E6, delta-4 items);
  delta 5 re-attack pending. Nothing has been pushed; pushes
  wait for Cain PASS.
- Commits carry fix, harnesses, receipts (local; remote main
  remains 9d94d05 until PASS).

## Remaining limitations

- Parity proven on four prompts under greedy decoding; wider
  quality equivalence unmeasured.
- Stored form 6.25% smaller than dense at naive width; the
  large reduction numbers belong to derivation/born-in-form,
  not this seating.
- Resident-small decode speed 2.53 vs 14.42 tokens/sec on
  matched arms; fused operator and boot-preload are the two
  measured speed paths, neither conflated with stored size.
- Precision fire/trim/record gates at finer grids deferred
  until after this run closes, per GePeTto.
- Slice-2 record receipt pending incremental-recovery seat.

## Expenditure (console reads)

- Destroyed instance 64891150: $0.54 charged.
- Instance 64908360 (A100 SXM4 80 GB, $1.452/hr): $6.10
  charged at the 8:48 AM EST console read (balance $4.97,
  credits out 12:13 PM EST). Final charge and
  billing-stopped proof recorded at shutdown (target by
  12:00 PM EST).

## Artifact locations

- Runnable package: ~/workspace/sana-package-dec9 (states
  transfer in progress, table, manifest, loader, instructions,
  receipts; integrity hashes in receipts/package-integrity-dec9.json).
- Receipts: ~/workspace/sana-repo/receipts/ (consolidated,
  Gate A, codec accounting, A/B/C arms, profile, fused (pending),
  preload, throughput, first-token keepsake, introduction,
  sampled token, packing equivalence, diagnosis).
- Code: ~/workspace/sana-repo. Slice-2 seat (stopped):
  ~/workspace/slice2-seat.
