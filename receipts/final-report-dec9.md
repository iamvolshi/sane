# SANE native Nemotron: final report, Dec 9, 2026

Rename note (Darren, Dec 9, 2026, 11:43 AM EST): SANA is
renamed SANE, State-Addressed Neural Engineering. Historical
receipts keep their original text and hashes (provenance).
The road map KID is reissued as
kid:sane:roadmap:nemotron-3.5-bolt-e2b:20261209 with
explicit lineage to its kid:sana predecessor recorded in
manifest.json. Tested revision vs renamed delivery
revision: the production-loader fidelity receipt was
measured on the tested revision (commit 65ff995, kid:sana);
the rename touches the KID identifier and text only. The
sealed payload bytes are unchanged (sha256 b39a09c5...),
loader logic is unchanged, and the seal discrimination
checks re-pass under kid:sane on the VM. Cain delta 11
returned PASS on commit c93a4e4 (Dec 9, 2026; verdict:
goals/ktn-knowledge-time-neuron/hidden_files/sana-dec8/cain-delta11-dec9.md).
The repo rename iamvolshi/sana to iamvolshi/sane and the
push happen on Darren's word; neither has been executed
yet. Identifier disclosure: the env var
SANA_WRAPPER_KEY and the seal keystream domain
b"sana-roadmap-seal-v2" keep their pre-rename names from
the tested revision deliberately (renaming the env var
diverges delivery from the tested revision; renaming the
domain forces a reseal). They are lineage identifiers,
not current product naming.

Verdict: Nemotron 3.5 Bolt E2B runs natively inside SANE end to
end. Same answers as the original on every tested prompt. The
model spoke its first free words. Speed is the open cost:
measured on matched arms and profiled. Hybrid lazy-cache is
the locked shipping default (census-first, measured); full
boot-preload is the measured fallback; the fused operator
is an unmeasured follow-on.

## What runs

Certified Exact, in Darren's Dec 9 10:53 framing, means two
things together: measured exactness plus provenance.
Exactness is measured below (100% accurate seating; 0.0 logit
diffs on the tested prompts). Provenance is the record chain
that proves which table, which census, and which receipts
produced the model: table hash, per-tensor manifest hashes,
seating receipts, the road map census minted as a KID entry,
and the Cain verdict chain. Provenance is what makes it
certified, not exactness alone. The Certified Exact
designation is claimed: both halves of GePeTto's Dec 9
10:54 bar have landed. Verified delivery was established
in Cain deltas 8-10 (destination hashes independently
recomputed; package and production-loader fidelity PASS),
and Cain delta 11 returned PASS on the reviewed commit
c93a4e41dc8751f311664ad816003aaa353b9355 (Dec 9, 2026;
verdict: goals/ktn-knowledge-time-neuron/hidden_files/sana-dec8/cain-delta11-dec9.md).
Certification binds to that reviewed commit and its
artifact hashes (states.bin sha256 db76aa03...,
9.61 GB (9,605,960,706 bytes); table sha256 d9120963...;
manifest sha256 c8da7617...; sealed payload sha256
b39a09c5...). This commit records the certification; it
changes report text only. The push and repo rename wait
for Darren's word.

Errata (Dec 11, 2026): the manifest served with the
published package (sha256 8554d809…) differs from the
certified manifest above (c8da7617…) in metadata only.
Verified by field-level diff Dec 11, 2026: all 2,011
tensor entries (name, shape, values, offset, bytes,
sha256) and all shared top-level fields are identical;
the served manifest adds nine metadata fields
(architecture_id, architecture_source, encoding_detail,
encoding_id, format, format_version, seal,
tokenizer_profile_id, tokenizer_profile_registry) and
per-tensor dtype/kind. No tensor data, offset, size, or
hash changed; states.bin (db76aa03…) and table hashes
stand as certified.

- 528 modules state-addressed (every Linear and Embedding in
  the model, tied lm_head seated from embed_tokens codes).
- Gate A: 5.12 billion weights, 100% accurate
  (5,123,178,979 of 5,123,178,979 weight values, 2,011 of
  2,011 checkpoint tensors, 0 mismatches;
  receipts/gate-a-all-tensors.json).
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

- Fully seated weight representation: 9.6 GB against 10.25 GB
  dense, 640 MB smaller (9,605,993,972 bytes against
  10,246,357,958 bytes, 6.25% smaller). Packed states
  9.61 GB (9,605,960,706 bytes) plus shared table 33.3 KB
  (33,266 bytes). That is the naive 15-bit rank form, stated
  plainly; it is not the reduction claim. Reduction beyond
  the naive form lives in derivation and state structure,
  measured separately (parent:32 12.0637 bits/weight,
  receipts/parent32-accounting-dec9.json, resident-bound
  failure recorded separately there).
- Peak execution memory is a separate axis from stored size.
  Reference 10.2 GB (10,225,066,496 bytes); SANE BF16 tile
  path 10.6 GB (10,587,064,832 bytes), both A/B/C process,
  same windows.
  Boot-preload mode keeps
  stored size and pays dense-sized resident memory, labeled
  as its own axis in receipts/preload-measure-dec9.json.

## Speed (matched arms, one process, receipts/abc-arms-dec9.json)

Same protocol: 256-token greedy, warm, median of 3, eager
attention in all arms.

- A, original model dense BF16: 14.42 tokens/sec decode,
  70.2 ms prefill.
- B, SANE float32 path: 2.47 tokens/sec, 414.8 ms.
- C, SANE reference-equivalent BF16 path (now the default):
  2.53 tokens/sec, 401.6 ms, logits bit-identical to A.
- C proves the precision path is not the gap; profile shows
  state decode + table lookup at 76.5% of decode wall
  (receipts/profile-decode-dec9.json). Attention disclosure:
  the consolidated run measured the reference at 17.55
  tokens/sec under default sdpa attention; eager measures
  14.42 (ratio 0.8213). Ratios inside the A/B/C receipt are
  same-process and claimable.
- Hybrid lazy-cache (locked shipping default), measured
  (receipts/hybrid-measure-dec9.json): census of 279/528
  modules touched on text. Per Darren's Dec 9 10:52/10:55
  rulings, the census is minted at translation time into
  the record as a KID-bound entry, and road map bytes do
  not ship readable: the package manifest carries the KID +
  hash reference only, the census touch order is compiled
  into a sealed loader priority sequence
  (roadmap_sealed.py). The seal key is held by the wrapper
  and supplied at runtime; it is not in any package file,
  and the manifest KID + hashes bind integrity only, they
  cannot decode the sequence (Cain delta 8 J1 fix;
  tests/test_roadmap_seal.py proves a manifest-only decode
  fails and the wrapper key succeeds). Honest scope: the
  seal stops the map traveling readable with a shared model
  file; a determined reverse-engineer of the wrapper is out
  of scope for the free tier, and the paid tier adds
  server-issued activation permits. After derivation
  completes, the loader wipes the priority sequence: the
  canonical bytes live in a bytearray zeroed in place
  before release (Mission Impossible wipe;
  receipts/roadmap-wipe-dec9.json states the measurement
  method, reachable bytes 26.4 KB to 0, RSS disclosed).
  The full census receipt
  (receipts/hybrid-roadmap-dec9.json, 148.8 KB) stays in
  the repo record for verification; its 14.1 s census cost
  was paid once at translation time. Boot 344.4 s with
  boot-window peak 26.8 GB (26,805,524,992 bytes); cold
  first token 0.078 s; warm decode 15.27 tokens/sec vs
  matched A 15.58 (ratio 0.9803); logits bit-identical to A
  on the hybrid path itself (diff 0.0, generations 4/4);
  steady resident 16.9 GB (16,932,374,528 bytes) with
  vision/audio sections still lazy
  (0 resolved on text). Denominators reconciled in the
  receipt: 528 = 526 linears + 2 embeddings; touched 279 =
  277 linears + 2 embeddings. Memory disclosure: no
  resident-memory advantage is demonstrated (steady 16.9 GB
  exceeds the dense class; boot peak includes the dense
  model during seating); hybrid's measured wins are stored
  form, lazy modality sections, and dense-class warm speed.
  Section state release is implemented but unmeasured at
  allocation level, so no release saving is claimed;
  sectional tightening is follow-on. Full preload remains
  the fallback.
- Fused Triton state-resolution matmul: unmeasured follow-on
  (masked kernel built; no model-level receipt claimed).
  Target 75% of matched reference = 10.81 tokens/sec
  (0.75 x 14.416).
- Boot-preload mode (Darren's ruling), measured
  (receipts/preload-measure-dec9.json): boot resolve 311.6 s
  for 528 modules; decode 15.53 tokens/sec vs matched A 15.51
  in the same process (ratio 1.0013, dense-class decode);
  logits bit-identical to A on all four prompts (diff 0.0),
  generations 4/4; post-resolve window peak 10.2 GB
  (10,224,164,352 bytes, reset after preload). The rerun
  also held resolve-time second copies during resolve, so
  its boot-window peak is unmeasured; the first run's
  20.4 GB (20,408,163,328 bytes) stands as the observed
  boot-cycle peak evidence. Steady resident after
  release is dense-sized, a separate axis from stored size.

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

- Cain: packing PASS. Deltas 1-7 breaks fixed and
  re-measured. Delta 8 BREAK (J1-J6): sealed road map
  decodable from package files alone, smoke sentence
  overstated, wipe overwrite claim false for string
  payloads, packaged loader not standalone, number format,
  hybrid receipt denominator field. J-fixes on this commit:
  wrapper-held seal key (manifest-only decode fails,
  discrimination-tested), smoke sentence at true scope
  with fidelity receipt carrying generation parity,
  bytearray-scrub wipe with stated measurement method,
  standalone loader.py (config skeleton, norms materialized
  from package states) with production-loader fidelity
  receipt, human-first numbers, modules_total corrected to
  528. Delta 9 returned BREAK (K1, rename sweep) on
  1d3da34; K1 was fixed at af38ba4; delta 10 returned
  BREAK (L1, stale verification-state sentence); L1 was
  fixed at c93a4e4; delta 11 returned PASS on c93a4e4
  (Dec 9, 2026; verdict:
  goals/ktn-knowledge-time-neuron/hidden_files/sana-dec8/cain-delta11-dec9.md).
  This commit records that PASS and claims the Certified
  Exact designation against the reviewed commit c93a4e4;
  it changes report text only, no artifact, receipt, or
  hash. No further Cain round is pending on this
  certification recording. Nothing has been pushed; the
  push and the repo rename to iamvolshi/sane wait for
  Darren's word.
- Commits carry fix, harnesses, receipts (local; remote main
  remains 9d94d05 until the push on Darren's word).
- Errata (Dec 10, 2026, after Neeraj Mishra's read): the two
  sentences above describe the state at certification time and
  are superseded. The push and rename completed Dec 9, 2026:
  remote main is 00b9e39 at iamvolshi/sane, public. The
  Certified Exact claim remains bound to c93a4e4 plus delta 11
  PASS as recorded above; this errata changes no artifact,
  receipt, or hash.

## Remaining limitations

- Parity proven on four prompts under greedy decoding; wider
  quality equivalence unmeasured. Multimodal behavioral
  parity is unverified (text prompts only; vision/audio
  sections lazy, 0 resolved on text). Quality belongs to
  the original model; SANE's measured claim is fidelity
  with a smaller stored representation, not improvement.
- Stored form 9.6 GB against 10.25 GB dense at naive width
  (640 MB smaller); the large reduction numbers belong to
  derivation/born-in-form, not this seating.
- Resident-small decode speed 2.53 vs 14.42 tokens/sec on
  matched arms. Hybrid lazy-cache is the locked shipping
  default (measured above; boot-window peak 26.8 GB during
  seating is its disclosed cost); boot-preload is the
  measured fallback; the fused operator is an unmeasured
  follow-on. None is conflated with stored size.
- Precision fire/trim/record gates at finer grids deferred
  until after this run closes, per GePeTto.
- Slice-2 record receipt pending incremental-recovery seat.

## Expenditure (console reads)

- Destroyed instance 64891150: $0.54 charged.
- Instance 64908360 (A100 SXM4 80 GB, $1.452/hr): $6.10
  charged at the 8:48 AM EST console read (balance $4.97,
  credits out 12:13 PM EST). Later console reads by
  Darren: 11:40 AM EST balance $0.43; 11:52 AM EST
  balance $0.12, month total $79.87 (Nov 9 to Dec 9, 2026,
  all instance charges). Credits exhaust about 11:58 AM
  EST; final preservation was retrieved before
  exhaustion. Final charge and billing-stopped proof are
  still pending a post-exhaustion console read; no
  final-charge or billing-stopped claim is made here.

## Artifact locations

- Runnable package: ~/workspace/sana-package-dec9 (states,
  table, manifest with road_map KID entry, sealed road map
  loader sequence, standalone loader, instructions,
  receipts). Transfer complete and destination-verified:
  states.bin 9.61 GB (9,605,960,706 bytes), sha256
  db76aa03... matching the on-box hash
  (receipts/package-integrity-dec9.json).
  Standalone evidence, two separate harnesses, not merged:
  (1) Package-load smoke (receipts/package-smoke-dec9.json):
  config-only skeleton, 1,951 of 2,011 package tensors
  materialized into the model; the remaining 60 are frozen
  shared-KV checkpoint copies (layers 15-34 k/v/k_norm,
  config num_kv_shared_layers=20) with no parameter in the
  architecture, decoded but correctly not materialized;
  lm_head tied to embed_tokens. Smoke pass criterion is
  first-token scope (first generated token 7001 " France"),
  and its 8 generated tokens match the reference's tokens
  1-8 exactly, alternating output included, because the
  reference itself generates that way under greedy decode.
  (2) Packaged-model fidelity
  (receipts/package-fidelity-dec9.json): standalone package
  decode vs dense reference, logit diffs 0.0/0.0 and 12
  greedy tokens equal on all 4 prompts; 60-key accounting
  and lm_head tie proven there (config + data_ptr
  identity). Generation parity is carried by the fidelity
  receipt and the hybrid-path receipt, not by the smoke.
  (3) Production-loader fidelity
  (receipts/loader-fidelity-dec9.json): the shipped
  loader.py itself, standalone hybrid path including
  wrapper-key road map unseal and wipe in the model run:
  logit diffs 0.0/0.0 and 12 greedy tokens equal on all 4
  prompts; 528 SANE tensors seated, 1,423 dense tensors
  materialized from package states, 60 frozen shared-KV
  tensors skipped as no-parameter; wipe reachable bytes
  26.4 KB to 0 inside the model run (RSS 11.3 GB before
  and after, disclosed).
- Receipts: ~/workspace/sana-repo/receipts/ (consolidated,
  Gate A, codec accounting, A/B/C arms, profile, hybrid +
  road map, preload, throughput, first-token keepsake,
  introduction, sampled token, packing equivalence,
  diagnosis; fused unmeasured follow-on, no receipt claimed).
- Code: ~/workspace/sana-repo. Slice-2 seat (stopped):
  ~/workspace/slice2-seat.
