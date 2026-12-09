# SANA full-model parity failure: diagnosis and correction (Dec 9, 2026)

## Verdict

First native token produced 10:45:22Z (" France", 7001) with parity
FAILING (logit max diffs 10.66-23.58, top1 2/4). Root cause found,
fixed, and parity now PASSES on the corrected run: all top-1 agree,
all 48-token greedy generations identical on all four prompts.

## First diverging module (named before any fix)

`model.language_model.embed_tokens`, class
`Gemma4TextScaledWordEmbedding`, `scalar_embed_scale =
39.191835884530846` (sqrt(1536)). Second: `embed_tokens_per_layer`,
same class, scale 16.0.

Evidence chain (GePeTto sequence: weights first, then operators):

1. Decoded BF16 weights exact: 0 mismatches on every sampled module
   (embed_tokens full 262144x1536, layers 0 and 17 linears,
   per-layer embedding sampled rows 0..8191, vision layer 0).
   Rank resolution is clean; the cross-word unpack fix held.
2. Operator comparison on identical ids: embed_tokens ref/got
   magnitude ratio 39.25 (maxdiff 5.4209); embed_tokens_per_layer
   ratio exactly 16 (maxdiff 5.56641). The ratios are the dropped
   scales.
3. Embeddings-only swap reproduced the failure signature: layer 0
   input maxdiff 8.03906, logits maxdiff 13.6562 vs 13.75 in the
   full failing run. The embedding defect accounts for the failure.

Defect: `SanaEmbedding` replaced a scaled embedding with a plain
lookup, silently dropping the operator's scale multiply. Invariant
violated: a replacement module must preserve the replaced
operator's semantics, not only its weight values.

## Fix (class, at the boundary)

- `sana/torch_layer.py`: `SanaEmbedding` carries `scale`; forward
  does the exact BF16 lookup, then multiplies by scale in BF16,
  matching the reference operator's rounding.
- `experiments/box_full_model.py`: swap preserves
  `scalar_embed_scale`; any Linear/Embedding subclass whose forward
  is not the plain forward (and, for embeddings, carries no scale
  to preserve) is recorded in `not_represented` instead of being
  silently replaced. Tied `lm_head` now seats from the tied
  embedding codes, so the head resolves natively and no dense
  copy stays resident (528 modules replaced, was 527).

## Discrimination proof

`test_scaled_embedding_matches_reference` (tests/test_torch_layer.py):
fails on pre-fix code on the box, passes after. Full torch suite:
4 passed post-fix. The test asserts bit-equality with
`F.embedding(w_bf16) * scale` at scale 39.191835884530846.

## Corrected parity receipt (receipts/box-full-model-corrected.json)

- all_top1_agree: true; all_gen_equal: true (48 greedy tokens,
  all four prompts byte-identical generations).
- Logit max abs diffs: France 0.25, Water 0.375, fibonacci 0.5,
  mitochondria 0.625; mean diffs 0.021-0.209. These are BF16
  accumulation-order differences (SanaLinear accumulates in
  float32; the reference accumulates in BF16 cuBLAS), not weight
  errors: decoded weights are bit-exact and generations match.
- modules_replaced 528; not_represented []; table 16,633 values,
  sha256 2ca69123... (unchanged from slice 1); shared-table storage
  verified across all 528 modules.
- Peak GPU memory: reference 10,224,064,000 B; SANA
  10,981,981,184 B (+7.4%). Reported plainly: SANA peak is higher
  (decode workspace + float32 lookup buffer resident). Stored form
  (words padded, incl. tied head): 10,295,009,280 B.
- Corrected-run first token: " France" (7001), 11:34Z. The
  original first-token keepsake (10:45:22Z) is preserved unchanged
  at receipts/first-run-20261209-1045Z/.

## Packing change (separate, equivalence-proven)

`pack_bits` chunked at 8*2^17 values to bound workspace (the
unchunked form materialized 35 GB of bit planes at 2.35B values).
Byte-equivalence receipt: receipts/packing-equivalence.json,
984 cases, widths 1..64, chunk-boundary counts, min/max/midpoint
values, byte-for-byte equality and exact unpack round-trip: PASS.

## Balance

Box instance 64908360 at $1.452/hr. Estimated balance about $8.5
at 6:36 AM EST by arithmetic from $11.10 at rental (no fresh
console read in this receipt). Well above the $5 escalation line.

## Remaining

- Cumulative layer differential (diag3) running on the box.
- First sampled (non-steered) token capture queued after diag3.
- Correction to Cain for targeted delta review per GePeTto 6:14 AM.
  Nothing pushed; claims held for Cain PASS.

## Correction (Cain B1, Dec 9)

The claim above that the scale multiply matched "the reference
operator's rounding" was false for the scale operand: the first
fix multiplied by the unrounded float scale (39.1918...), while
the reference Gemma4TextScaledWordEmbedding multiplies by the
BF16-rounded scale (39.25). The corrected SanaEmbedding rounds
the scale to BF16 at init. Numerical discrimination against the
actual Gemma4TextScaledWordEmbedding: pre-fix output differs,
post-fix output is bit-identical. Diag3 on the corrected
operator: embeddings-only logit diff exactly 0.0; residual
diffs enter through Linear accumulation dtype and order
(float32 vs BF16, tile order), max 0.90625 across 35 cumulative
steps, no diverging layer. Timestamps in first-token receipts
are receipt-build times (receipt_built_utc), not generation
times.
