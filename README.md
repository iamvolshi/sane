# SANA — State-Addressed Neural Architecture

SANA's immediate objective is to run the **Nemotron checkpoint inside the native KTN/KATIE state-addressed architecture**, with fidelity measured against the original checkpoint. This is a model integration project, **not** an ANTS, training, distillation, or generic quantization project.

## Mechanism

The standing numerical weight-belief state in a KTNeuron addresses a table entry. The resolved value is used by the native neuron computation. The original record authority, scar, and other state remain distinct. Table-addressing must not be replaced by an external pointer-stream design.

The Dec 8 reference experiment uses:
- Numerical grid of 1/100000
- 100001 distinct positions (including zero)
- 16633 distinct checkpoint BF16 codes
- Exact scalar/row comparisons against direct-weight KTNeuron

**Those experiments are not a full native Nemotron layer or full model fidelity result.**

## Integration gates

1. Reproduce the pinned Dec 8 KTN position/fire receipt.
2. Implement state-addressed Nemotron tensors and a native layer integration path.
3. Compare against original Nemotron layer operations with fixed inputs and strict byte/numerical metrics.
4. Complete model loading and generation comparison.
5. Measure sealed bundle size, resident memory, quality, and throughput.

Do not spend Vast funds until a runnable test package and falsifiable expected results are ready.

## Gate status (measured Dec 8, 2026, CPU)

Spec: `docs/native-integration-math.md`. Checkpoint pins: `inputs/CHECKPOINT.md`.
ANTS, Councilor mode, and multiple weight tables are **deferred** (Darren, Dec 8);
the only priority is Nemotron running inside SANA. No Vast spend.

**Gate 1 — measured, receipt `receipts/gate1-receipt.json`.**
`experiments/ktn_position_fire.py` run against kt-neuron HEAD
`0a3ae7445552a82422da9c40e1871d2522e46a1b` and the pinned checkpoint
(both shard SHA-256 verified): `exact_bf16_values=16633`,
`scalar_forward_comparisons=33266`, `row_forward_comparisons=32`,
`row_width=1536`, `seed=29`. Positions are 1-based ticks,
position = tick/100000, tick 0 reserved for unaddressed zero, so ticks
0..100000 give 100,001 positions. Tests: 9 passed
(`python -m unittest discover -s tests -v`), including mutation
discrimination (checks fail on a mutated table entry and on off-grid
positions, pass on the true table).

**Gate 2 — measured, receipt `receipts/gate2-receipt.json`.**
Native tensor proof on `gate_proj` [6144, 1536]: weights resolved from
standing states in 64-row tiles; resolved BF16 bits exact
(0 mismatches over 9,437,184 weights); tiled linear output exactly equal
to direct dense output under pinned float64 sequential accumulation
(max abs diff 0.0, 8 vectors, seed 29; BLAS float32 variant also 0.0).
Tile workspace measured: 196,608 bytes BF16 per 64-row tile vs
18,874,368 bytes dense (temporary workspace only).

State accounting, measured on gate_proj states with exact reconstruction
verified in every arm: naive 15-bit rank stream 15.03 effective
bits/weight; 17-bit tick stream 17.03; block-64 shared patterns measured
**zero shared patterns** (147,456 of 147,456 blocks unique, 15.31
bits/weight); tick deltas need the full 15-bit width (15.26); zlib entropy coding
measures 14.75 bits/weight on the packed rank stream and 12.75 on raw
codes, still above the measured marginal entropy of 10.53 bits/weight
(zlib is byte-oriented; an order-0 arithmetic coder would approach
10.53, which is a bound for marginal coding, not a measured result).
The 99% target (<=0.16 effective bits/weight) is **not met** by any arm
measured so far; structure beyond marginal statistics is unproven on
this tensor at blocks 16/32/64. Full-model figures in the receipt are
projections with arithmetic shown, not measurements.

**Next:** gate 3 (all tensor types through original operations), then
gate 4 (logits/generation parity), gate 5 (on-disk and resident bytes,
throughput, quality). The representation gap to 0.16 bits/weight is the
open problem; no claim is made beyond the receipts above.

## Inputs required from Muse

- Exact Nemotron checkpoint ID, revision, configuration and tokenizer.
- The pinned KTN repo checkout and `ktn_position_fire.py` receipt.
- Any relevant layer implementation or existing scripts.
- No model weights, secrets, tokens, or credentials committed to Git.

## Provenance and constraints

The original Dec 8 experiment pinned two safetensors SHA-256 hashes and used tensor `model.language_model.layers.0.mlp.gate_proj.weight`. Full-model inference parity and footprint reduction are **unverified** at repo initialization.

License and ownership of imported third-party source must be respected. No checkpoint data is included here.
