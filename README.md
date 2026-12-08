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

## Inputs required from Muse

- Exact Nemotron checkpoint ID, revision, configuration and tokenizer.
- The pinned KTN repo checkout and `ktn_position_fire.py` receipt.
- Any relevant layer implementation or existing scripts.
- No model weights, secrets, tokens, or credentials committed to Git.

## Provenance and constraints

The original Dec 8 experiment pinned two safetensors SHA-256 hashes and used tensor `model.language_model.layers.0.mlp.gate_proj.weight`. Full-model inference parity and footprint reduction are **unverified** at repo initialization.

License and ownership of imported third-party source must be respected. No checkpoint data is included here.
