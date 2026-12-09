# Checkpoint pins (gates 1-2)

- Checkpoint: `nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16`
- Revision: `a72c56a64fbff24246ca8ffb44e7e445c1d08631`
- Shards (stored outside Git, in `~/workspace/sana-data/`; both SHA-256
  verified against these pins before measurement, Dec 8, 2026):
  - `model-00001-of-00001.safetensors` — 10,208,869,044 bytes —
    sha256 `c6781838e60447855dd8e56f5de8f887d7a574c1ed411b91a59306481f7c1ee9`
  - `model-frozen-shared-kv.safetensors` — 37,768,568 bytes —
    sha256 `d2bc44c8d46c59de46f8a6c8ecd1db734a7292e812e14cd066b478352b52148e`
- `tokenizer.json` sha256
  `cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f`
- Census receipt on record: 16,633 distinct BF16 codes over 5,123,178,979
  values, 2,011 tensors, marginal entropy 10.5734 bits/weight
  (`diag-value-census.json`, Dec 8 Nemotron launch records).
- Gate tensor: `model.language_model.layers.0.mlp.gate_proj.weight`,
  shape [6144, 1536], 4,726 distinct BF16 codes in-tensor per census.
- KTN reference: `kt-neuron-repo` HEAD `0a3ae74`
  (`0a3ae7445552a82422da9c40e1871d2522e46a1b`; 186 tests passing,
  reproduced Dec 8, 2026).
- No weights, secrets, tokens, or credentials in Git.
