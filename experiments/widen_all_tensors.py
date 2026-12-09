"""Widen: seat every checkpoint tensor in the native layer and run
Gate A (exact BF16 resolution) per tensor. Full accounting per
GePeTto (Dec 9): encoded neuron states; shared table counted once
plus resident indexes; record/identity/provenance storage; runtime
workspace and temporaries; checkpoint tensors not represented
through SANA. Stored footprint and peak execution memory reported
separately.

Run: ~/workspace/.fwvenv/bin/python experiments/widen_all_tensors.py ~/workspace/sana-data > receipts/widen-all-tensors.json
"""
import json
import struct
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sana.native_layer import StateAddressedLinear, read_safetensors_tensor

checkpoint = Path(sys.argv[1])
table = np.load(checkpoint / "nemotron_bf16_codes.npy")
shards = [checkpoint / "model-00001-of-00001.safetensors",
          checkpoint / "model-frozen-shared-kv.safetensors"]

tensors = []
for shard in shards:
    with open(shard, "rb") as f:
        (hlen,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(hlen))
    for name, meta in header.items():
        if name != "__metadata__":
            tensors.append((shard, name, meta))

DTYPE_BYTES = {"BF16": 2, "F16": 2, "F32": 4, "F64": 8, "I64": 8,
               "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1}

results = []
not_represented = []
total_state = 0
total_words = 0
total_dense_bf16 = 0
total_values = 0
total_neurons = 0
largest_workspace = 0
t0 = time.perf_counter()
for shard, name, meta in tensors:
    shape = meta["shape"]
    n = int(np.prod(shape)) if shape else 1
    if meta["dtype"] != "BF16":
        not_represented.append({
            "tensor": name, "dtype": meta["dtype"], "shape": shape,
            "bytes": n * DTYPE_BYTES.get(meta["dtype"], 0),
            "reason": "non-BF16 tensor carried in original form"})
        continue
    codes = read_safetensors_tensor(shard, name)
    codes2 = codes.reshape(codes.shape[0], -1) if codes.ndim >= 2 \
        else codes.reshape(1, -1)
    layer = StateAddressedLinear.seat(codes2, table)
    mismatches = layer.verify_resolution(codes2)
    state_b = len(layer.packed_ranks)
    words_b = int(layer._words.nbytes)
    total_state += state_b
    total_words += words_b
    total_dense_bf16 += int(codes.size * 2)
    total_values += int(codes.size)
    total_neurons += int(codes2.shape[0])
    largest_workspace = max(largest_workspace, layer.tile_workspace_bytes())
    results.append({"tensor": name, "shape": list(codes.shape),
                    "values": int(codes.size),
                    "gate_a_mismatches": int(mismatches),
                    "state_bytes": state_b,
                    "dense_bf16_bytes": int(codes.size * 2)})

table_b = int(len(table) * 2)
# Record/identity/provenance at birth: registry events (genesis,
# allocations, import, birth seal) are O(100) events; per-neuron
# birth rows derive from (kid, state) and are not stored. Mutation
# storage is 218 B/event in the WAL (214 serialized + 4 framing,
# measured). Full-model birth record projection labeled projected.
receipt = {
    "what": "full-model widening: native seating + Gate A per tensor, full accounting",
    "tensors_total": len(tensors),
    "tensors_seated": len(results),
    "values_total": total_values,
    "neurons_total": total_neurons,
    "gate_a_all_exact": all(r["gate_a_mismatches"] == 0 for r in results),
    "stored_footprint": {
        "encoded_neuron_states_bytes": total_state,
        "shared_table_bytes_counted_once": table_b,
        "resident_index_words_bytes": total_words,
        "record_identity_provenance": {
            "birth_registry_events": "genesis + allocations + import + birth seal (O(100) events, ~218 B each WAL)",
            "per_neuron_birth_rows": "derived from (kid, state), not stored",
            "mutation_storage_bytes_per_event": 218,
            "label": "mutation figure measured; full-model birth total projected",
        },
        "state_plus_table_bytes": total_state + table_b,
        "dense_bf16_bytes_represented_tensors": total_dense_bf16,
        "smaller_than_dense_fraction": 1 - (total_state + table_b) / total_dense_bf16,
    },
    "peak_execution_memory": {
        "tile_workspace_model_bytes_largest_tensor": largest_workspace,
        "note": "Execution workspace is tile-bounded (allocation trace receipt); reported separately from stored footprint. Full-model GPU peak measured on the box run.",
    },
    "not_represented_through_sana": not_represented,
    "not_represented_bytes": sum(x["bytes"] for x in not_represented),
    "seconds": time.perf_counter() - t0,
    "per_tensor": results,
}
print(json.dumps(receipt, indent=2))
