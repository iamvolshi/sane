"""Widen: seat every checkpoint tensor in the native layer and run
Gate A (exact BF16 resolution) per tensor. Produces the full-model
stored-form accounting: state bytes, table bytes, dense BF16 bytes.

Run: ~/workspace/.fwvenv/bin/python experiments/widen_all_tensors.py ~/workspace/sana-data > receipts/widen-all-tensors.json
"""
import hashlib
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
        if name == "__metadata__":
            continue
        tensors.append((shard, name, meta))

results = []
total_state = 0
total_dense = 0
total_values = 0
t0 = time.perf_counter()
for shard, name, meta in tensors:
    if meta["dtype"] != "BF16":
        results.append({"tensor": name, "dtype": meta["dtype"],
                        "skipped": "non-BF16"})
        continue
    codes = read_safetensors_tensor(shard, name)
    if codes.ndim == 1:
        codes2 = codes.reshape(1, -1)
    elif codes.ndim == 2:
        codes2 = codes
    else:
        codes2 = codes.reshape(codes.shape[0], -1)
    layer = StateAddressedLinear.seat(codes2, table)
    mismatches = layer.verify_resolution(codes2)
    state_b = len(layer.packed_ranks)
    dense_b = int(codes.size * 2)
    total_state += state_b
    total_dense += dense_b
    total_values += int(codes.size)
    results.append({"tensor": name, "shape": list(codes.shape),
                    "values": int(codes.size),
                    "gate_a_mismatches": int(mismatches),
                    "state_bytes": state_b, "dense_bf16_bytes": dense_b})

table_b = int(len(table) * 2)
receipt = {
    "what": "full-model widening: native seating + Gate A per tensor",
    "tensors_total": len(tensors),
    "tensors_seated": sum(1 for r in results if "gate_a_mismatches" in r),
    "values_total": total_values,
    "gate_a_all_exact": all(r.get("gate_a_mismatches", 0) == 0 for r in results),
    "stored_form": {
        "state_bytes": total_state,
        "table_bytes": table_b,
        "state_plus_table_bytes": total_state + table_b,
        "dense_bf16_bytes": total_dense,
        "smaller_than_dense_fraction": 1 - (total_state + table_b) / total_dense,
        "note": "Stored-form size only. Execution-memory advantage is a separate measured result (allocation trace); neither is extrapolated beyond what was measured.",
    },
    "seconds": time.perf_counter() - t0,
    "per_tensor": results,
}
print(json.dumps(receipt, indent=2))
