"""Gate A over every checkpoint tensor, GPU-bounded (box).

For each BF16 tensor: seat through the SANA torch layer, decode
every weight back, compare BF16 codes bit-exact vs checkpoint.
Produces the widen/codec accounting receipt: encoded states,
shared table counted once, resident indexes, dense-retained
tensors (non-BF16 + norms/biases from the consolidated receipt
are reconciled in the codec report), stored footprint vs peak
execution memory kept separate.

Run on box: python3 experiments/gate_a_all_tensors.py /root/model
"""
import hashlib
import json
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sana.native_layer import read_safetensors_tensor
from sana.torch_layer import SanaLinear, SharedTable

model_dir = Path(sys.argv[1])
DTYPE_BYTES = {"BF16": 2, "F16": 2, "F32": 4, "F64": 8, "I64": 8,
               "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1}


def main():
    shards = sorted(model_dir.glob("*.safetensors"))
    tensors = []
    counts = np.zeros(65536, dtype=np.int64)
    for shard in shards:
        with open(shard, "rb") as f:
            (hlen,) = struct.unpack("<Q", f.read(8))
            header = json.loads(f.read(hlen))
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            tensors.append((shard, name, meta))
            if meta["dtype"] == "BF16":
                counts += np.bincount(
                    read_safetensors_tensor(shard, name).ravel(),
                    minlength=65536)
    table = np.nonzero(counts)[0].astype(np.uint16)
    shared = SharedTable(table).to("cuda")
    results = []
    not_represented = []
    total_values = 0
    total_state_exact = 0
    total_words = 0
    t0 = time.perf_counter()
    for shard, name, meta in tensors:
        shape = meta["shape"]
        n = int(np.prod(shape)) if shape else 1
        if meta["dtype"] != "BF16":
            not_represented.append(
                {"tensor": name, "dtype": meta["dtype"], "shape": shape,
                 "bytes": n * DTYPE_BYTES.get(meta["dtype"], 0),
                 "reason": "non-BF16 tensor carried in original form"})
            continue
        codes = read_safetensors_tensor(shard, name)
        codes2 = codes.reshape(codes.shape[0], -1) if codes.ndim >= 2 \
            else codes.reshape(1, -1)
        layer = SanaLinear.from_codes(codes2, shared).cuda()
        bad = 0
        for r0 in range(0, layer.rows, 512):
            r1 = min(r0 + 512, layer.rows)
            got = (layer._tile_weight(r0, r1).cpu().numpy()
                   .view(np.uint32) >> 16).astype(np.uint16)
            bad += int((got != codes2[r0:r1]).sum())
        exact_state = (codes2.size * 15 + 7) // 8
        words = int(layer.words.numel() * 8)
        total_values += int(codes.size)
        total_state_exact += exact_state
        total_words += words
        results.append({"tensor": name, "shape": list(codes.shape),
                        "values": int(codes.size),
                        "gate_a_mismatches": bad,
                        "state_bytes_exact_packed": exact_state,
                        "resident_words_bytes": words,
                        "dense_bf16_bytes": int(codes.size * 2)})
        del layer
        torch.cuda.empty_cache()
    receipt = {
        "what": "Gate A over every checkpoint tensor: exact BF16 "
                "resolution through SANA seating, full accounting",
        "tensors_total": len(tensors),
        "tensors_seated": len(results),
        "values_total": total_values,
        "gate_a_all_exact": all(r["gate_a_mismatches"] == 0
                                for r in results),
        "gate_a_total_mismatches": sum(r["gate_a_mismatches"]
                                       for r in results),
        "stored_footprint": {
            "encoded_neuron_states_bytes_exact_packed": total_state_exact,
            "shared_table_bytes_counted_once": int(len(table) * 2),
            "resident_index_words_bytes": total_words,
            "dense_bf16_bytes_all_tensors": total_values * 2,
            "note": "15-bit packed ranks; tied lm_head shares "
                    "embed_tokens states and is counted once in "
                    "these totals (checkpoint holds the tensor once).",
        },
        "not_represented_through_sana": not_represented,
        "not_represented_bytes": sum(x["bytes"] for x in not_represented),
        "seconds": time.perf_counter() - t0,
        "per_tensor": results,
    }
    with open("receipts/gate-a-all-tensors.json", "w") as f:
        json.dump(receipt, f, indent=2)
    print(f"Gate A all exact: {receipt['gate_a_all_exact']} "
          f"tensors={len(results)} values={total_values} "
          f"state={total_state_exact} words={total_words}",
          flush=True)


if __name__ == "__main__":
    main()
