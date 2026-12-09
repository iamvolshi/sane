"""Build slice 2 receipt: record layer seating gate_proj end to end.

Genesis -> allocations -> import -> batch mint (6,144 neurons,
9,437,184 weight fields + 6,144 bias fields) -> birth seal ->
mutations -> anchor. Measures cost 2 (record storage and mutation):
WAL bytes, event sizes, seat time, mutation throughput through the
full write-time verification path, anchor bytes, historical
reconstruction time.

Run: ~/workspace/.fwvenv/bin/python experiments/build_slice2_record_gate_proj.py ~/workspace/sana-data > receipts/build-slice2-record-gate-proj.json
"""
import hashlib
import json
import platform
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sana.events import Event, OP_REGISTRY, key_id_of, pack_genesis, pack_writer
from sana.ledger import Ledger
from sana.native_layer import build_global_table, read_safetensors_tensor
from sana.record_layer import RecordLayer
from sana.registry import Registry

TENSOR = "model.language_model.layers.0.mlp.gate_proj.weight"
INIT = hashlib.sha256(b"sana-slice2-init").digest()

checkpoint = Path(sys.argv[1])
paths = [checkpoint / "model-00001-of-00001.safetensors",
         checkpoint / "model-frozen-shared-kv.safetensors"]
table = build_global_table(paths)
codes = read_safetensors_tensor(paths[0], TENSOR)
rows, cols = codes.shape

tmp = tempfile.mkdtemp()
system_priv = Ed25519PrivateKey.generate()
anchor_priv = Ed25519PrivateKey.generate()
system_pub = system_priv.public_key().public_bytes_raw()
anchor_pub = anchor_priv.public_key().public_bytes_raw()
system_kid = key_id_of(system_pub)
registry = Registry()
ledger = Ledger(Path(tmp) / "wal.bin", INIT, anchor_priv=anchor_priv)
layer = RecordLayer(registry, ledger, system_priv, system_kid, table, INIT)
writer_payload = pack_writer(system_kid, system_pub, 0b1111100, 1000, 2, 1000000, 1000000)
genesis = Event(e=0, receipt_t=0, writer_key_id=system_kid, writer_seq=1,
                op=OP_REGISTRY, flags=0, registry_version=0, prev_hash=b"",
                kid=b"\x00" * 24, field_id=0, k=0,
                payload=pack_genesis([writer_payload], key_id_of(anchor_pub), anchor_pub))
ledger.append(genesis, registry, layer.validate, signer=lambda b: system_priv.sign(b))

t0 = time.perf_counter()
result = layer.seat_tensor(codes, TENSOR, hashlib.sha256(b"ckpt").digest(),
                           hashlib.sha256(b"trav").digest())
t_seat = time.perf_counter() - t0

# Standing ticks reproduce codes exactly (record-side Gate A).
from sana.packing import codes_from_ticks
mismatch = 0
for i in range(rows):
    ticks = np.array([layer.standing_tick(i, j) for j in range(cols)])
    mismatch += int((codes_from_ticks(table, ticks) != codes[i]).sum())

# Mutation throughput through full verification (1,000 replaces).
rng = np.random.default_rng(11)
t0 = time.perf_counter()
outcomes = {"seated": 0, "candidate": 0, "reaffirmed": 0}
for n in range(1000):
    ordinal = int(rng.integers(0, rows))
    field = int(rng.integers(0, cols))
    tick = int(rng.integers(1, len(table) + 1))
    auth = int(rng.integers(600, 1001))
    outcomes[layer.replace(ordinal, field, tick, auth, 2)] += 1
t_mut = time.perf_counter() - t0

# Injury steps.
t0 = time.perf_counter()
for n in range(100):
    layer.injure(int(rng.integers(0, rows)))
t_inj = time.perf_counter() - t0

# Anchor + map root (standing heads commitment).
map_root = hashlib.sha256(b"".join(
    layer.neurons[i].head_hash() for i in range(rows))).digest()
t0 = time.perf_counter()
anchor = ledger.make_anchor(registry, map_root)
t_anchor = time.perf_counter() - t0

# Historical reconstruction: standing at k for one neuron, all fields.
rec = layer.neurons[0]
t0 = time.perf_counter()
for k in range(0, rec.k + 1, 97):
    for row in rec.rows:
        if row["k_start"] <= k and (row["k_end"] is None or k < row["k_end"]):
            pass
t_hist = time.perf_counter() - t0

wal_bytes = Path(tmp, "wal.bin").stat().st_size
event_sizes = [len(ev.serialize()) for ev in ledger.events]
ledger.close()

receipt = {
    "build_slice": 2,
    "what": "record layer: batch mint, birth seal, mutations, anchor on gate_proj",
    "tensor": TENSOR, "shape": [int(rows), int(cols)],
    "environment": {"interpreter": sys.executable,
                    "python_version": sys.version.split()[0],
                    "numpy_version": np.__version__,
                    "platform": platform.platform()},
    "seating": {"neurons": result["neurons"], "seal": result["seal"],
                "heads_commitment": result["heads_commitment"],
                "seat_seconds": t_seat,
                "record_side_resolution_mismatches": mismatch},
    "cost_2_record_storage_and_mutation": {
        "wal_bytes": wal_bytes,
        "events": len(event_sizes),
        "event_bytes_min": min(event_sizes), "event_bytes_max": max(event_sizes),
        "event_bytes_mean": sum(event_sizes) / len(event_sizes),
        "mutation_1000_seconds": t_mut,
        "mutation_events_per_second": 1000 / t_mut,
        "mutation_outcomes": outcomes,
        "injury_100_steps_seconds": t_inj,
        "anchor_bytes": len(anchor), "anchor_seconds": t_anchor,
        "historical_scan_seconds_sampled": t_hist,
        "note": "Mutation throughput is through the full write-time verification path (signature, seq, scope, rate, predecessor, semantics) with fsync per event on the VM. Governed rate 500/s stands until production measurement.",
    },
}
print(json.dumps(receipt, indent=2))
