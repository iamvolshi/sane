"""Run: ~/workspace/.fwvenv/bin/python experiments/ktn_position_fire.py KTN_CHECKOUT NEMOTRON_CHECKPOINT > receipt.json"""
import hashlib
import json
import math
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

repo, checkpoint = map(Path, sys.argv[1:])
sys.path.insert(0, str(repo.resolve()))
from kt_neuron.neuron import KTNeuron

GRID = 100_000
TENSOR = "model.language_model.layers.0.mlp.gate_proj.weight"
AUTHORITY = 0.8
PINS = {
    "model-00001-of-00001.safetensors": "c6781838e60447855dd8e56f5de8f887d7a574c1ed411b91a59306481f7c1ee9",
    "model-frozen-shared-kv.safetensors": "d2bc44c8d46c59de46f8a6c8ecd1db734a7292e812e14cd066b478352b52148e",
}
present = np.zeros(65536, dtype=bool)
for filename, pin in PINS.items():
    path = checkpoint / filename
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != pin:
            raise ValueError("Source hash mismatch")
        f.seek(0)
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len))
    for name, spec in header.items():
        if name == "__metadata__":
            continue
        assert spec["dtype"] == "BF16"
        start, end = spec["data_offsets"]
        codes = np.memmap(path, dtype="<u2", mode="r", offset=8 + header_len + start, shape=(end-start)//2)
        for offset in range(0, codes.size, 4_000_000):
            present |= np.bincount(codes[offset:offset+4_000_000], minlength=65536) > 0
        if name == TENSOR:
            first_row = codes[:spec["shape"][1]].copy()

table = np.flatnonzero(present).astype("<u2")
table.flags.writeable = False
assert len(table) == 16633
table_hash = hashlib.sha256(table).hexdigest()
floats = (table.astype(np.uint32) << 16).view(np.float32).astype(float)
assert np.isfinite(floats).all()
rank = {int(code): i + 1 for i, code in enumerate(table)}

class PositionNeuron(KTNeuron):
    """Standing weight belief value is its grid position. Authority retains its native role."""
    def _w(self, field):
        position, authority = super()._w(field)
        if field == "b" or position == 0:
            return position, authority
        tick = round(position * GRID)
        if not 1 <= tick <= len(table) or position != tick / GRID:
            raise ValueError("Invalid seated position")
        return float(floats[tick-1]), authority


def seat(neuron, field, value, source):
    status, _ = neuron.rec.replace(field, value, AUTHORITY, source)
    assert status == "seated", status


def pair(size):
    addressed, dense = PositionNeuron(size), KTNeuron(size)
    for neuron in (addressed, dense):
        neuron.rec.grid = 1 / GRID
        seat(neuron, "b", 0.25, "bias")
    return addressed, dense


addressed, dense = pair(1)
assert PositionNeuron.fire is KTNeuron.fire
examples = []
checks = 0
for i in range(len(table)):
    direct = struct.unpack(">f", struct.pack(">I", int(table[i]) << 16))[0]
    seat(addressed, "w0", (i+1)/GRID, str(i))
    seat(dense, "w0", direct, str(i))
    actual, authority = addressed._w("w0")
    assert struct.pack(">f", actual) == struct.pack(">f", direct)
    for sign in (-1, 1):
        x = [sign / max(1.0, abs(direct))]
        assert addressed.fire(x) == dense.fire(x)
        checks += 1
for step, target in enumerate((-1.0, 1.0, -1.0)):
    i = int(np.argmin(np.abs(floats - target)))
    seat(addressed, "w0", (i+1)/GRID, f"visit{step}")
    output, a = addressed.fire([1.0])
    assert output == 1 / (1 + math.exp(-(AUTHORITY*float(floats[i]) + 0.25 - addressed.scar)))
    examples.append(dict(position=(i+1)/GRID, weight=float(floats[i]), output=output, authority=a, scar=addressed.scar))
assert examples[0] == examples[2] and examples[0]["output"] != examples[1]["output"]
assert addressed.verify().startswith("OK")
row, reference = pair(len(first_row))
for j, bits in enumerate(first_row):
    number = struct.unpack(">f", struct.pack(">I", int(bits) << 16))[0]
    seat(row, f"w{j}", rank[int(bits)]/GRID, "checkpoint")
    seat(reference, f"w{j}", number, "checkpoint")
rng = np.random.default_rng(29)
for _ in range(32):
    x = rng.uniform(-1, 1, size=len(first_row)).tolist()
    assert row.fire(x) == reference.fire(x)
assert row.verify().startswith("OK")
print(json.dumps(dict(commit=subprocess.check_output(["git","-C",str(repo),"rev-parse","HEAD"],text=True).strip(),
    source_sha256=PINS,table_sha256=table_hash,exact_bf16_values=len(table),scalar_forward_comparisons=checks,
    tensor=TENSOR,row_index=0,row_width=len(first_row),row_forward_comparisons=32,seed=29,
    revisit=examples,design="Prototype stores the position in the standing weight belief value; weight authority is independent. Overridden _w resolves the shared table, inherited fire performs the native computation.",
    scope="KTN outputs compared with direct-weight KTN. Row positions seeded from the checkpoint."),indent=2))