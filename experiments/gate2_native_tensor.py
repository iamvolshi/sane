"""Gate 2: native tensor proof + state representation accounting.

Spec: docs/native-integration-math.md. Tensor: gate_proj [6144, 1536].
Resolve weights from standing states (ticks) in 64-row tiles, run the
original linear operation per tile, compare against direct dense
computation. Then measure state representation sizes with exact
reconstruction verified.

Run: python experiments/gate2_native_tensor.py CHECKPOINT_DIR > receipts/gate2-receipt.json
"""
import hashlib
import json
import math
import struct
import sys
from pathlib import Path

import numpy as np

TENSOR = "model.language_model.layers.0.mlp.gate_proj.weight"
PINS = {
    "model-00001-of-00001.safetensors": "c6781838e60447855dd8e56f5de8f887d7a574c1ed411b91a59306481f7c1ee9",
    "model-frozen-shared-kv.safetensors": "d2bc44c8d46c59de46f8a6c8ecd1db734a7292e812e14cd066b478352b52148e",
}
TILE_ROWS = 64
SEED = 29
N_VECTORS = 8
FULL_N = 5123178979
FULL_D = 16633

checkpoint = Path(sys.argv[1])

present = np.zeros(65536, dtype=bool)
tensor_codes = None
for filename, pin in PINS.items():
    path = checkpoint / filename
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != pin:
            raise ValueError(f"Source hash mismatch: {filename}")
        f.seek(0)
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len))
    for name, spec in header.items():
        if name == "__metadata__":
            continue
        assert spec["dtype"] == "BF16"
        start, end = spec["data_offsets"]
        codes = np.memmap(path, dtype="<u2", mode="r",
                          offset=8 + header_len + start, shape=(end - start) // 2)
        for offset in range(0, codes.size, 4_000_000):
            present |= np.bincount(codes[offset:offset + 4_000_000],
                                    minlength=65536) > 0
        if name == TENSOR:
            tensor_codes = np.array(codes).reshape(spec["shape"]).copy()
            shape = spec["shape"]

table = np.flatnonzero(present).astype(np.uint16)
assert len(table) == FULL_D, len(table)
rank_of_code = np.zeros(65536, dtype=np.int32)
rank_of_code[table] = np.arange(1, len(table) + 1)  # tick = rank (1-based)
ticks = rank_of_code[tensor_codes]  # standing states, [6144, 1536]
table_f32 = (table.astype(np.uint32) << 16).view(np.float32)

rows, cols = tensor_codes.shape
n_weights = rows * cols

# --- Native tensor proof: resolve in 64-row tiles, original linear op ---
rng = np.random.default_rng(SEED)
xs = rng.uniform(-1, 1, size=(N_VECTORS, cols)).astype(np.float32)

dense_f32 = (tensor_codes.astype(np.uint32) << 16).view(np.float32)

def linear_f64(W, x):
    """Pinned accumulation: float64, sequential over input dim."""
    out = np.empty(W.shape[0], dtype=np.float64)
    for i in range(W.shape[0]):
        acc = 0.0
        row = W[i]
        for j in range(W.shape[1]):
            acc += float(row[j]) * float(x[j])
        out[i] = acc
    return out

bit_mismatches = 0
tile_bf16_bytes = 0
tile_f32_bytes = 0
max_diff_tiled_vs_dense_f64 = 0.0
exact_f64 = True
max_diff_blas_variant = 0.0
for v in range(N_VECTORS):
    y_dense = linear_f64(dense_f32, xs[v])
    y_tiled = np.empty(rows, dtype=np.float64)
    for r0 in range(0, rows, TILE_ROWS):
        tile_ticks = ticks[r0:r0 + TILE_ROWS]
        tile_codes = table[tile_ticks - 1]  # resolve w = T[k-1]
        bit_mismatches += int((tile_codes != tensor_codes[r0:r0 + TILE_ROWS]).sum())
        tile_bf16_bytes = tile_codes.nbytes
        tile_f32 = (tile_codes.astype(np.uint32) << 16).view(np.float32)
        tile_f32_bytes = tile_f32.nbytes
        y_tiled[r0:r0 + TILE_ROWS] = linear_f64(tile_f32, xs[v])
    d = float(np.abs(y_tiled - y_dense).max())
    max_diff_tiled_vs_dense_f64 = max(max_diff_tiled_vs_dense_f64, d)
    exact_f64 = exact_f64 and bool((y_tiled == y_dense).all())
    # Variant, labeled: numpy BLAS matmul (float32) tiled vs dense.
    y_blas_dense = dense_f32 @ xs[v]
    y_blas_tiled = np.empty(rows, dtype=np.float32)
    for r0 in range(0, rows, TILE_ROWS):
        tile_f32 = (table[ticks[r0:r0 + TILE_ROWS] - 1].astype(np.uint32) << 16).view(np.float32)
        y_blas_tiled[r0:r0 + TILE_ROWS] = tile_f32 @ xs[v]
    max_diff_blas_variant = max(
        max_diff_blas_variant,
        float(np.abs(y_blas_tiled.astype(np.float64) - y_blas_dense.astype(np.float64)).max()))

# --- State representation accounting (measured on gate_proj states) ---
def pack_bits(values, width):
    """Pack integer values at fixed bit width; return serialized bytes."""
    bits = np.zeros(len(values) * width, dtype=np.uint8)
    v = values.astype(np.uint64)
    for b in range(width):
        bits[b::width] = ((v >> (width - 1 - b)) & 1).astype(np.uint8)
    return np.packbits(bits).tobytes()

ranks = (ticks - 1).ravel().astype(np.uint64)
table_bytes = len(table) * 2

packed15 = pack_bits(ranks, 15)
naive15_total = len(packed15) + table_bytes
packed17 = pack_bits(ticks.ravel().astype(np.uint64), 17)
naive17_total = len(packed17) + table_bytes

# Marginal entropy of gate_proj codes (measured).
counts = np.bincount(tensor_codes.ravel(), minlength=65536)
p = counts[counts > 0] / n_weights
entropy_bits = float(-(p * np.log2(p)).sum())

# Structured: block-64 shared patterns over ticks, exact reconstruction.
def structured(block):
    blocks = ticks.reshape(rows, cols // block, block).reshape(-1, block)
    # Hash each block row to find exact-shared patterns.
    view = np.ascontiguousarray(blocks).view(
        np.dtype((np.void, blocks.dtype.itemsize * block))).ravel()
    uniq, inverse = np.unique(view, return_inverse=True)
    n_patterns = len(uniq)
    pattern_ticks = np.frombuffer(uniq.tobytes(), dtype=np.int32).reshape(n_patterns, block)
    ptr_bits = max(1, math.ceil(math.log2(n_patterns)))
    pattern_bytes = len(pack_bits((pattern_ticks - 1).ravel().astype(np.uint64), 15))
    ptr_bytes = len(pack_bits(inverse.astype(np.uint64), ptr_bits))
    total = pattern_bytes + ptr_bytes + table_bytes
    # Exact reconstruction check.
    rebuilt = pattern_ticks[inverse].reshape(rows, cols)
    exact = bool((rebuilt == ticks).all())
    return {
        "block": block,
        "blocks_total": int(blocks.shape[0]),
        "unique_patterns": int(n_patterns),
        "pointer_bits": int(ptr_bits),
        "pattern_table_bytes": int(pattern_bytes),
        "pointer_stream_bytes": int(ptr_bytes),
        "table_bytes": int(table_bytes),
        "total_bytes": int(total),
        "effective_bits_per_weight": total * 8 / n_weights,
        "exact_reconstruction": exact,
    }

structured64 = structured(64)
structured32 = structured(32)
structured16 = structured(16)

# Delta variant: block = base tick (15b) + signed deltas packed at fixed width.
def delta_variant(block):
    blocks = ticks.reshape(rows, cols // block, block).reshape(-1, block).astype(np.int64)
    base = blocks[:, 0]
    deltas = blocks - base[:, None]
    max_abs = int(np.abs(deltas).max())
    width = max(1, math.ceil(math.log2(2 * max_abs + 1)))
    total = (len(pack_bits((base - 1).astype(np.uint64), 15))
             + len(pack_bits((deltas + max_abs).ravel().astype(np.uint64), width))
             + table_bytes)
    rebuilt = (base[:, None] + deltas).reshape(rows, cols)
    return {
        "block": block, "delta_width_bits": int(width), "max_abs_delta": max_abs,
        "total_bytes": int(total),
        "effective_bits_per_weight": total * 8 / n_weights,
        "exact_reconstruction": bool((rebuilt == ticks).all()),
    }

delta64 = delta_variant(64)

# Entropy-coding arm (measured, exact): zlib over the packed rank stream
# and over raw uint16 codes. Decompression is verified byte-exact.
import zlib

def zlib_arm(data_bytes, label):
    comp = zlib.compress(data_bytes, level=9)
    exact = zlib.decompress(comp) == data_bytes
    total = len(comp) + table_bytes
    return {
        "input": label,
        "compressed_bytes": len(comp),
        "total_bytes": int(total),
        "effective_bits_per_weight": total * 8 / n_weights,
        "exact_reconstruction": bool(exact),
    }

zlib_ranks = zlib_arm(packed15, "15-bit packed rank stream")
zlib_codes = zlib_arm(tensor_codes.astype("<u2").tobytes(), "raw uint16 BF16 codes")

# Full-model projections (arithmetic shown; labeled projection, not measured).
def project(total_bytes_gate):
    return total_bytes_gate * FULL_N / n_weights

receipt = {
    "gate": 2,
    "spec": "docs/native-integration-math.md",
    "tensor": TENSOR,
    "shape": shape,
    "weights": int(n_weights),
    "source_sha256": PINS,
    "distinct_bf16_global": int(len(table)),
    "native_tensor_proof": {
        "tile_rows": TILE_ROWS,
        "tiles": rows // TILE_ROWS,
        "resolved_bf16_bit_mismatches": int(bit_mismatches),
        "bf16_bits_exact": bit_mismatches == 0,
        "vectors": N_VECTORS,
        "seed": SEED,
        "generator": "numpy.random.default_rng(29).uniform(-1,1) -> float32",
        "accumulation": "float64 sequential over input dim, identical order tiled and dense",
        "output_max_abs_diff": max_diff_tiled_vs_dense_f64,
        "output_exact_equality": exact_f64,
        "blas_float32_variant_max_abs_diff": max_diff_blas_variant,
        "dense_bf16_bytes": int(rows * cols * 2),
        "tile_bf16_workspace_bytes_measured": int(tile_bf16_bytes),
        "tile_f32_workspace_bytes_measured": int(tile_f32_bytes),
        "note": "Tile workspace reduction is temporary workspace only; algebraic equivalence is not floating-point parity in general. Under the pinned accumulation the tiled and dense outputs are compared exactly above; the BLAS variant diff is reported separately.",
    },
    "state_accounting_measured_gate_proj": {
        "marginal_entropy_bits_per_weight": entropy_bits,
        "table_bytes": int(table_bytes),
        "naive_15bit_rank_stream": {
            "packed_bytes": int(len(packed15)), "total_bytes": int(naive15_total),
            "effective_bits_per_weight": naive15_total * 8 / n_weights,
        },
        "naive_17bit_tick_stream": {
            "packed_bytes": int(len(packed17)), "total_bytes": int(naive17_total),
            "effective_bits_per_weight": naive17_total * 8 / n_weights,
        },
        "structured_block64": structured64,
        "structured_block32": structured32,
        "structured_block16": structured16,
        "delta_block64": delta64,
        "zlib_packed_ranks": zlib_ranks,
        "zlib_raw_codes": zlib_codes,
        "finding": "Exact block-pattern sharing on tick states measured zero shared patterns at blocks 16/32/64 (every block unique); tick deltas need the full 15-bit width. Entropy coding is the only measured reduction so far and lands near the marginal entropy, far from the 0.16 bits/weight target. Structure beyond marginal statistics is unproven on this tensor at these block sizes.",
        "target_99pct": {
            "full_model_budget_bytes": 102463579,
            "effective_bits_per_weight_max": 0.16,
            "gate_proj_budget_bytes_at_same_ratio": int(n_weights * 2 * 0.01),
        },
    },
    "full_model_projections": {
        "kind": "projection with arithmetic shown; gate_proj ratios scaled by N_full/N_gate. Not a measurement.",
        "N_full": FULL_N,
        "naive_15bit_bytes": int(FULL_N * 15 / 8) + table_bytes,
        "naive_17bit_bytes": int(FULL_N * 17 / 8) + table_bytes,
        "structured_block64_scaled_bytes": int(project(structured64["total_bytes"])),
        "delta_block64_scaled_bytes": int(project(delta64["total_bytes"])),
        "budget_99pct_bytes": 102463579,
    },
}
print(json.dumps(receipt, indent=2))
