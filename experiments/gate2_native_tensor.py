"""Spec Gate 2: native tensor proof + state representation accounting.

Spec: docs/native-integration-math.md, Gate 2 (native tensor proof:
exact resolved BF16 bits and actual operator outputs compared).
Tensor: gate_proj [6144, 1536].

Scope, stated plainly: this is the numpy tensor proof. Ticks here are
derived from checkpoint codes by table rank; resolution is by table
lookup w = T[k-1]. No KTNeuron, KRecord, authority, or scar takes
part in this path, and no standing beliefs are seated at tensor
scale. Standing-belief seating is demonstrated by Gate 1's
PositionNeuron path (single neuron and one 1,536-wide neuron row);
the native layer integration path with KRecord seating at tensor
scale remains open (Darren's objective 2 is not yet met).

Accounting follows the spec formula
M_SANA = M_state + M_table + M_record + M_metadata. Every serialized
arm is decoded back to ticks and codes and asserted equal to the
tensor's codes. Record bytes are measured on a KRecord seating
sample (64 rows spread across the tensor plus constant-tick
extremes) and extrapolated as a sample estimate with min/mean/max
bytes-per-state stated; metadata bytes are the serialized manifest
actually produced.

Accumulation variants: the BLAS chunked-partials figure is
environment-specific (BLAS build), so the receipt records the
interpreter, numpy version, and BLAS configuration, and a
BLAS-independent sequential-float32 chunked-partials variant carries
the sensitivity claim. Canonical environment: the fwvenv
interpreter below.

Run: ~/workspace/.fwvenv/bin/python experiments/gate2_native_tensor.py CHECKPOINT_DIR [KTN_CHECKOUT] > receipts/gate2-receipt.json
"""
import contextlib
import hashlib
import io
import json
import math
import platform
import struct
import sys
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sana.packing import codes_from_ticks, pack_bits, ticks_from_codes, unpack_bits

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
GRID = 100_000

checkpoint = Path(sys.argv[1])
ktn_checkout = Path(sys.argv[2]) if len(sys.argv) > 2 else Path.home() / "workspace/kt-neuron-repo"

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
table_hash = hashlib.sha256(table.astype("<u2").tobytes()).hexdigest()
# Raises on any unmapped code; tick 0 is never emitted (B5b).
ticks = ticks_from_codes(table, tensor_codes)
assert int(ticks.min()) >= 1
table_f32 = (table.astype(np.uint32) << 16).view(np.float32)

rows, cols = tensor_codes.shape
n_weights = rows * cols
table_bytes = len(table) * 2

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

# Bit-mismatch count measured ONCE over all weights (B5a: the previous
# version accumulated inside the vector loop, counting 8x comparisons).
resolved_all = codes_from_ticks(table, ticks)
bit_mismatches = int((resolved_all != tensor_codes).sum())
bit_comparisons = int(n_weights)

tile_bf16_bytes = 0
tile_f32_bytes = 0
max_diff_tiled_vs_dense_f64 = 0.0
exact_f64 = True
max_diff_blas_tiling = 0.0
max_diff_chunked_f32 = 0.0
max_diff_chunked_f32_sequential = 0.0
max_diff_bf16_accum = 0.0

def chunked_sequential_f32(W, x, chunk=384):
    """BLAS-independent chunked partials: sequential float32
    accumulation within each chunk (input-dim order, vectorized over
    rows), partials summed pairwise in float32. Elementwise float32
    add/multiply are IEEE-deterministic, so this figure does not
    depend on the BLAS build (Cain delta D1)."""
    partials = []
    for c in range(0, W.shape[1], chunk):
        acc = np.zeros(W.shape[0], dtype=np.float32)
        for j in range(c, min(c + chunk, W.shape[1])):
            acc = acc + W[:, j] * x[j]
        partials.append(acc)
    return (partials[0] + partials[1]) + (partials[2] + partials[3])

def bf16_round(values_f32):
    """Round float32 values to BF16 (round-to-nearest-even), back to f32."""
    u = values_f32.astype(np.float32).view(np.uint32).astype(np.uint64)
    rounded = ((u + 0x7FFF + ((u >> 16) & 1)) & ~np.uint64(0xFFFF)).astype(np.uint32)
    return rounded.view(np.float32)

for v in range(N_VECTORS):
    x = xs[v]
    y_ref = linear_f64(dense_f32, x)  # float64 sequential reference
    y_tiled = np.empty(rows, dtype=np.float64)
    for r0 in range(0, rows, TILE_ROWS):
        tile_codes = codes_from_ticks(table, ticks[r0:r0 + TILE_ROWS])
        tile_bf16_bytes = tile_codes.nbytes
        tile_f32 = (tile_codes.astype(np.uint32) << 16).view(np.float32)
        tile_f32_bytes = tile_f32.nbytes
        y_tiled[r0:r0 + TILE_ROWS] = linear_f64(tile_f32, x)
    d = float(np.abs(y_tiled - y_ref).max())
    max_diff_tiled_vs_dense_f64 = max(max_diff_tiled_vs_dense_f64, d)
    exact_f64 = exact_f64 and bool((y_tiled == y_ref).all())

    # Tiling-invariance check (labeled as such): float32 BLAS sgemv is
    # per-row, so tiling cannot change it; 0.0 here proves tiling
    # invariance only, nothing about accumulation parity.
    y_blas_dense = dense_f32 @ x
    y_blas_tiled = np.empty(rows, dtype=np.float32)
    for r0 in range(0, rows, TILE_ROWS):
        tile_f32 = (codes_from_ticks(table, ticks[r0:r0 + TILE_ROWS]).astype(np.uint32) << 16).view(np.float32)
        y_blas_tiled[r0:r0 + TILE_ROWS] = tile_f32 @ x
    max_diff_blas_tiling = max(
        max_diff_blas_tiling,
        float(np.abs(y_blas_tiled.astype(np.float64) - y_blas_dense.astype(np.float64)).max()))

    # Split-accumulation variant (i): 4 chunks of 384, float32 partials
    # summed pairwise in float32. Compared against the f64 reference.
    # The @ partials go through BLAS, so this figure is
    # environment-specific; the receipt records the environment and
    # variant (i-b) below carries the implementation-independent leg.
    partials = [dense_f32[:, c:c + 384] @ x[c:c + 384] for c in range(0, cols, 384)]
    y_chunked = (partials[0] + partials[1]) + (partials[2] + partials[3])
    max_diff_chunked_f32 = max(
        max_diff_chunked_f32,
        float(np.abs(y_chunked.astype(np.float64) - y_ref).max()))

    # Split-accumulation variant (i-b): same chunking, sequential
    # float32 accumulation within chunks (no BLAS). Deterministic
    # across interpreters/BLAS builds.
    y_chunked_seq = chunked_sequential_f32(dense_f32, x)
    max_diff_chunked_f32_sequential = max(
        max_diff_chunked_f32_sequential,
        float(np.abs(y_chunked_seq.astype(np.float64) - y_ref).max()))

    # Split-accumulation variant (ii): BF16-rounded accumulation.
    # Running sum rounded to BF16 after every step (stated choice).
    products = dense_f32 * x  # float32 products, [rows, cols]
    acc = np.zeros(rows, dtype=np.float32)
    for j in range(cols):
        acc = bf16_round(acc + products[:, j])
    max_diff_bf16_accum = max(
        max_diff_bf16_accum,
        float(np.abs(acc.astype(np.float64) - y_ref).max()))

# --- Record + metadata accounting (B3, D3) ---
# Sample estimate, not a bound: seat 64 rows spread across the tensor
# plus constant-tick extremes through the real KRecord path (KTNeuron
# birth beliefs replaced by tick positions at authority 0.8, source
# "checkpoint", mirroring Gate 1's seating). Per-row serialized
# bytes vary with the tick values (JSON float rendering), so the
# receipt reports min/mean/max bytes-per-state; the gate_proj figure
# is a mean-based estimate with a max-based upper figure beside it.
sys.path.insert(0, str(ktn_checkout.resolve()))
from kt_neuron.neuron import KTNeuron

def seat_row(row_ticks):
    neuron = KTNeuron(cols)
    neuron.rec.grid = 1 / GRID
    for j in range(cols):
        status, _ = neuron.rec.replace(
            f"w{j}", int(row_ticks[j]) / GRID, 0.8, "checkpoint")
        assert status == "seated", status
    status, _ = neuron.rec.replace("b", 0.25, 0.8, "bias")
    assert status == "seated", status
    assert neuron.verify().startswith("OK")
    full = len(json.dumps(neuron.rec.rows, sort_keys=True).encode())
    standing = len(json.dumps(
        [r for r in neuron.rec.rows if r["k_end"] is None],
        sort_keys=True).encode())
    return full, standing, len(neuron.rec.rows)

sample_row_indices = sorted({round(i * (rows - 1) / 63) for i in range(64)})
extremes = {
    "constant_tick_1": np.full(cols, 1, dtype=np.int64),
    "constant_tick_8320": np.full(cols, 8320, dtype=np.int64),
    "constant_tick_16633": np.full(cols, FULL_D, dtype=np.int64),
    "alternating_1_16633": np.where(
        np.arange(cols) % 2 == 0, 1, FULL_D).astype(np.int64),
}

per_row = []
for idx in sample_row_indices:
    full, standing, n_rows_rec = seat_row(ticks[idx])
    per_row.append({"row": int(idx), "full_record_json_bytes": int(full),
                    "standing_rows_json_bytes": int(standing),
                    "record_rows_total": int(n_rows_rec)})
for name, ext_ticks in extremes.items():
    full, standing, n_rows_rec = seat_row(ext_ticks)
    per_row.append({"row": name, "full_record_json_bytes": int(full),
                    "standing_rows_json_bytes": int(standing),
                    "record_rows_total": int(n_rows_rec)})

def bps_stats(rows_subset, key):
    vals = [r[key] / cols for r in rows_subset]
    return {"min": float(min(vals)), "mean": float(sum(vals) / len(vals)),
            "max": float(max(vals))}

spread_rows = [r for r in per_row if isinstance(r["row"], int)]
extreme_rows = [r for r in per_row if isinstance(r["row"], str)]
bps_full = bps_stats(spread_rows, "full_record_json_bytes")
bps_standing = bps_stats(spread_rows, "standing_rows_json_bytes")
bps_full_extremes = bps_stats(extreme_rows, "full_record_json_bytes")
bps_standing_extremes = bps_stats(extreme_rows, "standing_rows_json_bytes")
record_bytes_per_state_full = bps_full["mean"]
record_bytes_per_state_standing = bps_standing["mean"]
record_gate_proj_full = int(round(bps_full["mean"] * n_weights))
record_gate_proj_full_upper = int(round(bps_full["max"] * n_weights))
record_gate_proj_standing = int(round(bps_standing["mean"] * n_weights))
record_gate_proj_standing_upper = int(round(bps_standing["max"] * n_weights))

manifest = {
    "tensor": TENSOR, "shape": shape, "dtype": "BF16", "grid": GRID,
    "table_sha256": table_hash, "table_entries": int(len(table)),
    "source_sha256": PINS, "tile_rows": TILE_ROWS,
    "state_mapping": "tick = rank of BF16 code in sorted table (1-based); tick 0 reserved unaddressed zero",
}
metadata_bytes = len(json.dumps(manifest, sort_keys=True).encode())

# --- State representation accounting; every arm decoded + verified (B4) ---
def verify_arm(name, decoded_ticks):
    decoded_codes = codes_from_ticks(table, decoded_ticks)
    ok = bool((decoded_codes == tensor_codes).all())
    if not ok:
        raise AssertionError(f"arm {name}: serialized decode does not reproduce tensor codes")
    return True

def arm_totals(state_bytes):
    subtotal = state_bytes + table_bytes
    combined = subtotal + record_gate_proj_full + metadata_bytes
    combined_upper = subtotal + record_gate_proj_full_upper + metadata_bytes
    return {
        "state_bytes": int(state_bytes),
        "table_bytes": int(table_bytes),
        "state_plus_table_bytes": int(subtotal),
        "record_bytes_estimate_full_record_mean_based": int(record_gate_proj_full),
        "record_bytes_upper_full_record_max_based": int(record_gate_proj_full_upper),
        "metadata_bytes": int(metadata_bytes),
        "combined_total_bytes_estimate": int(combined),
        "combined_total_bytes_upper": int(combined_upper),
        "effective_bits_per_weight_state_plus_table": subtotal * 8 / n_weights,
        "effective_bits_per_weight_combined_estimate": combined * 8 / n_weights,
        "effective_bits_per_weight_combined_upper": combined_upper * 8 / n_weights,
    }

ranks = (ticks - 1).ravel().astype(np.uint64)

packed15 = pack_bits(ranks, 15)
dec15 = unpack_bits(packed15, 15, n_weights).reshape(rows, cols) + 1
naive15 = {**arm_totals(len(packed15)), "packed_bytes": int(len(packed15)),
           "serialized_decode_verified": verify_arm("naive15", dec15)}

packed17 = pack_bits(ticks.ravel().astype(np.uint64), 17)
dec17 = unpack_bits(packed17, 17, n_weights).reshape(rows, cols)
naive17 = {**arm_totals(len(packed17)), "packed_bytes": int(len(packed17)),
           "serialized_decode_verified": verify_arm("naive17", dec17)}

counts = np.bincount(tensor_codes.ravel(), minlength=65536)
p = counts[counts > 0] / n_weights
entropy_bits = float(-(p * np.log2(p)).sum())

def structured(block):
    blocks = ticks.reshape(rows, cols // block, block).reshape(-1, block)
    view = np.ascontiguousarray(blocks).view(
        np.dtype((np.void, blocks.dtype.itemsize * block))).ravel()
    uniq, inverse = np.unique(view, return_inverse=True)
    n_patterns = len(uniq)
    pattern_ticks = np.frombuffer(uniq.tobytes(), dtype=np.int32).reshape(n_patterns, block)
    ptr_bits = max(1, math.ceil(math.log2(n_patterns)))
    pattern_stream = pack_bits((pattern_ticks - 1).ravel().astype(np.uint64), 15)
    ptr_stream = pack_bits(inverse.astype(np.uint64), ptr_bits)
    # Decode from the serialized bytes, not from in-memory arrays.
    dec_patterns = unpack_bits(pattern_stream, 15, n_patterns * block).reshape(n_patterns, block) + 1
    dec_inverse = unpack_bits(ptr_stream, ptr_bits, blocks.shape[0])
    rebuilt = dec_patterns[dec_inverse].reshape(rows, cols)
    return {
        "block": block,
        "blocks_total": int(blocks.shape[0]),
        "unique_patterns": int(n_patterns),
        "pointer_bits": int(ptr_bits),
        "pattern_table_bytes": int(len(pattern_stream)),
        "pointer_stream_bytes": int(len(ptr_stream)),
        **arm_totals(len(pattern_stream) + len(ptr_stream)),
        "serialized_decode_verified": verify_arm(f"structured{block}", rebuilt),
    }

structured64 = structured(64)
structured32 = structured(32)
structured16 = structured(16)

def delta_variant(block):
    blocks = ticks.reshape(rows, cols // block, block).reshape(-1, block).astype(np.int64)
    base = blocks[:, 0]
    deltas = blocks - base[:, None]
    max_abs = int(np.abs(deltas).max())
    width = max(1, math.ceil(math.log2(2 * max_abs + 1)))
    base_stream = pack_bits((base - 1).astype(np.uint64), 15)
    delta_stream = pack_bits((deltas + max_abs).ravel().astype(np.uint64), width)
    dec_base = unpack_bits(base_stream, 15, blocks.shape[0]) + 1
    dec_deltas = unpack_bits(delta_stream, width, deltas.size).reshape(blocks.shape) - max_abs
    rebuilt = (dec_base[:, None] + dec_deltas).reshape(rows, cols)
    return {
        "block": block, "delta_width_bits": int(width), "max_abs_delta": max_abs,
        "base_stream_bytes": int(len(base_stream)),
        "delta_stream_bytes": int(len(delta_stream)),
        **arm_totals(len(base_stream) + len(delta_stream)),
        "serialized_decode_verified": verify_arm(f"delta{block}", rebuilt),
    }

delta64 = delta_variant(64)

def zlib_arm(data_bytes, label, decode_to_ticks):
    comp = zlib.compress(data_bytes, level=9)
    raw = zlib.decompress(comp)
    if raw != data_bytes:
        raise AssertionError(f"zlib arm {label}: decompression not byte-exact")
    return {
        "input": label,
        "compressed_bytes": int(len(comp)),
        **arm_totals(len(comp)),
        "serialized_decode_verified": verify_arm(f"zlib:{label}", decode_to_ticks(raw)),
    }

zlib_ranks = zlib_arm(
    packed15, "15-bit packed rank stream",
    lambda raw: unpack_bits(raw, 15, n_weights).reshape(rows, cols) + 1)
zlib_codes = zlib_arm(
    tensor_codes.astype("<u2").tobytes(), "raw uint16 BF16 codes",
    lambda raw: ticks_from_codes(
        table, np.frombuffer(raw, dtype="<u2").reshape(rows, cols)))

def project(total_bytes_gate):
    return math.ceil(total_bytes_gate * FULL_N / n_weights)

def ceil_bits(n_values, bits):
    return -(-n_values * bits // 8)

_blas_buf = io.StringIO()
with contextlib.redirect_stdout(_blas_buf):
    np.show_config()
environment = {
    "interpreter": sys.executable,
    "python_version": sys.version.split()[0],
    "numpy_version": np.__version__,
    "platform": platform.platform(),
    "blas_config": _blas_buf.getvalue().strip(),
    "canonical_command": "~/workspace/.fwvenv/bin/python experiments/gate2_native_tensor.py CHECKPOINT_DIR [KTN_CHECKOUT] > receipts/gate2-receipt.json",
    "note": "The BLAS chunked-partials figure depends on this environment (fwvenv numpy 2.5.5 reproduces the receipt; system numpy 1.26.4 reads a different BLAS figure). The sequential-float32 chunked variant is BLAS-independent and carries the sensitivity claim.",
}

receipt = {
    "environment": environment,
    "gate": "spec Gate 2 (native tensor proof); README layer-path gate remains open",
    "spec": "docs/native-integration-math.md",
    "tensor": TENSOR,
    "shape": shape,
    "weights": int(n_weights),
    "source_sha256": PINS,
    "distinct_bf16_global": int(len(table)),
    "table_sha256": table_hash,
    "native_tensor_proof": {
        "path": "numpy tensor proof: ticks derived from codes by table rank, resolution w=T[k-1]; no KTNeuron/KRecord/authority/scar in this path",
        "tile_rows": TILE_ROWS,
        "tiles": rows // TILE_ROWS,
        "resolved_bf16_bit_mismatches": bit_mismatches,
        "bit_comparisons": bit_comparisons,
        "bf16_bits_exact": bit_mismatches == 0,
        "vectors": N_VECTORS,
        "seed": SEED,
        "generator": "numpy.random.default_rng(29).uniform(-1,1) -> float32",
        "accumulation": "float64 sequential over input dim, identical order tiled and dense",
        "output_max_abs_diff": max_diff_tiled_vs_dense_f64,
        "output_exact_equality": exact_f64,
        "blas_float32_tiling_invariance_check_max_abs_diff": max_diff_blas_tiling,
        "chunked_float32_partials_max_abs_diff_vs_f64_ref": max_diff_chunked_f32,
        "chunked_float32_partials_environment_note": "BLAS @ partials (4 chunks of 384, pairwise float32 sum); environment-specific, see top-level environment block. System numpy 1.26.4 reads 1.7047e-06 for this variant (Cain delta D1).",
        "chunked_float32_partials_sequential_max_abs_diff_vs_f64_ref": max_diff_chunked_f32_sequential,
        "chunked_float32_partials_sequential_method": "BLAS-independent leg: sequential float32 accumulation within each 384-wide chunk (input-dim order), partials summed pairwise in float32; identical under fwvenv and system interpreters (verified round 5)",
        "bf16_rounded_accumulation_max_abs_diff_vs_f64_ref": max_diff_bf16_accum,
        "bf16_accumulation_choice": "running sum rounded to BF16 (round-to-nearest-even) after every step",
        "dense_bf16_bytes": int(rows * cols * 2),
        "tile_bf16_workspace_bytes_measured": int(tile_bf16_bytes),
        "tile_f32_workspace_bytes_measured": int(tile_f32_bytes),
        "note": "Tile workspace reduction is temporary workspace only. The 0.0 tiled-vs-dense result holds under the pinned float64 sequential accumulation; it is not floating-point parity for production kernels. Accumulation sensitivity is measured by the chunked-float32 and BF16-rounded variants above. The BLAS figure is a tiling-invariance check (per-row sgemv cannot change under row tiling), not parity evidence.",
    },
    "record_metadata_accounting": {
        "formula": "M_SANA = M_state + M_table + M_record + M_metadata",
        "record_sample": {
            "sample": "68 seatings of 1536 states each through KTNeuron/KRecord (birth beliefs replaced at authority 0.8, source 'checkpoint', bias seated, record verify() OK): 64 rows spread across gate_proj (indices round(i*6143/63)) plus 4 constant-tick extremes (all tick 1, all 8320, all 16633, alternating 1/16633)",
            "sampled_rows": per_row,
            "bytes_per_state_full_record_spread_rows": bps_full,
            "bytes_per_state_standing_only_spread_rows": bps_standing,
            "bytes_per_state_full_record_extremes": bps_full_extremes,
            "bytes_per_state_standing_only_extremes": bps_standing_extremes,
            "gate_proj_record_bytes_estimate_full_mean_based": int(record_gate_proj_full),
            "gate_proj_record_bytes_upper_full_max_based": int(record_gate_proj_full_upper),
            "gate_proj_record_bytes_estimate_standing_mean_based": int(record_gate_proj_standing),
            "gate_proj_record_bytes_upper_standing_max_based": int(record_gate_proj_standing_upper),
            "extrapolation": "Sample estimate, not a bound: spread-row mean bytes_per_state x 9437184 weights, spread-row max as the upper end of the sampled range; constant-tick extremes reported separately as a range check and excluded from the estimate. Measured variance under this seating protocol is small (spread rows span about 0.04 B/state full-record; extremes span about 2 B/state, below row 0 at the low end). Cain's delta seating reported larger variance (up to +23 B/state on sampled rows, +174 B/state on constant-tick rows, about 1.07 MB / 0.014% above the row-0 extrapolation); that variance was not reproduced under the round-2 seating protocol used here, so the estimate is stated on this sample and protocol only. Tensor-scale record design (shared entries, pattern-level records) is open layer work and could change this by orders of magnitude; the sample measurements are what is claimed.",
        },
        "metadata": {
            "manifest": manifest,
            "metadata_bytes": int(metadata_bytes),
        },
    },
    "state_accounting_measured_gate_proj": {
        "marginal_entropy_bits_per_weight": entropy_bits,
        "table_bytes": int(table_bytes),
        "naive_15bit_rank_stream": naive15,
        "naive_17bit_tick_stream": naive17,
        "structured_block64": structured64,
        "structured_block32": structured32,
        "structured_block16": structured16,
        "delta_block64": delta64,
        "zlib_packed_ranks": zlib_ranks,
        "zlib_raw_codes": zlib_codes,
        "finding": "Measured structure on this tensor: exact block-pattern sharing on tick states measured zero shared patterns at blocks 16/32/64 (every block unique); tick deltas need the full 15-bit width. Entropy coding is the only measured reduction so far (12.75 bits/weight state+table on raw codes) and lands near the marginal entropy. Record bytes under the current KRecord JSON form dominate every combined total; tensor-scale record design is the open cost, stated as measured sample plus labeled extrapolation. Size is reported as measured structure; the 0.16 bits/weight figure from Darren's Dec 3 toy nets came from a model where about 2,000 weights carried 99.9% of the traffic and is not a Nemotron expectation (Darren, Dec 8, 8:21 PM EST).",
        "reference_ratio_99pct": {
            "kind": "arithmetic reference only (1% of BF16 bytes), not a chased target",
            "full_model_budget_bytes": 102463579,
            "effective_bits_per_weight_max": 0.16,
            "gate_proj_budget_bytes_at_same_ratio": int(n_weights * 2 * 0.01),
        },
    },
    "full_model_projections": {
        "kind": "projection with arithmetic shown; gate_proj ratios scaled by N_full/N_gate, byte counts ceilinged. Not a measurement.",
        "N_full": FULL_N,
        "naive_15bit_state_plus_table_bytes": ceil_bits(FULL_N, 15) + table_bytes,
        "naive_17bit_state_plus_table_bytes": ceil_bits(FULL_N, 17) + table_bytes,
        "record_bytes_estimate_full_record_mean_based": int(round(record_bytes_per_state_full * FULL_N)),
        "record_bytes_upper_full_record_max_based": int(round(bps_full["max"] * FULL_N)),
        "structured_block64_scaled_bytes": project(structured64["state_plus_table_bytes"]),
        "delta_block64_scaled_bytes": project(delta64["state_plus_table_bytes"]),
        "budget_99pct_bytes": 102463579,
    },
}
print(json.dumps(receipt, indent=2))
