"""Gate B: production-kernel parity with a failable bar.

Named kernels: (1) float64 pinned accumulation (exact bar: 0.0),
(2) float32 BLAS sgemv tiled vs dense (tiling invariance bar: 0.0),
(3) float32 tiled vs float64 reference (accumulation bar: measured
max diff must be <= the per-vector float32 accumulation error bound
cols * eps32 * sum|w*x|, computed per output row; the bar can fail).

Inputs: 32 seeded uniform vectors + adversarial vectors (zeros,
ones, alternating signs, large magnitude 1e3, tiny 1e-6).

Run: ~/workspace/.fwvenv/bin/python experiments/parity_gate_b.py ~/workspace/sana-data > receipts/gate-b-parity.json
"""
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sana.native_layer import (
    StateAddressedLinear, bf16_codes_to_f32, build_global_table,
    read_safetensors_tensor,
)

TENSOR = "model.language_model.layers.0.mlp.gate_proj.weight"
EPS32 = float(np.finfo(np.float32).eps)

checkpoint = Path(sys.argv[1])
paths = [checkpoint / "model-00001-of-00001.safetensors",
         checkpoint / "model-frozen-shared-kv.safetensors"]
table = build_global_table(paths)
codes = read_safetensors_tensor(paths[0], TENSOR)
rows, cols = codes.shape
layer = StateAddressedLinear.seat(codes, table, tile_rows=64)
dense32 = bf16_codes_to_f32(codes)
dense64 = dense32.astype(np.float64)

rng = np.random.default_rng(29)
vectors = {"seeded_uniform_32": rng.uniform(-1, 1, size=(32, cols)).astype(np.float32)}
vectors["zeros"] = np.zeros((1, cols), dtype=np.float32)
vectors["ones"] = np.ones((1, cols), dtype=np.float32)
vectors["alternating"] = np.where(np.arange(cols) % 2, -1.0, 1.0).astype(np.float32)[None, :]
vectors["large_1e3"] = (rng.uniform(-1, 1, size=(4, cols)) * 1e3).astype(np.float32)
vectors["tiny_1e-6"] = (rng.uniform(-1, 1, size=(4, cols)) * 1e-6).astype(np.float32)

results = {}
all_pass = True
for name, xs in vectors.items():
    max_f64 = 0.0
    max_tiling = 0.0
    worst_ratio = 0.0  # diff / bound; bar: <= 1.0
    for x in xs:
        y64_tiled = layer.forward(x, accumulation="float64")
        y64_dense = dense64 @ x.astype(np.float64)
        max_f64 = max(max_f64, float(np.abs(y64_tiled - y64_dense).max()))
        y32_tiled = layer.forward(x, accumulation="float32")
        y32_dense = dense32 @ x
        max_tiling = max(max_tiling, float(np.abs(y32_tiled - y32_dense).max()))
        # Accumulation bound per row: cols * eps * sum_j |w_ij * x_j|
        # (standard sequential-summation bound, generous for BLAS).
        bound = cols * EPS32 * (np.abs(dense64) @ np.abs(x.astype(np.float64)))
        diff = np.abs(y32_tiled.astype(np.float64) - y64_dense)
        ratio = float((diff / np.maximum(bound, 1e-300)).max())
        worst_ratio = max(worst_ratio, ratio)
    ok = (max_f64 == 0.0) and (max_tiling == 0.0) and (worst_ratio <= 1.0)
    all_pass &= ok
    results[name] = {
        "vectors": int(len(xs)),
        "float64_max_abs_diff": max_f64,
        "float32_tiling_max_abs_diff": max_tiling,
        "float32_vs_f64_worst_diff_over_bound": worst_ratio,
        "pass": bool(ok),
    }

receipt = {
    "gate": "B production-kernel parity",
    "tensor": TENSOR,
    "kernels": {
        "float64_pinned": "tiled float64 matvec vs dense float64 matvec; bar: exact 0.0",
        "float32_blas": "numpy BLAS sgemv per tile vs dense sgemv; bar: exact 0.0 (tiling invariance)",
        "float32_vs_f64": "float32 tiled vs float64 reference; bar: max diff <= cols*eps32*sum|w*x| per row",
    },
    "environment": {"interpreter": sys.executable,
                    "python_version": sys.version.split()[0],
                    "numpy_version": np.__version__,
                    "platform": platform.platform()},
    "results": results,
    "pass": bool(all_pass),
}
print(json.dumps(receipt, indent=2))
sys.exit(0 if all_pass else 1)
