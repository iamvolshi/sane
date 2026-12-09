"""Build slice 1 tests: native state-addressed layer.

Discrimination: the resolution check must FAIL on a corrupted state
(pre-fix discrimination proof pattern: a check that cannot fail is
not a check).
"""
import numpy as np
import pytest

from sana.native_layer import StateAddressedLinear

TABLE = np.array([0x0000, 0x3F80, 0x4000, 0x4040, 0xBF80, 0xC000], dtype=np.uint16)


def small_codes():
    rng = np.random.default_rng(7)
    return TABLE[rng.integers(0, len(TABLE), size=(130, 37))].astype(np.uint16)


def test_resolution_exact():
    codes = small_codes()
    layer = StateAddressedLinear.seat(codes, TABLE, tile_rows=64)
    assert layer.verify_resolution(codes) == 0


def test_forward_matches_dense_float64():
    codes = small_codes()
    layer = StateAddressedLinear.seat(codes, TABLE, tile_rows=64)
    dense = (codes.astype(np.uint32) << 16).view(np.float32)
    x = np.random.default_rng(3).uniform(-1, 1, size=37).astype(np.float32)
    y_tiled = layer.forward(x, accumulation="float64")
    y_dense = dense.astype(np.float64) @ x.astype(np.float64)
    assert np.array_equal(y_tiled, y_dense)


def test_forward_float32_close():
    codes = small_codes()
    layer = StateAddressedLinear.seat(codes, TABLE, tile_rows=64)
    dense = (codes.astype(np.uint32) << 16).view(np.float32)
    x = np.random.default_rng(3).uniform(-1, 1, size=37).astype(np.float32)
    y_tiled = layer.forward(x, accumulation="float32")
    y_dense = dense @ x
    assert float(np.abs(y_tiled - y_dense).max()) == 0.0


def test_mutation_discrimination():
    """Corrupting one packed state bit must break resolution."""
    codes = small_codes()
    layer = StateAddressedLinear.seat(codes, TABLE, tile_rows=64)
    packed = bytearray(layer.packed_ranks)
    packed[10] ^= 0x40
    bad = StateAddressedLinear(TABLE, bytes(packed), codes.shape, tile_rows=64)
    assert bad.verify_resolution(codes) > 0


def test_out_of_range_state_rejected():
    codes = small_codes()
    layer = StateAddressedLinear.seat(codes, TABLE, tile_rows=64)
    packed = bytearray(layer.packed_ranks)
    packed[0] = 0xFF
    packed[1] = 0xFF
    bad = StateAddressedLinear(TABLE, bytes(packed), codes.shape, tile_rows=64)
    with pytest.raises(ValueError):
        bad.forward(np.zeros(37, dtype=np.float32))
