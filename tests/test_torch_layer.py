"""Torch native layer: shared-table storage + exactness (box/CPU)."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from sana.torch_layer import SanaEmbedding, SanaLinear, SharedTable


def make_codes(rng, rows, cols, table):
    idx = rng.integers(0, len(table), size=(rows, cols))
    return table[idx]


def test_shared_table_storage():
    rng = np.random.default_rng(7)
    table = np.unique(rng.integers(0, 65536, size=500).astype(np.uint16))
    shared = SharedTable(table)
    a = SanaLinear.from_codes(make_codes(rng, 8, 16, table), shared)
    b = SanaLinear.from_codes(make_codes(rng, 4, 16, table), shared)
    e = SanaEmbedding.from_codes(make_codes(rng, 10, 16, table), shared)
    assert a.table.data_ptr() == b.table.data_ptr() == e.table.data_ptr()
    assert a.table.data_ptr() == shared.f32.data_ptr()
    if torch.cuda.is_available():
        shared.to("cuda")
        a.cuda(); b.cuda(); e.cuda()
        assert a.table.data_ptr() == b.table.data_ptr() == e.table.data_ptr()


def test_linear_matches_dense():
    rng = np.random.default_rng(11)
    table = np.unique(rng.integers(0, 65536, size=800).astype(np.uint16))
    table = table[((table >> 7) & 0xFF) != 0xFF]  # finite BF16 only (real table has 0 NaN codes)
    shared = SharedTable(table)
    codes = make_codes(rng, 12, 20, table)
    layer = SanaLinear.from_codes(codes, shared, tile_rows=5)
    w = (codes.astype(np.uint32) << 16).view(np.float32)
    x = torch.from_numpy(rng.uniform(-1, 1, size=(3, 20)).astype(np.float32))
    got = layer(x).numpy()
    want = x.numpy() @ w.T
    assert np.max(np.abs(got - want)) <= 1e-5 * np.max(np.abs(want))  # f32 accumulation, exact weights


def test_embedding_matches_dense():
    rng = np.random.default_rng(13)
    table = np.unique(rng.integers(0, 65536, size=800).astype(np.uint16))
    table = table[((table >> 7) & 0xFF) != 0xFF]  # finite BF16 only (real table has 0 NaN codes)
    shared = SharedTable(table)
    codes = make_codes(rng, 30, 16, table)
    emb = SanaEmbedding.from_codes(codes, shared)
    w = (codes.astype(np.uint32) << 16).view(np.float32)
    ids = torch.tensor([0, 5, 29, 5])
    got = emb(ids).float().numpy()
    assert np.max(np.abs(got - w[[0, 5, 29, 5]])) == 0.0


def test_scaled_embedding_matches_reference():
    # Regression for the Dec 9 parity failure: replacing a scaled
    # embedding (Gemma4TextScaledWordEmbedding, scalar_embed_scale
    # 39.1918... / 16.0) with an unscaled lookup dropped the scale
    # and produced logit diffs of 10-24. Pre-fix SanaEmbedding has
    # no scale and fails this test by exactly the scale factor.
    rng = np.random.default_rng(17)
    table = np.unique(rng.integers(0, 65536, size=800).astype(np.uint16))
    table = table[((table >> 7) & 0xFF) != 0xFF]
    shared = SharedTable(table)
    codes = make_codes(rng, 30, 16, table)
    scale = 39.191835884530846
    emb = SanaEmbedding.from_codes(codes, shared, scale=scale)
    w = torch.from_numpy(
        (codes.astype(np.uint32) << 16).view(np.float32)).to(torch.bfloat16)
    ids = torch.tensor([0, 5, 29, 5])
    want = torch.nn.functional.embedding(ids, w) * scale
    got = emb(ids)
    assert got.dtype == torch.bfloat16
    assert torch.equal(got, want)
