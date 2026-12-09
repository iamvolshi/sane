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
    # FP32 arm test: pin the arm explicitly (BF16 is default
    # since Dec 9 9:02; BF16 rounding would exceed 1e-5).
    rng = np.random.default_rng(11)
    table = np.unique(rng.integers(0, 65536, size=800).astype(np.uint16))
    table = table[((table >> 7) & 0xFF) != 0xFF]  # finite BF16 only (real table has 0 NaN codes)
    shared = SharedTable(table)
    codes = make_codes(rng, 12, 20, table)
    layer = SanaLinear.from_codes(codes, shared, tile_rows=5)
    w = (codes.astype(np.uint32) << 16).view(np.float32)
    x = torch.from_numpy(rng.uniform(-1, 1, size=(3, 20)).astype(np.float32))
    SanaLinear.compute_bf16 = False
    try:
        got = layer(x).numpy()
    finally:
        SanaLinear.compute_bf16 = True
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
    # and produced logit diffs of 10-24.
    #
    # Discrimination record (Cain B2): on the original pre-fix
    # code this test fails with TypeError (SanaEmbedding.from_codes
    # takes no scale argument). On the first fix (unrounded float
    # scale multiply) it fails numerically against the BF16-rounded
    # reference operand below (Cain B1): SANA used 39.1918... where
    # the reference multiplies by 39.25.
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
    # Reference operand is the BF16-rounded scale, as in
    # Gemma4TextScaledWordEmbedding. Prefer the real class when
    # transformers provides it.
    try:
        from transformers.models.gemma4.modeling_gemma4 import (
            Gemma4TextScaledWordEmbedding)
        ref_mod = Gemma4TextScaledWordEmbedding(
            num_embeddings=30, embedding_dim=16, padding_idx=0,
            embed_scale=scale)
        with torch.no_grad():
            ref_mod.weight.copy_(w)
        # Real model weights are BF16; the reference forward casts
        # embed_scale to weight dtype, so match that here.
        ref_mod = ref_mod.to(torch.bfloat16)
        want = ref_mod(ids)
    except Exception:
        scale_bf16 = torch.tensor(scale, dtype=torch.bfloat16)
        want = torch.nn.functional.embedding(ids, w) * scale_bf16
    got = emb(ids)
    assert got.dtype == torch.bfloat16
    assert torch.equal(got, want)


def test_bf16_bias_epilogue_discrimination():
    # Cain delta 5 G1/G2: BF16 path must carry float32
    # accumulation through the bias epilogue (F.linear), single
    # rounding. Discriminating case (Cain): matmul result 1.0,
    # bias 2^-8 + 2^-16. Pre-fix (BF16-rounded matmul, then
    # add): 1.0. Post-fix (f32 epilogue): 1.0078125.
    table = np.array([0x3F80, 0x0000], dtype=np.uint16)  # 1.0, 0.0
    shared = SharedTable(table)
    codes = np.array([[0x3F80]], dtype=np.uint16)
    bias = torch.tensor([2.0 ** -8 + 2.0 ** -16])
    lin = SanaLinear.from_codes(codes, shared, bias=bias)
    SanaLinear.compute_bf16 = True
    out = lin(torch.tensor([[1.0]], dtype=torch.bfloat16))
    assert out.item() == 1.0078125, out.item()
    # Reference semantics: float32 accumulation through bias
    # at stored precision, single rounding to BF16:
    ref = (torch.tensor([[1.0]]) @ torch.tensor([[1.0]])
           + bias).to(torch.bfloat16)
    assert torch.equal(out, ref)
