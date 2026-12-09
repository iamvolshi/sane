"""Torch native execution for SANA (GPU): state-addressed linear and
embedding layers resolving w = T[k-1] tile by tile. The dense
weight tensor is never materialized; decode workspace is
tile-bounded. Seating reuses the numpy packing (sana.native_layer).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from sana.native_layer import RANK_BITS, pack_bits


def _block_idx():
    p = torch.arange(64, dtype=torch.int64)
    bitpos = p * RANK_BITS
    wi = bitpos // 64
    shift = 64 - RANK_BITS - (bitpos % 64)
    sh_neg = (-shift).clamp(min=0)
    return {"wi": wi, "shift_pos": shift.clamp(min=0),
            "sh_neg": sh_neg, "shift_hi": (64 + shift).clamp(min=0),
            "mask_low": (1 << sh_neg) - 1, "nonneg": shift >= 0}


_BLOCK_IDX = _block_idx()


def _unpack_values(words: torch.Tensor, v0: int,
                   count: int) -> torch.Tensor:
    # Block unpack (Dec 9 optimization): 64 values span exactly
    # 15 int64 words at 15 bits each, so a static 64-wide index
    # set unpacks any block with a handful of broadcast ops and
    # no per-element index tensors. Exact: same field extraction
    # as the per-element path, including cross-word masking
    # against arithmetic-shift sign fill.
    dev = words.device
    vb = (v0 // 64) * 64
    nblocks = (v0 - vb + count + 63) // 64
    w0 = (vb * RANK_BITS) // 64
    seg = words[w0:w0 + nblocks * 15 + 1]
    if seg.numel() < nblocks * 15 + 1:
        pad = nblocks * 15 + 1 - seg.numel()
        seg = torch.cat([seg, torch.zeros(pad, dtype=torch.int64,
                                          device=dev)])
    blocks = seg[:nblocks * 15].reshape(nblocks, 15)
    nxt = seg[1:nblocks * 15 + 1].reshape(nblocks, 15)
    idx = {k: v.to(dev) for k, v in _BLOCK_IDX.items()}
    hi = blocks[:, idx["wi"]]
    nx = nxt[:, idx["wi"]]
    mask = (1 << RANK_BITS) - 1
    ranks = torch.where(
        idx["nonneg"],
        (hi >> idx["shift_pos"]) & mask,
        ((hi << idx["sh_neg"]) & mask) |
        ((nx >> idx["shift_hi"]) & idx["mask_low"]))
    return ranks.reshape(-1)[v0 - vb:v0 - vb + count]


def _pack_words(packed: bytes) -> torch.Tensor:
    raw = np.frombuffer(packed, dtype=np.uint8)
    pad = (-len(raw)) % 8
    if pad:
        raw = np.concatenate([raw, np.zeros(pad, dtype=np.uint8)])
    return torch.from_numpy(raw.view(">u8").astype(np.int64).copy())


class SharedTable:
    """One canonical table per model; one resident lookup buffer per
    device/dtype, shared by every SANA module (GePeTto, Dec 9
    2:44 AM: per-module copies are an implementation defect). The
    float32 buffer is a runtime representation of the canonical
    BF16 table, not a second state table; both are accounted
    wherever both remain resident.
    """

    def __init__(self, table_codes: np.ndarray):
        self.codes = np.asarray(table_codes, dtype=np.uint16)
        f32 = (self.codes.astype(np.uint32) << 16).view(np.float32)
        self.f32 = torch.from_numpy(f32.copy())
        self.bf16 = torch.from_numpy(self.codes.copy()).view(
            torch.bfloat16)
        self._lut = np.full(65536, -1, dtype=np.int64)
        self._lut[self.codes] = np.arange(len(self.codes))

    def to(self, device):
        self.f32 = self.f32.to(device)
        self.bf16 = self.bf16.to(device)
        return self

    def ranks_of(self, codes: np.ndarray) -> np.ndarray:
        ranks = self._lut[np.asarray(codes).ravel()]
        assert (ranks >= 0).all()
        return ranks

    def accounting(self) -> dict:
        return {"canonical_table_bytes": int(self.codes.nbytes),
                "f32_lookup_buffer_bytes": int(self.f32.numel() * 4),
                "bf16_lookup_buffer_bytes": int(self.bf16.numel() * 2)}


class SanaLinear(nn.Module):
    """nn.Linear replacement: weight held as packed 15-bit ranks."""

    def __init__(self, packed: bytes, shared_table: SharedTable,
                 rows: int, cols: int, bias: torch.Tensor | None = None,
                 tile_rows: int = 4096):
        super().__init__()
        self.rows, self.cols = rows, cols
        self.tile_rows = tile_rows
        self.register_buffer("words", _pack_words(packed))
        self._shared_table = shared_table  # reference, never cloned
        self.bias = nn.Parameter(bias) if bias is not None else None

    @property
    def table(self) -> torch.Tensor:
        return self._shared_table.f32

    @classmethod
    def from_codes(cls, codes: np.ndarray, shared_table: SharedTable,
                   bias=None, tile_rows: int = 4096):
        rows, cols = codes.shape
        ranks = shared_table.ranks_of(codes)
        packed = pack_bits(ranks.astype(np.uint64), RANK_BITS)
        return cls(packed, shared_table, rows, cols, bias, tile_rows)

    @classmethod
    def from_shared_words(cls, words: torch.Tensor,
                          shared_table: SharedTable, rows: int,
                          cols: int, bias=None, tile_rows: int = 4096):
        """Seat sharing an existing words buffer (tied lm_head
        shares embed_tokens words resident once; Cain C2).
        The buffer must already be on the target device; do not
        call .cuda() afterwards or _apply duplicates storage."""
        obj = cls.__new__(cls)
        nn.Module.__init__(obj)
        obj.rows, obj.cols = rows, cols
        obj.tile_rows = tile_rows
        obj.register_buffer("words", words)
        obj._shared_table = shared_table
        obj.bias = nn.Parameter(bias) if bias is not None else None
        obj._idx_cache = {}
        return obj

    def _tile_weight(self, r0: int, r1: int) -> torch.Tensor:
        ranks = _unpack_values(self.words, r0 * self.cols,
                               (r1 - r0) * self.cols)
        return self.table[ranks].reshape(r1 - r0, self.cols)

    # Arm C switch (Dec 9 A/B/C experiment): reference-equivalent
    # BF16 compute path. Class-level so a whole model flips arms
    # without reseating; state representation unchanged.
    # GePeTto Dec 9 9:02: BF16 path is the default (validated:
    # bit-identical logits vs reference on tested prompts).
    compute_bf16 = True
    # Fused state-resolution matmul (Triton): same dtype
    # semantics (BF16 values, float32 accumulation, BF16 out);
    # accumulation order differs from cuBLAS GEMM, validated at
    # model level before adoption.
    compute_fused = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.compute_fused:
            from sana.fused_kernel import fused_linear
            return fused_linear(x, self.words, self._shared_table.f32,
                                self.rows, bias=self.bias)
        if self.compute_bf16:
            xf = x.reshape(-1, self.cols).to(torch.bfloat16)
            res = torch.empty(xf.shape[0], self.rows,
                              device=x.device, dtype=torch.bfloat16)
            for r0 in range(0, self.rows, self.tile_rows):
                r1 = min(r0 + self.tile_rows, self.rows)
                ranks = _unpack_values(self.words, r0 * self.cols,
                                       (r1 - r0) * self.cols)
                w = self._shared_table.bf16[ranks].reshape(
                    r1 - r0, self.cols)
                if self.bias is not None:
                    # Reference epilogue: float32 accumulation
                    # through bias, single rounding (Cain delta
                    # 5 G2). BF16-stored bias (the checkpoint
                    # case) goes through F.linear itself, the
                    # exact reference operator. Float32-stored
                    # bias accumulates in float32 from the BF16
                    # operands, bias at stored precision.
                    b = self.bias[r0:r1]
                    if b.dtype == torch.bfloat16:
                        res[:, r0:r1] = F.linear(xf, w, b)
                    else:
                        res[:, r0:r1] = (
                            xf.float() @ w.float().t()
                            + b.float()).to(torch.bfloat16)
                else:
                    res[:, r0:r1] = xf @ w.t()
            return res.reshape(*x.shape[:-1], self.rows).to(x.dtype)
        xf = x.reshape(-1, self.cols).float()
        res = torch.empty(xf.shape[0], self.rows,
                          device=x.device, dtype=torch.float32)
        for r0 in range(0, self.rows, self.tile_rows):
            r1 = min(r0 + self.tile_rows, self.rows)
            w = self._tile_weight(r0, r1)
            res[:, r0:r1] = xf @ w.t()
        out = res.reshape(*x.shape[:-1], self.rows)
        if self.bias is not None:
            out = out + self.bias.float()
        return out.to(x.dtype)


class SanaEmbedding(nn.Module):
    """Embedding lookup decoding only the requested rows.

    scale preserves scaled-embedding operator semantics (e.g.
    Gemma4TextScaledWordEmbedding multiplies its output by
    scalar_embed_scale). Replacing such a module with an unscaled
    lookup silently changes the operator; the Dec 9 full-model
    parity failure was exactly that (embeddings 39.19x and 16x
    too small). The scale multiply happens in BF16 after the
    exact BF16 lookup, matching the reference operator's rounding.
    """

    def __init__(self, packed: bytes, shared_table: SharedTable,
                 rows: int, cols: int, scale: float = 1.0):
        super().__init__()
        self.rows, self.cols = rows, cols
        # The reference scaled embedding multiplies by the
        # BF16-rounded scale operand (39.1918... -> 39.25), not
        # the unrounded Python float. Round once here so the
        # BF16 multiply below is bit-identical to the reference
        # (Cain B1, Dec 9). 39.25 is exact in float32, so the
        # scalar multiply rounds the exact product once to BF16.
        self.scale = float(torch.tensor(float(scale),
                                        dtype=torch.bfloat16).float())
        self.register_buffer("words", _pack_words(packed))
        self._shared_table = shared_table

    @property
    def table(self) -> torch.Tensor:
        return self._shared_table.f32

    @classmethod
    def from_codes(cls, codes, shared_table: SharedTable,
                   scale: float = 1.0):
        rows, cols = codes.shape
        ranks = shared_table.ranks_of(codes)
        packed = pack_bits(ranks.astype(np.uint64), RANK_BITS)
        return cls(packed, shared_table, rows, cols, scale=scale)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        flat = ids.reshape(-1)
        cols = self.cols
        # Block unpack per requested row (Dec 9 optimization):
        # same exact field extraction, broadcast over 64-value
        # blocks; rows decoded once per unique id.
        uniq, inv = torch.unique(flat, return_inverse=True)
        rows_out = []
        for u in uniq.tolist():
            ranks = _unpack_values(self.words, u * cols, cols)
            rows_out.append(self.table[ranks])
        out = torch.stack(rows_out)[inv].reshape(*ids.shape, cols)
        out = out.to(torch.bfloat16)
        if self.scale != 1.0:
            out = out * self.scale
        return out
