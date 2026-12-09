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
        self._lut = np.full(65536, -1, dtype=np.int64)
        self._lut[self.codes] = np.arange(len(self.codes))

    def to(self, device):
        self.f32 = self.f32.to(device)
        return self

    def ranks_of(self, codes: np.ndarray) -> np.ndarray:
        ranks = self._lut[np.asarray(codes).ravel()]
        assert (ranks >= 0).all()
        return ranks

    def accounting(self) -> dict:
        return {"canonical_table_bytes": int(self.codes.nbytes),
                "f32_lookup_buffer_bytes": int(self.f32.numel() * 4)}


class SanaLinear(nn.Module):
    """nn.Linear replacement: weight held as packed 15-bit ranks."""

    def __init__(self, packed: bytes, shared_table: SharedTable,
                 rows: int, cols: int, bias: torch.Tensor | None = None,
                 tile_rows: int = 512):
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
                   bias=None, tile_rows: int = 512):
        rows, cols = codes.shape
        ranks = shared_table.ranks_of(codes)
        packed = pack_bits(ranks.astype(np.uint64), RANK_BITS)
        return cls(packed, shared_table, rows, cols, bias, tile_rows)

    def _tile_weight(self, r0: int, r1: int) -> torch.Tensor:
        cols = self.cols
        count = (r1 - r0) * cols
        pos = torch.arange(count, device=self.words.device,
                           dtype=torch.int64) * RANK_BITS + r0 * cols * RANK_BITS
        wi = pos // 64
        shift = 64 - RANK_BITS - (pos % 64)
        hi = self.words[wi]
        nxt = self.words[torch.clamp(wi + 1, max=self.words.numel() - 1)]
        mask = (1 << RANK_BITS) - 1
        # int64 shifts are arithmetic: mask the cross-word part to
        # its low bits before OR-ing, or sign fill corrupts ranks.
        sh_neg = (-shift).clamp(min=0)
        mask_low = (1 << sh_neg) - 1
        ranks = torch.where(
            shift >= 0,
            (hi >> shift.clamp(min=0)) & mask,
            ((hi << sh_neg) & mask) |
            ((nxt >> (64 + shift).clamp(min=0)) & mask_low))
        w = self.table[ranks].reshape(r1 - r0, cols)
        return w

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = torch.empty(*x.shape[:-1], self.rows,
                          device=x.device, dtype=torch.float32)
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
        self.scale = float(scale)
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
        pos = (flat.unsqueeze(1) * cols +
               torch.arange(cols, device=ids.device)).reshape(-1) * RANK_BITS
        wi = pos // 64
        shift = 64 - RANK_BITS - (pos % 64)
        hi = self.words[wi]
        nxt = self.words[torch.clamp(wi + 1, max=self.words.numel() - 1)]
        mask = (1 << RANK_BITS) - 1
        # int64 shifts are arithmetic: mask the cross-word part to
        # its low bits before OR-ing, or sign fill corrupts ranks.
        sh_neg = (-shift).clamp(min=0)
        mask_low = (1 << sh_neg) - 1
        ranks = torch.where(
            shift >= 0,
            (hi >> shift.clamp(min=0)) & mask,
            ((hi << sh_neg) & mask) |
            ((nxt >> (64 + shift).clamp(min=0)) & mask_low))
        out = self.table[ranks].reshape(*ids.shape, cols).to(torch.bfloat16)
        if self.scale != 1.0:
            out = out * self.scale
        return out
