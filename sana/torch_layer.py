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


class SanaLinear(nn.Module):
    """nn.Linear replacement: weight held as packed 15-bit ranks."""

    def __init__(self, packed: bytes, table_codes: np.ndarray,
                 rows: int, cols: int, bias: torch.Tensor | None = None,
                 tile_rows: int = 512):
        super().__init__()
        self.rows, self.cols = rows, cols
        self.tile_rows = tile_rows
        self.register_buffer("words", _pack_words(packed))
        table_f32 = (table_codes.astype(np.uint32) << 16).view(np.float32)
        self.register_buffer("table", torch.from_numpy(table_f32.copy()))
        self.bias = nn.Parameter(bias) if bias is not None else None

    @classmethod
    def from_codes(cls, codes: np.ndarray, table_codes: np.ndarray,
                   bias=None, tile_rows: int = 512):
        rows, cols = codes.shape
        lut = np.full(65536, -1, dtype=np.int64)
        lut[table_codes] = np.arange(len(table_codes))
        ranks = lut[codes.ravel()]
        assert (ranks >= 0).all()
        packed = pack_bits(ranks.astype(np.uint64), RANK_BITS)
        return cls(packed, table_codes, rows, cols, bias, tile_rows)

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
        ranks = torch.where(
            shift >= 0,
            (hi >> shift.clamp(min=0)) & mask,
            ((hi << (-shift).clamp(min=0)) |
             (nxt >> (64 + shift).clamp(min=0))) & mask)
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
    """Embedding lookup decoding only the requested rows."""

    def __init__(self, packed: bytes, table_codes: np.ndarray,
                 rows: int, cols: int):
        super().__init__()
        self.rows, self.cols = rows, cols
        self.register_buffer("words", _pack_words(packed))
        table_f32 = (table_codes.astype(np.uint32) << 16).view(np.float32)
        self.register_buffer("table", torch.from_numpy(table_f32.copy()))
        self._linear = None

    @classmethod
    def from_codes(cls, codes, table_codes):
        rows, cols = codes.shape
        lut = np.full(65536, -1, dtype=np.int64)
        lut[table_codes] = np.arange(len(table_codes))
        ranks = lut[codes.ravel()]
        assert (ranks >= 0).all()
        packed = pack_bits(ranks.astype(np.uint64), RANK_BITS)
        return cls(packed, table_codes, rows, cols)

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
        ranks = torch.where(
            shift >= 0,
            (hi >> shift.clamp(min=0)) & mask,
            ((hi << (-shift).clamp(min=0)) |
             (nxt >> (64 + shift).clamp(min=0))) & mask)
        out = self.table[ranks].reshape(*ids.shape, cols)
        return out.to(torch.bfloat16)
