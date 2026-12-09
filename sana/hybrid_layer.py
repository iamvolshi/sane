"""Hybrid lazy-cache execution (Darren ruling Dec 9, 10:07 AM
EST): hot tensors pre-derived at boot, remaining sections
resolve on first use, derived weights cached in memory, and
the section's packed states released after resolve. Stored
form stays the SANA states; resident memory converges to the
resolved sections actually used.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from sana.torch_layer import SanaLinear, SharedTable, _unpack_values


class HybridLinear(nn.Module):
    def __init__(self, sana: SanaLinear):
        super().__init__()
        self._sana = sana
        self.rows, self.cols = sana.rows, sana.cols
        self.bias = sana.bias
        self.register_buffer("resolved_weight", None)
        self.resolved = False

    def resolve(self):
        if self.resolved:
            return
        lin = self._sana
        w = torch.cat([lin._tile_weight(r0, min(r0 + 4096, lin.rows))
                       for r0 in range(0, lin.rows, 4096)])
        self.resolved_weight = w.to(torch.bfloat16).contiguous()
        self.resolved = True
        # Release the section's packed states after resolve.
        self._sana = None

    def forward(self, x):
        if not self.resolved:
            self.resolve()
        return F.linear(x, self.resolved_weight, self.bias)


class HybridEmbedding(nn.Module):
    """Embedding resolves whole at boot (hot: every token
    touches it). Scaled-embedding semantics preserved via the
    BF16-rounded scale multiply after lookup."""

    def __init__(self, sana_emb, shared: SharedTable):
        super().__init__()
        self.scale = sana_emb.scale
        rows, cols = sana_emb.rows, sana_emb.cols
        w = torch.empty(rows, cols, dtype=torch.bfloat16,
                        device=sana_emb.words.device)
        for r0 in range(0, rows, 4096):
            r1 = min(r0 + 4096, rows)
            ranks = _unpack_values(sana_emb.words, r0 * cols,
                                   (r1 - r0) * cols)
            w[r0:r1] = shared.bf16[ranks].reshape(r1 - r0, cols)
        self.register_buffer("weight", w)
        self.rows, self.cols = rows, cols

    def forward(self, ids):
        out = F.embedding(ids, self.weight)
        if self.scale != 1.0:
            out = out * self.scale
        return out
