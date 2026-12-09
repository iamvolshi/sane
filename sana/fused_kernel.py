"""Fused state-resolution matmul (Dec 9): unpack 15-bit ranks,
gather table values, and accumulate the dot product in one
Triton kernel. No weight tile is materialized. Exactness: ranks
extracted with the same field semantics as the torch path
(cross-word masking); accumulation in float32 over BK chunks,
so results match the FP32 arm within accumulation-order
rounding, and the BF16 arm's reference equivalence is checked
separately at model level.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _fused_gemv_kernel(
    x_ptr, words_ptr, table_ptr, out_ptr,
    cols, rows,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    m_offs = pid_m * BM + tl.arange(0, BM)
    n_offs = pid_n * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    mask64 = 32767
    for k0 in range(0, cols, BK):
        k_offs = k0 + tl.arange(0, BK)
        x = tl.load(x_ptr + m_offs[:, None] * cols + k_offs[None, :],
                    mask=k_offs[None, :] < cols, other=0.0).to(tl.float32)
        v = n_offs[:, None].to(tl.int64) * cols + k_offs[None, :].to(tl.int64)
        bitpos = v * 15
        wi = bitpos >> 6
        shift = 49 - (bitpos & 63)
        hi = tl.load(words_ptr + wi)
        nxt = tl.load(words_ptr + wi + 1)
        sh_neg = tl.where(shift < 0, -shift, 0)
        rank = tl.where(
            shift >= 0,
            (hi >> tl.where(shift >= 0, shift, 0)) & mask64,
            ((hi << sh_neg) & mask64) |
            ((nxt >> (64 + shift)) & ((1 << sh_neg) - 1)))
        w = tl.load(table_ptr + rank.to(tl.int32))
        acc += tl.sum(x[:, None, :] * w[None, :, :], axis=2)
    tl.store(out_ptr + m_offs[:, None] * rows + n_offs[None, :],
             acc, mask=n_offs[None, :] < rows)


def fused_linear(x: torch.Tensor, words: torch.Tensor,
                 table_f32: torch.Tensor, rows: int,
                 bias=None) -> torch.Tensor:
    """x: (..., cols) -> (..., rows), float32 accumulation."""
    cols = x.shape[-1]
    xf = x.reshape(-1, cols).float().contiguous()
    m = xf.shape[0]
    out = torch.empty(m, rows, device=x.device, dtype=torch.float32)
    BM = 1 if m == 1 else 16
    BN = 128
    BK = 256
    grid = (triton.cdiv(m, BM), triton.cdiv(rows, BN))
    _fused_gemv_kernel[grid](xf, words, table_f32, out, cols, rows,
                             BM=BM, BN=BN, BK=BK, num_warps=4)
    if bias is not None:
        out = out + bias.float()
    return out.reshape(*x.shape[:-1], rows).to(x.dtype)
