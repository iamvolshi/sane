# SANE index-stream entropy headroom — measured Dec 11, 2026

## Verdict

Yes, Bret's ~30% is real for Bolt's stream. Measured order-0 entropy is **10.573 bits/index** against the current fixed 15 bits: a **29.5% smaller** states file (9.61 GB down to 6.77 GB), lossless, exact. A real Huffman code lands at 10.599 bits (29.3%). Per-tensor context modeling estimates 31.8%.

But the gain is storage, not speed. Entropy coding breaks the fixed-width random access the matvec kernel depends on. Put in the decode path, it costs more time than the smaller reads save. Put in the loader, it costs nothing at runtime. Recommendation: entropy-code the package as a distribution/storage format, expand to the current 15-bit form at load, leave the neuron path byte-identical. That is complexity above the neuron level, per Darren's Dec 11, 2026 rule.

## What was measured

Full stream, no sampling. Every index in `states.bin` was unpacked and counted: 5,123,178,979 indices across all 2,011 tensors, total matching the manifest exactly. Format per `sana-repo/sana/packing.py` and `build_states.py`: per tensor, 0-based ranks into the sorted 16,633-entry BF16 table, packed MSB-first at 15 bits. Unpacker verified against the repo's reference unpack on a 4,194,304-value tensor before the run. Package and repo untouched.

## The numbers

| Coding | Bits/index | states size | vs current 9.606 GB | vs dense BF16 10.246 GB |
|---|---|---|---|---|
| Current SANE fixed-width | 15.000 | 9.606 GB | — | 6.25% smaller |
| Order-0 entropy bound | 10.573 | 6.771 GB | 29.51% smaller | 33.92% smaller |
| Order-0 Huffman (built from measured counts) | 10.599 | 6.787 GB | 29.34% smaller | 33.76% smaller |
| Per-tensor histograms (estimate, see below) | 10.226 | 6.549 GB | 31.83% smaller | 36.09% smaller |
| DFloat11-style split (raw sign+mantissa, coded exponent) | 10.813 | 6.924 GB | 27.92% smaller | 32.42% smaller |

Arithmetic: size = 5,123,178,979 × bits / 8. Table adds 33,266 bytes either way. Current file's per-tensor byte padding totals 120 bytes; negligible.

Huffman sits 0.026 bits (0.24%) above the entropy bound, as expected; an arithmetic/range coder would land essentially on the bound. Huffman max code length 32 (a length-limited code would cost a hair more; the bound stands).

Per-tensor estimate: weighting each tensor's own entropy by its size gives 10.226 bits. Codebook overhead if each of 2,011 tensors carried its own canonical code lengths: about 33 MB worst case, 0.052 bits/index, so net roughly 10.28 bits, still about 31.5% smaller. Labeled an estimate; not built.

Where the redundancy lives (measured on the underlying BF16 values): exponent entropy 2.8125 bits of its 8, mantissa 6.9436 of 7, sign 0.9997 of 1. The exponent is nearly all of it, exactly as DFloat11 and ZipNN report. Joint coding of the whole value beats their split coding by 0.24 bits/index because mantissa entropy conditional on exponent (6.78) is lower than marginal (6.94).

Distribution shape: rank 0 (BF16 code 0x0000, exact zero) alone is 2.20% of all weights. 457 symbols carry 50% of mass, 1,286 carry 90%, 2,329 carry 99%, 4,935 carry 99.9%. The long tail of rare values is what fixed 15-bit width overpays for.

## Decode cost, plainly

Today, finding weight number *i* is arithmetic: bit position = 15 × *i*, shift, mask, gather from the table. Every weight is independently addressable, so thousands of GPU threads each grab their own weights in parallel inside the matvec. That independence is the speed.

An entropy code has no fixed positions. Where symbol *i* starts depends on the lengths of every symbol before it. Three ways to live with that:

1. **Expand before matmul (DFloat11's design).** Decode each matrix to plain BF16 in a buffer, then run a normal matmul. Per token, Bolt reads 2,279,483,648 weights. Entropy form reads 3.02 GB instead of 4.27 GB, saving about 2.8 ms at the card's 448 GB/s peak. But expansion writes 4.56 GB of BF16 and the matmul reads it back: 9.12 GB of extra traffic, about 20.4 ms at peak. Net: roughly 17 ms per token slower on bandwidth arithmetic alone, against a current total of 25.85 GPU ms/token. DFloat11 amortizes this overhead across batch; Darren's decode is batch 1, where nothing amortizes. This variant loses.

2. **Fuse decode into the matvec.** Each block of indices is decoded serially by one thread or warp (LUT-based Huffman, a few operations per symbol plus bit refill) and fed straight into the multiply-accumulate. No expanded buffer. But the serial chain now sits inside the neuron path, with LUT and bit-buffer state competing for registers and shared memory. This morning's evidence: two slices that added register pressure in this same kernel took the engine from 46.01 to about 27 tok/s. A fused entropy decoder is exactly that class of complexity, at exactly the level Darren ruled stays lean. It might break even on speed; it cannot be assumed to, and it puts the elegant part at risk for a storage win.

3. **Expand at load, once (recommended).** The shipped package is entropy-coded; the loader decodes it into today's 15-bit packed form in memory. Runtime is byte-identical to now: same kernels, same 46.01 tok/s, same VRAM. The cost is load time and a loader-side decoder. The win is disk, download, and cold storage: 9.61 GB becomes 6.77 GB (6.55 GB with per-tensor coding).

**Blocked design and random access.** Splitting the stream into fixed-count blocks (say 4,096 indices), each entropy-coded independently with a stored byte offset, preserves random access at block granularity: to reach any weight, jump to its block and decode forward at most 4,095 symbols. Overhead arithmetic: 4-byte offset plus ~3-byte coder flush per block = 56 bits / 4,096 = 0.0137 bits/index (0.13%); the offset table for the whole model is 5.0 MB. At 16,384-index blocks overhead drops to 0.03%. So blocking costs almost nothing in size. What it does not restore is per-weight independence inside a block: the matvec still faces a serial decode chain per block. Blocking is the right structure for option 3 (parallel load-time decode, lazy per-tensor expansion) and a prerequisite for option 2, but it does not make option 2 free.

## Against DFloat11 (arXiv 2504.11651)

| Axis | SANE today | SANE + entropy (measured) | DFloat11 (published) |
|---|---|---|---|
| Bits/weight | 15.00 | 10.57 bound / 10.60 Huffman | ~11 (8 raw sign+mantissa + Huffman exponent) |
| Lossless | Yes, hash-gated exact seating | Yes, entropy coding is lossless | Yes, bit-identical outputs |
| Size vs dense BF16 | 6.25% smaller | 33.9% smaller | ~30% smaller |
| Decode path | Shift/mask/gather fused in matvec, per-weight random access | Loader expansion (recommended) or serial in-block decode | GPU Huffman kernel expands each transformer block to BF16 before matmul |
| Resident memory | 4.76 GB VRAM measured at 46.01 tok/s | Unchanged under loader expansion; package on disk 6.77 GB | Compressed weights + one block's BF16 buffer + SRAM LUTs |
| Batch-1 decode cost | Baseline | Zero under loader expansion; negative under expand-per-token | Decompression overhead constant per token, amortized only at larger batch (their stated limitation) |

The honest read: entropy-coded SANE and DFloat11 land on the same BF16 entropy floor, about 10.6 bits/weight. SANE's joint coding edges their split coding by 0.24 bits because it codes the whole value at once and captures exponent-mantissa correlation. SANE's existing 6.25% does not stack multiplicatively with entropy's 29.5%; both draw on the same redundancy (the exponent's empty space), and the floor is the floor. What SANE keeps that DFloat11 does not: the exact-seating record, the table/pointer form the wrapper and road map are built on, and a decode path that never has to expand.

ZipNN (arXiv 2411.05239) reports the same structure: ~33% on BF16 from exponent coding, storage/checkpoint oriented, no GPU inference path. Consistent with the floor measured here.

## Bottom line for the reply to Bret

He is right about the size and right that Gate A is the real proof. The ~30% is real (29.5% measured, 31.8% with per-tensor context). The reason not to stack it into the runtime is the decode path: at batch 1 the expansion traffic costs roughly seven times what the smaller reads save, and the fused alternative puts serial complexity into the neuron level. As a storage and distribution format expanded at load, it is a clean win with zero runtime cost. The hybrid-resident question (16.9 GB vs 10.25 GB dense) is a separate measurement about the Python loader's materialization modes, not the package; the shipping engine's measured resident footprint is 4.76 GB VRAM.

Sources: DFloat11 arXiv 2504.11651 (v3, Jan 1, 2026); ZipNN arXiv 2411.05239. Measurement script and counts retained at /tmp/entropy_measure3.py and /tmp/bolt_index_counts.npy for reproduction.
