# Native SANA integration mathematics

Status: derivation, not measured full-model results. Gate 1 remains independent.

## State resolution
For standing KTN state s=k/100000, resolve w=T[k-1] for k>=1; k=0 is the prototype's unaddressed zero. Preserve BF16 bits, including signed zero. Reject invalid ticks. For original linear operator Y=XW^T+b, substitute W_ij=resolve(s_ij) without changing original activation, routing, normalization or attention. Algebraic equivalence does not establish floating point parity.

## Resident execution
For output row tile I, resolve only W[I,:], invoke the original linear operation on that tile, and concatenate outputs in original order. This is a reference implementation strategy, not a final fused kernel. Preserve original dtype, bias and accumulation behavior; test differences from kernel shape changes. No persistent dense W. Peak memory includes state, table, tile, activations, KV cache, runtime and allocator overhead.

For gate_proj (6144,1536), dense BF16 bytes=18,874,368; a 64-row BF16 tile=196,608 bytes. This is a 96x reduction in temporary decoded weight workspace only, not total model memory.

## Accounting
Reported census N=5,123,178,979, D=16,633. Dense BF16 bytes=10,246,357,958. Table bytes=33,266. Independent fixed-width ranks require ceil(log2(D))=15 bits per weight; full grid ticks require 17 bits. Neither provides substantial reduction by itself. Report all actual serialized state/record/table/metadata bytes and actual resident memory. Do not introduce a separate pointer stream as the architecture.

99% reduction requires total weight representation <=102,463,579 bytes, or <=0.16 effective bits per original weight before overhead. Such reduction needs demonstrated state sharing or derivation, not merely lookup. Reported marginal entropy 10.573 bits/weight is not a proven lower bound on structured checkpoint representation; exploit correlations only with measured exact reconstruction or explicitly measured approximation.

## Gates
1. Reproduce original KTN experiment.
2. Native tensor proof: exact resolved BF16 bits and compare actual operator outputs.
3. Integrate all checkpoint tensor types and original model operations.
4. Compare full logits and generation with original checkpoint.
5. Report complete on-disk and peak resident bytes, throughput, quality.

No ANTS, multiple tables or GPU rental in this derivation.
