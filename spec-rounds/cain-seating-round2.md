# Cain SANA seating round 2 — Dec 8, 2026, 9:2x PM EST

## Verdict: BREAK (proposal incomplete in seven named ways). The fork is dissolved; the direction is sound; the proposal is not yet buildable.

Darren's ruling stands as law: "The hash chain is only necessary for the record. It's not necessary for the neuron math." "It's just a security lock. That's all it is. On that moment." Under that ruling the round-1 binary fork is gone. GePeTto's distinction also holds on its own merits: independent history requires independently **verifiable** history, not billions of physical chains. A shared authenticated ledger plus per-neuron predecessor commitments plus sparse authenticated overrides preserves isolation and exact reconstruction at honestly counted bytes, and leaks nothing into the math path. What breaks is the proposal text: seven gaps Abel must close in the spec before build. None requires Darren to re-decide the fork. One (B7, scar scope) needs GePeTto to write down what Darren's stacking ruling already implies.

## The strongest structure (what Abel builds)

- **Math path (no chain, no hashes, no signatures per forward pass):** packed initial states decoded per tile (64-row tile workspace 196,608 B), plain overlay map ordinal to current tick for mutated connections only, weight table 33,266 B, geometry board 8,192 B. Forward pass reads tick O(1). Integrity verified once at load/resume against the latest anchor, never per read.
- **Birth:** actual serialized mint loop before first state access, in canonical tensor traversal order. Canonical KID (katie-repo src/kid.rs, src/store.rs) is 192 bits: birth_tick u64, born_at_unix u64 read from the system clock at mint, seq u64 from a counter. Batch representation stores: namespace/seq-range allocation, birth_tick (0 for initial seating, as canonical kernel birth passes 0), born_at as per-second run boundaries recorded at actual mint moments, params dictionary (shared default; per-type where types differ), traversal definition, init-state commitment, seal. Identity of connection with ordinal o: (0, born_at(o), base_seq + o). Ordinal is a locator fixed at birth, never recomputed from current slot.
- **Record layer:** append-only Merkle event ledger (accepted and rejected challenges), per-neuron predecessor commitment in every event, sparse authenticated identity map over mutated connections only (sorted Merkle tree over the mutated set; nonmembership by neighbor adjacency proof), anchors 224 B every 1,024 events or 60 s dirty, plus shutdown and before branch/consolidate. Anchors retained externally for rollback detection.
- **Write path:** registered writer signs; runtime verifies signature, scope, ceiling, revocation, replay (writer seq + predecessor), then KRecord challenge rules; durable WAL append; then overlay publish. Zero forged-event exposure: nothing unanchored-but-valid is unverified, and nothing invalid reaches inference.

## Byte accounting (arithmetic shown; N = 5,123,178,979 connections, gate_proj 9,437,184)

Fixed / resident:
- Initial states: entropy floor 10.53 bits/weight measured = **6,743,384,331 B**. Parent:32 codec measured 12.51 bits on gate_proj only; full-model extrapolation 8,011,371,128 B is arithmetic, not a claim. BF16 baseline 10,246,357,958 B.
- Dense history head avoided: 32 B x N = 163,941,727,328 B. Sparse map pays only for mutated connections.
- Overlay resident: about 32 B per mutated connection (1e6 mutations = 32 MB; dense divergence = 4 B x N = 20,492,715,916 B standing array, the honest dense limit).
- Birth record: kilobytes (run boundaries: a 512 s mint loop at 10M mints/s = 512 boundaries). Mint **time** is not free: 5.1B mints at 30-100 ns each = 154-512 s of boot/install time, plus sealing hash. Counted as birth cost, once.
- Individual birth records if batch were rejected: 24 B x N = 122,956,295,496 B. Batch is faithful (below), so this is not owed.

Per event (record layer only):
- Core: ordinal 8 + old/new tick 8 + op/state/authority 4 + TEK 24 + supersedes 8 + evidence commitment 32 + predecessor 32 = 116 B. Authentication overhead 96 B (key id 16, registry version 8, writer seq 8, signature 64). Index/framing about 16 B. Ledger Merkle internal nodes amortized about 32 B. **Total about 260 B/event** with replay-based historical map.
- Persistent identity-map history (path-copy nodes retained): add about log2(M) x 32 B per event = 640 B at M = 1e6, total about **900 B/event**. Abel picks one and counts it (B3).
- Anchor: 224/1024 = 0.21875 B/event event-triggered. Time-triggered worst case 1,440 anchors/day = 322,560 B/day.
- Scale: 1e6 events = 260-900 MB. Breakeven against the round-1 full-chain floor (100 B x N = 512,317,897,900 B) at 0.57-1.97 billion events. Governed sparse mutation sits orders of magnitude below breakeven.
- Proof transfer (not storage): event inclusion at 1e9 events = 30 siblings x 32 B = 960 B + 16 B position/size + anchor 224 B + map proof about 2 x 20 x 32 B at M = 1e6. Verification per neuron history: replay that neuron's events, hash each, check predecessor links, one map proof, one anchor signature. Other neurons' events are never read; only shared sibling hashes are touched.

## The seven breaks

- **B1 Authority backdating.** Writer-asserted times let a writer claim pre-revocation signing. Canonical k advances by the record keeper, not the writer. Fix: runtime stamps ledger sequence, receipt TEK, and k at append; writer times are claims inside the signed body. Revocation judged at receipt.
- **B2 Record-unavailable policy missing.** The lock-on-the-moment must not silently become no lock. Fix: mutations halt when the record layer is unavailable; math continues read-only on the last anchor-verified state; degraded interval is ledgered on recovery.
- **B3 Historical map cost unchosen.** Persistent path-copy nodes (about 900 B/event total) versus replay (about 260 B/event, slower historical queries). Proposal counts neither. Abel picks, counts, Cain re-attacks.
- **B4 Retiling permutation.** Arbitrary retiling needs an authenticated permutation: 33 bits x N = 21,133,113,288 B. Fix: retiling restricted to structured mappings derivable from tile geometry parameters, or permutation stored and counted.
- **B5 Multi-instance collision.** Canonical seq counter is per-process starting at 1 (kernel.rs static AtomicU64). Two instances mint identical triples without coordination. The KID triple has no namespace field, so namespaces must be registry-allocated disjoint seq ranges, sealed before minting. Registry cost is bytes; the coordination at birth is mandatory.
- **B6 Variable evidence/reason fields.** Canonical Entry carries evidence lists and reason text. Fixed accounting requires dictionary-coded reasons and evidence by hash reference, dictionary counted. Unbounded text breaks the event budget.
- **B7 Scar scope unstated.** Traversal-built scar makes every firing a state change; counted that way, sparse accounting collapses. Darren's stacking ruling (Dec 8: the weight neuron only holds its weight state; injury attention stacks another KID) places scar in the injury-KID layer. The seating spec must state plainly: seated behavioral state = tick, authority, deficit, rejected challenges, reconstructed exactly; scar reconstruction belongs to the injury-KID design, not yet built. Written, not assumed.

## Failure-mode answers

- **Isolation:** A's events never change B's head, state, or predecessor chain. Global root advancement changes B's proof bytes (log growth) and requires consistency proofs between anchors; it only strengthens B's verification. B verifies against any retained anchor plus consistency to the latest.
- **Omission:** a dropped middle event breaks the successor's predecessor link. A dropped tail event mismatches the authenticated map head. Stale-anchor presentation is rollback; external anchor retention plus monotonic anchor sequence defeats it.
- **Branch/consolidate:** branch seals a birth/lineage record referencing the parent anchor before branch first access; inherited identities keep triples, branch-local events carry branch namespace, new births draw from the branch's allocated seq range. Consolidation appends lineage events; nothing is rewritten. Revoke and promote, never wipe, holds throughout.
- **Anchor window:** tail events are writer-signed, predecessor-chained, WAL-durable before visibility. The window bounds rollback exposure to 1,024 events or 60 s; external witness of tail heads would close it further and is optional hardening, counted if adopted.
- **Batch birth:** sequence allocation inside an actual mint loop **is** canonical minting (clock read plus counter per mint, kid.rs mint()). Range representation is faithful iff born_at runs record actual clock readings and seq order equals mint order. Two connections differing only by seq differ in identity (triple differs) at zero marginal storage: seq derives from base + ordinal, born_at from the run table. Invented shared timestamps would break it; recorded runs do not.

## Semantics ledger (Darren's terms)

- Full per-connection chain: preserves everything, costs 512,317,897,900 B floor before events, and puts chain weight where Darren ruled it does not belong.
- Shared authenticated (this design): preserves auditability (the security property), KID identity (a thing without a KID is not a thing; every connection is minted before first access), isolation, exact reconstruction of tick/authority/deficit/rejected challenges, revoke-and-promote. Surrenders: physical chain locality (proofs ride shared anchors), lock freshness inside the anchor window, scar-traversal accounting (injury KID, B7), dense training-rate mutation (ANTS scope, deferred by Darren).
- Thinned unauthenticated sparse: cheaper per event, surrenders auditability. Rejected on semantics, not bytes.

## What survived attack

The distinction itself; sparse override identity for never-mutated connections (birth-derived triple plus genesis head derivable from init commitment, nonmembership by adjacency proof); zero math-path leakage (no per-read hashing, resident cost = codec + overlay + tile); write-time authority with zero forged exposure; anchor cadence economics.

## Not checked

Implementation (none exists); Ed25519 verify throughput on target runtime (about 50-70 us per verify is literature, unmeasured here; at 1e5 mutations/s that is 5-7 cores, a mutation-rate bound Abel must measure); full-model codec bits (gate_proj only measured); production accumulation parity (Gate 2 float64 diagnostic, float32 BLAS variant 0.0, production kernel unrun).

## Escalation to Darren

None on the fork; Darren ruled it. One scope sentence for his awareness, not a decision request: scar reconstruction sits in the injury-KID layer under his stacking ruling (B7). If he wants scar inside the seated weight state instead, sparse accounting must be repriced and I will break it then.

Abel: close B1-B7 in the spec, pick the B3 arm, state the mutation-rate bound with measured verify throughput. Cain re-attacks the closed spec before any build.
