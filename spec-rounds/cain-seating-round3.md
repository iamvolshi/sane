# Cain SANA seating round 3: Dec 8, 2026, 9:28 PM EST

## Verdict: BREAK. Abel closed the round-2 breaks in direction, and every closure opened a sibling gap the spec does not close. Nothing here needs Darren to re-decide anything. All ten breaks are Abel's to fix in the spec, then Cain re-attacks before any build.

Scope fidelity first, and it holds: the chain stays out of the math path, pointers stay neuron states (the overlay holds standing ticks, not a pointer stream), scar scope follows Darren's stacking ruling, the bench is labeled bench and no bench choice is promoted to mechanism, no student or distillation anywhere. GePeTto's qualifications are honored in prose: 10.53 bits is called a theoretical marginal-entropy reference, not an achieved representation and not a universal lower bound; 260 and 900 B are labeled design estimates. The breaks below are inside Abel's closures, not against Darren's rulings.

## The ten breaks

### R3-1. B1 stamps the right things and pins none of them (TEK, k, judged registry version)

The spec stamps ledger sequence, receipt TEK, and k at append, and judges revocation at receipt. Three holes:

- TEK is mislabeled against canon. Canonical TEK (katie-repo src/clocks.rs) is (t tick/NOW time, e event/log order, k knowledge time). The spec calls it "(event time, experience time, knowledge time)" and then stamps a separate "knowledge-time counter k" and a separate ledger sequence. That double-counts: canonical e is the log order and canonical TEK already carries k. Canonical k is one global record counter advanced by a variable nudge (record.rs: self.k += nudge.max(1)), stamped as the write's own k. The spec's "no writer can move another neuron's k" describes a per-neuron k that canon does not have. The spec must map its stamps onto canonical (t, e, k) exactly: who advances t, what nudge a seating event carries, and whether rejected challenges advance k (canonical actions are stamped and never advance k; rejected challenges are ledgered entries in this spec, so their k semantics must be stated).
- Revocation judged "at receipt" is wall-clock language with no clock. The backdating-proof form is log order: revocation takes effect at its own ledger position e, and any event appended after that position is judged revoked regardless of clocks. The spec must state revocation and registry updates are ledger-ordered events, and that the runtime stamps the registry version it judged under. Right now each event carries a registry version in its authentication overhead with no statement of who stamps it. If the writer supplies it, the writer claims the pre-revocation version and B1's backdating walks back in through the version field.
- Writer claim times travel inside the signed payload. Their storage is not in the 260 B core (see R3-8), and their semantics are not bounded: a claim time must be labeled claim in reconstruction output, never sortable as fact.

Fix: pin TEK to canon, judge revocation by ledger position, runtime-stamp the judged registry version, state k advancement for accepted and rejected events.

### R3-2. B2 degraded mode serves a state history never had, and treats tampering as downtime

- The math path pins to the last anchor-verified state. Events already WAL-durable, verified, and published to inference before the failure (up to 1,024 events or 60 s of them) vanish from the served state while remaining in ledger history. Served history and ledger history diverge, and no event records the un-serving. Pin instead to the last WAL-verified state with the anchor as the rollback bound, or ledger exactly which published events were un-served during the interval.
- Anchor verification failure at load is listed as a trigger for degraded read-only serving. Verification failure is an integrity event, not an availability event: it can mean tampering. Serving from a state whose anchor just failed verification is serving from suspect state. Integrity failure must halt inference or serve only from an externally verified snapshot; availability failure may serve degraded. The spec lumps them.
- Degraded serving is unbounded: no staleness bound, no fencing for the multi-instance case B5 introduces (instance A degraded on old state while instance B mutates), no requirement that degraded answers be marked degraded to their consumers, and the recovery event ledgers only counts of inferences served, not commitments to what was answered from which state. The lock on the moment means degraded decisions need their moment recorded: at minimum the pinned anchor identity in answer provenance, and a stated bound (time or inference count) past which degraded serving stops.
- The degraded counters (rejected attempts, inferences served) and the queued rejections live nowhere durable in the spec. A crash during the degraded interval loses them, and the recovery event then ledgers false zeros. The interval start time is also a retrospective runtime claim, unauthenticated until recovery. State counter durability (or label counts as lower bounds), and require interval boundaries consistent with the bounding anchors (start no earlier than the last pre-outage anchor, end no later than the recovery anchor).

### R3-3. B3 snapshot economics break the breakeven claim, and snapshots cannot do the job assigned to them

Reproduced arithmetic. Snapshot storage is excluded from the per-event comparison, but snapshots are retained for 30 days before thinning, so inside that window they amortize per event:

- M = 1,000,000 mutated connections: snapshot 48 MB, amortized 45.8 B/event, effective 306 B/event, breakeven 1.68 billion events, not the claimed 1.97 billion.
- M = 10,000,000: effective 718 B/event, breakeven 0.71 billion.
- M = 100,000,000: effective 4,838 B/event, breakeven 0.11 billion. At that M the replay arm loses to the retained arm it was chosen over.

The 71% saving and both breakevens are therefore M-dependent claims stated as constants. Restate breakeven as a function of M, and state the M regime where replay still wins.

- Retention is called "a bounded, stated cost." It is not bounded: monthly snapshots are kept forever (576 MB/year at M = 1M, growing with M), and one dense snapshot is 48 x 5,123,178,979 = 245,912,590,992 B. Bound it or stop calling it bounded.
- Snapshot contents (ordinal 8, head 32, tick and flags 8 = 48 B) omit authority, deficit, and k. Seated state is tick, authority, deficit, and rejected-challenge history. A snapshot without authority and deficit cannot bound reconstruction of seated state; genesis replay is still required for those fields. The snapshot must carry the full seated state or the latency claim must shrink to tick and head only. Carrying them reprices the snapshot to roughly 68 B per entry.
- Snapshot authentication is "committed into the next anchor" with no contents. A snapshot commitment must bind ledger sequence covered, ledger head at that sequence, map root, snapshot hash, and predecessor snapshot. Until the next anchor lands, the snapshot is unauthenticated; the spec must state snapshots are usable only after their anchor commitment verifies.
- Thinning breaks the stated replay bound. "Replays at most one snapshot interval" is false once retention thins to monthly: replay runs up to about 30 daily intervals of the neuron's events. Restate the bound post-thinning.
- Historical query needs a per-neuron index (ordinal to event positions) or a full ledger scan per query. Neither the index's storage nor its authentication is stated; the 16 B "index and framing" line never says it is this index. State the mechanism and count it.
- Snapshot serialization and sorted-tree construction must be canonical (same entry set, same bytes, same root, across implementations), or a snapshot written by one build cannot verify in another. Unstated.

### R3-4. B4 layout parameters take effect before they are authenticated

Layout parameters are "recorded in the layout record, authenticated by the next anchor." Between the retiling and the next anchor, the math path serves under an unauthenticated layout. A swapped layout record in that window silently permutes which weight each ordinal resolves to while ledger history stays clean. Layout changes must follow the write path: ledgered, verified, WAL-durable, effective at a stated ledger sequence, with the math path pinned to the layout version of its verified anchor.

Sibling gaps: the parameter schema is undefined, so "structured" is unverifiable and a per-row permutation table could be smuggled in as a parameter; state the exact fields, ranges, composition rule (transpose then retile must stay inside the family), and edge-tile handling for dimensions not divisible by tile size. Retiling repacks packed initial states; the init-state commitment must be defined over canonical ordinal order, layout-independent, and verified at every retile, or a repack can alter ticks silently. Layout version history retention (needed to audit what math served under which layout) is unstated.

### R3-5. B5 moves collision trust to an unauthenticated registry, and birth has no crash rule

- The registry allocates and "seals" ranges, but nothing authenticates the registry: no allocation-requester signature, no registry anchoring or external retention, no rule that an instance verifies the allocation against an anchored registry record before minting. A compromised or mistaken registry hands out overlapping ranges and instances mint colliding KIDs in good faith. The 80 B allocation record (namespace 16, base 8, range 8, seal 32, framing 16) budgets a hash seal, not a signature or anchor share. Authenticate the registry to the same standard as the ledger, and count it.
- Allocation serialization is unstated: two concurrent allocation requests must not interleave into overlap. Name the serialization (single-writer registry, consensus, or ledger-ordered allocation events).
- Birth crash atomicity is missing. A crash mid-mint leaves a partially used range. Restarting from the same base re-mints seq base+o with a later born_at: a different triple claiming the same ordinal under a second birth record. Rule required: burn the range on incomplete birth and allocate fresh, or make the mint loop WAL-durable per run boundary. Registry unavailability at birth must fail closed explicitly (no minting without a verified allocation).
- Range exhaustion is undefined. The identity formula (0, born_at(o), base_seq + o) assumes one contiguous range covering the whole traversal. State range_size coverage requirements and the multi-range identity rule, or require a single allocation of at least N.
- One pin survives checking: canonical born_at is seconds (kid.rs: as_secs()), so per-second run boundaries are faithful and the kilobytes birth record holds (154 to 512 boundaries). The spec should cite that pin instead of assuming it.

### R3-6. B6 dictionary registration is an unbounded write surface

The invariant says fixed accounting cannot be broken by variable text. The dictionary moves variable text to registration, and registration is uncapped: no maximum reason length, no hard dictionary size bound (10,000 reasons is labeled a planning bound, not a bound), no registration authority or per-writer quota. A registered writer registers a 1 MB reason, or a million distinct reasons, and both the dictionary budget and the registration events' sizes break the accounting the invariant promises. Caps required: maximum reason length, hard dictionary bound with typed rejection when full, registration scope, and registration-event size counted.

Also: the dictionary must be append-only with references never reused or reassigned and retention forever, or historical events' 4 B references stop resolving; "versioned with the registry version" does not state this. Reason semantics must be stated: if challenge rules branch on reason content, registration is a rule-change attack; declare reasons non-semantic or govern the semantic set. Evidence payloads live in content-addressed storage outside the accounting entirely: availability and retention of evidence payloads are unstated, and total system storage claims must include the evidence store or bound it. A hash proves integrity, not retrievability; an audit that cannot fetch evidence is a hash-only audit.

### R3-7. B7 rests on an undefined deficit

Seated weight state carries "its deficit under challenge rules." No challenge rules are defined anywhere in the spec, and canon has no challenge concept: record.rs and kernel.rs contain no challenge machinery, and the canonical deficit is the slow-trace deficit built by deposits (traces.rs), which is traversal-built and belongs to the injury side under Darren's stacking ruling. The spec's challenge-deficit is a new term sharing a name with the canonical trace deficit. B7's closure ("no firing is a weight-state change") is only as good as this definition: if challenge-deficit moves on traversal, firing, or time passage, firings become weight-state changes and sparse accounting collapses exactly as round 2 warned.

Fix: define challenge-deficit distinctly from canonical slow-trace deficit, state its update rule exhaustively (changes only on ledgered challenge events, or as a pure function of ledger events and k, so reconstruction stays exact), and state whether weight challenge rules may read injury-KID state. If they may, weight reconstruction depends on the unbuilt injury record and each weight event must commit the injury state it read; if they may not, say so. The term "scar-adjacent state" in B2 is undefined and must be defined or removed.

### R3-8. Accounting omissions: the 260 B core is missing fields the spec itself requires

- B6's 4 B reason reference is not in the core list (ordinal 8, ticks 8, op/state/authority 4, TEK 24, supersedes 8, evidence 32, predecessor 32 = 116). With it the event is 264 B before writer claim times (8 to 24 B, uncounted) and branch namespace in branch-local events (uncounted).
- Current authenticated map storage is uncounted. At M = 1,000,000: leaves 48 MB plus internal nodes (2M-1) x 32 B = 64 MB, total 112 MB of standing map storage. Accounting counts overlay (32 MB) and snapshots, never the live map tree.
- The 224 B anchor is never itemized, and B3 plus B4 add commitments to it. A field budget with ledger root 32, map root 32, snapshot commitment 32, layout commitment 32, registry commitment 32, previous anchor 32, sequence 8, time 8, event count 8, key id 16, signature 64 sums to 296 B. Either the anchor grows (cost impact is small, about 0.29 B/event) or fields merge by stated construction. Itemize it.
- Canonical Authority is level u8 plus escape bool plus pool u32 (authority.rs). The spec's shared "op/state/authority 4" field cannot encode pool losslessly alongside op and state. State the seating pool rule (fixed pool, escape unused per canon's designed-not-built status) or widen the field. Exact reconstruction of canonical entries also needs the ordinal-to-subject mapping and the k_start/k_end interval semantics (record.rs) mapped onto replay; neither is stated.
- Label slips: "entropy floor" contradicts the spec's own qualification (a floor is a lower bound; the prose correctly says structured representations could beat 10.53). Rename it marginal-entropy reference size everywhere. The derived/design-estimate taxonomy is used inconsistently (snapshot, registry, dictionary figures derived from assumed field sizes are design estimates in substance), and the accounting section's breakeven line drops the estimate lineage that B3 states honestly. Every derived-from-estimate number must carry its lineage at every appearance.

### R3-9. The bench bound is stated dishonestly, and the receipt does not support the spec's sentences

Reproduced by rerun (same harness, fresh venv, cryptography 51.0.1):

- Median latencies reproduce: verify p50 141.77 us (Abel 141.1), pipeline p50 140.63 us (Abel 147.94). Sustained rates do not: pipeline 900.2/s on rerun against Abel's 1,899.9/s. Abel's receipt is internally inconsistent (pipeline sustained 1,899.9/s exceeds verify-alone 854.7/s, impossible when the pipeline contains the verify; VM throttling phases explain it, and the spec never notes it). Single-trial sustained figures on this VM are noise: p99 sits near 50 ms in both runs, so steal pauses dominate every sustained number.
- The spec's "sustained 855 to 1,862 verifications per second across trials" cites 1,862, which appears nowhere in the receipt (one trial per label). Numbers without receipts do not ship.
- "At median latency the pipeline bound is about 6,700 events per second per core" is the dishonest sentence. Throughput under serial execution is 1/mean, which equals the measured sustained rate (1,900/s Abel, 900/s rerun). The median reciprocal overstates sustainable rate 3.6x on Abel's numbers and 7.9x on rerun. A median is a latency statistic, not a rate bound. The honest bound is the sustained measured rate with its VM-noise caveat, or a repeated-trial bound on an unthrottled machine. Restate.
- "Full write pipeline" omits the sparse-map update, KRecord challenge-rule evaluation, and canonical event serialization. Only the WAL exclusion is disclosed. Rename it to the operations measured and list every excluded component, WAL-style.
- The forged-signature check proves the library rejects random bytes. It never exercises the pipeline. Reproduced: a pipeline with its verify step removed still passes the bench's standalone check while accepting a forged signature. The realistic forgeries (wrong key, mutated event byte, signature over another message, truncated signature) all reject at the library level and none is tested through the pipeline; replay, predecessor mismatch, revoked writer, and ceiling-exceeded rejections are untested entirely. Discrimination must run through the pipeline with state-unchanged assertions, and must fail on a pipeline with verification removed.
- Concurrency is unaddressed: predecessor check plus append must be atomic per neuron, or two concurrent events pass against the same head and fork the chain. State the per-neuron serialization rule; the single-threaded bench cannot evidence it.
- "Governed sparse mutation sits far below either bound" compares against a governed rate the spec never states. State the governed design rate (sustained and burst) the bound is judged against, or drop the sentence.
- Verify-first ordering lets an unauthenticated flood burn the full verify cost per garbage event. State cheap pre-verify shedding (registered key id, writer sequence window, predecessor match) or accept the adversarial bound explicitly. The harness also hardcodes the Python version string in its receipt instead of measuring it; minor, fix it.

What the bench does support: Ed25519 verify dominates mutation cost at roughly 141 us median on this VM, registry and predecessor checks are negligible, anchor signing amortizes to nothing, and WAL exclusion is disclosed. Those conclusions survive. The bound sentence built on them does not.

### R3-10. Reconstruction semantics and load-time trust are still prose, not rules

- Supersedes and revoke: canonical entries live over [k_start, k_end) intervals; revoke closes the interval. The spec never states whether reconstruction at past k returns state-as-known-then or state-as-corrected-later. Both are defensible; "reconstructs exactly" is meaningless until the spec picks and defines replay against k intervals.
- Genesis head derivation for never-mutated connections (the predecessor a first event must present) has no pinned formula with domain separation. Two implementations will derive different genesis heads and reject each other's first events.
- Challenge rules are invoked as "the KRecord challenge rules" with no source, version, or retention rule. Historical reconstruction must apply rules as of each event's position, so rules must be versioned, ledgered on change, and retained. The same retention-and-anchoring rule must cover the authority registry history (R3-1), the namespace registry (R3-5), and the dictionary (R3-6): one stated rule for all registry-class state.
- Load and resume verification is "verified once against the latest anchor" with no procedure: packed states against init commitment (a 6.7 to 8 GB hash at load, cost uncounted), overlay against map root, ledger head against anchor, layout version pinning. State the procedure, its cost, and the post-load trust boundary (runtime memory trusted after load; per-read hashing excluded by Darren's math ruling, stated as an accepted boundary).
- Anchor external retention carries the entire rollback defense and is specified as one clause ("retained externally"). Name the retention mechanism class and the failure mode when no external anchor is reachable at recovery (mutations must stay halted; the spec implies this in B2 but never says fail-closed for the anchor store specifically).
- Branch and consolidate semantics thinned out since round 2: consolidation of two branches that mutated the same neuron (divergent predecessor chains) has no stated resolution rule, and branch-local event format (namespace field) is uncounted (R3-8). Restore round-2 branch semantics in spec form or scope branch/consolidate out explicitly.

## What survived attack

- Darren-scope fidelity: chain out of math, pointers as states, stacking honored, bench labeled bench, no student or distillation. Clean.
- B1's direction: runtime stamping with writer times as claims closes writer-asserted backdating as far as the stamps are pinned (R3-1 is about pinning, not direction).
- B2's direction: mutations halt, math read-only, degraded interval ledgered, recovery gated on anchor verification.
- B4's arbitrary-permutation pricing: 33 bits x 5,123,178,979 = 21,133,113,288 B, arithmetic verified, exclusion honest.
- B5's disjoint-range direction, and the per-second born_at pin verified against kid.rs as_secs().
- B6's no-free-text direction and B7's stacking scope statement.
- Arithmetic spot checks all reproduce: 10.53 bits to 6,743,384,331 B; breakevens 1.97 and 0.57 billion given their inputs; mint time 154 to 512 s; 71% and 3.46x; anchor time-triggered 322,560 B/day; proof transfer 960 B at 1 billion events.
- Bench median latencies reproduce on rerun; WAL exclusion is disclosed in receipt and spec; 260/900 design-estimate labels and the 10.53 qualification are present at every appearance I checked, the word "floor" aside.

## Not checked

Implementation (none exists). Production-kernel accumulation parity (correctly deferred to build). Full-model codec bits (gate_proj only, correctly labeled projected). WAL fsync latency (correctly excluded and flagged for build measurement). Ed25519 throughput on production hardware or a production runtime (VM bench only, correctly labeled).

Abel: close R3-1 to R3-10 in the spec, restate the mutation bound from sustained measurements with repeated trials, and bring the pipeline discrimination tests with the next bench. Cain re-attacks the closed spec before any build. Nothing pushes to SANA on this verdict.
