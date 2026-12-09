"""SANA event formats (spec v2 section 4). Byte-pinned constructions.

Core 123 B + payload + 64 B Ed25519 signature over (core || payload).
All integers little-endian. Runtime stamps e, receipt t, k at append;
writer-asserted times are payload claims, never record facts.
"""
from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass

CORE_SIZE = 123
SIG_SIZE = 64
_CORE = struct.Struct("<Qq16sQBBQ32s24sIQI B".replace(" ", ""))
assert _CORE.size == CORE_SIZE, _CORE.size

OP_OPEN, OP_CLOSE, OP_SEAT = 0, 1, 2
OP_CANDIDATE, OP_REAFFIRM = 3, 4
OP_REGISTRY, OP_DEGRADED, OP_BRANCH, OP_CONSOLIDATE, OP_LAYOUT = 5, 6, 7, 8, 9

FLAG_BRANCH_LOCAL = 0x01

FIELD_BIAS = 2**31 - 1
FIELD_INJURY_PRESSURE = 2**31 + 2
FIELD_INJURY_SCAR = 2**31 + 3
FIELD_INJURY_DEFICIT = 2**31 + 4
MAX_WEIGHT_FIELDS = 2**31 - 2


class Reject(Exception):
    """Typed rejection at append. Rejected events never ledger."""

    def __init__(self, kind: str):
        super().__init__(kind)
        self.kind = kind


@dataclass
class Event:
    e: int
    receipt_t: int
    writer_key_id: bytes  # 16
    writer_seq: int
    op: int
    flags: int
    registry_version: int
    prev_hash: bytes  # 32
    kid: bytes  # 24
    field_id: int
    k: int
    payload: bytes
    signature: bytes = b""

    def core_bytes(self) -> bytes:
        return _CORE.pack(
            self.e, self.receipt_t, self.writer_key_id, self.writer_seq,
            self.op, self.flags, self.registry_version, self.prev_hash,
            self.kid, self.field_id, self.k, len(self.payload), 0)

    def signed_bytes(self) -> bytes:
        return self.core_bytes() + self.payload

    def leaf_hash(self) -> bytes:
        return hashlib.sha256(self.signed_bytes() + self.signature).digest()

    def serialize(self) -> bytes:
        if len(self.signature) != SIG_SIZE:
            raise ValueError("event must be signed before serialization")
        return self.signed_bytes() + self.signature

    @classmethod
    def parse(cls, data: bytes) -> "Event":
        if len(data) < CORE_SIZE + SIG_SIZE:
            raise ValueError("event too short")
        (e, receipt_t, key_id, seq, op, flags, version, prev_hash,
         kid, field_id, k, payload_len, reserved) = _CORE.unpack(data[:CORE_SIZE])
        if reserved != 0:
            raise ValueError("core reserved byte nonzero")
        end = CORE_SIZE + payload_len
        if len(data) != end + SIG_SIZE:
            raise ValueError("event length mismatch")
        return cls(e=e, receipt_t=receipt_t, writer_key_id=key_id,
                   writer_seq=seq, op=op, flags=flags,
                   registry_version=version, prev_hash=prev_hash, kid=kid,
                   field_id=field_id, k=k, payload=data[CORE_SIZE:end],
                   signature=data[end:])


# --- Mutation payload (ops 0-4): 27 B ---
_MUT = struct.Struct("<IHHII B H Q".replace(" ", ""))
assert _MUT.size == 27


@dataclass
class Mutation:
    value_tick: int  # u32; 0 = unaddressed zero (birth opens only)
    authority_milli: int
    dock_milli: int
    source_ref: int
    reason_ref: int
    evidence_flags: int
    grid_id: int
    supersedes: int

    def pack(self) -> bytes:
        return _MUT.pack(self.value_tick, self.authority_milli,
                         self.dock_milli, self.source_ref, self.reason_ref,
                         self.evidence_flags, self.grid_id, self.supersedes)

    @classmethod
    def unpack(cls, payload: bytes) -> "Mutation":
        if len(payload) != _MUT.size:
            raise Reject("payload_length")
        return cls(*_MUT.unpack(payload))


# --- Registry payloads (op 5, first byte = subtype) ---
ST_ALLOCATION, ST_DICTIONARY, ST_RULES, ST_REVOCATION = 0, 1, 2, 3
ST_IMPORT, ST_BIRTH_SEAL, ST_SNAPSHOT, ST_INJURY_MINT = 4, 5, 6, 7
ST_WRITER, ST_ROTATION, ST_GENESIS, ST_BURN = 8, 9, 10, 11
ST_TICK_EXT, ST_GRID, ST_PARAMS = 12, 13, 14

SCOPE_REGISTRY, SCOPE_MINT, SCOPE_CONSOLIDATE, SCOPE_RECORD = 1 << 2, 1 << 3, 1 << 4, 1 << 5

SUBTYPE_SCOPE = {
    ST_ALLOCATION: SCOPE_REGISTRY, ST_DICTIONARY: SCOPE_REGISTRY,
    ST_RULES: SCOPE_REGISTRY, ST_REVOCATION: SCOPE_REGISTRY,
    ST_IMPORT: SCOPE_REGISTRY, ST_BIRTH_SEAL: SCOPE_RECORD,
    ST_SNAPSHOT: SCOPE_RECORD, ST_INJURY_MINT: SCOPE_MINT,
    ST_WRITER: SCOPE_REGISTRY, ST_ROTATION: SCOPE_REGISTRY,
    ST_GENESIS: SCOPE_RECORD, ST_BURN: SCOPE_RECORD,
    ST_TICK_EXT: SCOPE_REGISTRY, ST_GRID: SCOPE_REGISTRY,
    ST_PARAMS: SCOPE_REGISTRY,
}


def pack_allocation(namespace: int, base: int, size: int, requester: bytes) -> bytes:
    return struct.pack("<BQQQ8s16s", ST_ALLOCATION, namespace, base, size,
                       b"\x00" * 8, requester)


def pack_writer(key_id: bytes, pubkey: bytes, scope: int, ceiling_milli: int,
                source_ref: int, sustained: int, burst: int) -> bytes:
    return struct.pack("<B16s32sIHI II".replace(" ", ""), ST_WRITER, key_id,
                       pubkey, scope, ceiling_milli, source_ref, sustained, burst)


def pack_burn(namespace: int, base: int, size: int) -> bytes:
    return struct.pack("<BQQQ", ST_BURN, namespace, base, size)


def pack_dictionary(kind: int, string: bytes) -> bytes:
    return struct.pack("<BBH", ST_DICTIONARY, kind, len(string)) + string


def pack_rules(version: int, grid_milli: int, dock_source: int) -> bytes:
    return struct.pack("<BQHB", ST_RULES, version, grid_milli, dock_source)


def pack_revocation(key_id: bytes) -> bytes:
    return struct.pack("<B16s", ST_REVOCATION, key_id)


def pack_import(checkpoint_hash: bytes, traversal_hash: bytes,
                init_commitment: bytes, tensor_count: int, tick_hash: bytes) -> bytes:
    return struct.pack("<B32s32s32sI32s", ST_IMPORT, checkpoint_hash,
                       traversal_hash, init_commitment, tensor_count, tick_hash)


def pack_birth_seal(seal: bytes, base_seq: int, run_hash: bytes,
                    heads: bytes, registry_root: bytes,
                    injury_base: int, injury_size: int) -> bytes:
    return struct.pack("<B32sQ32s32s32sQQ", ST_BIRTH_SEAL, seal, base_seq,
                       run_hash, heads, registry_root, injury_base, injury_size)


def pack_injury_mint(ordinal: int, parent_kid: bytes, seq: int) -> bytes:
    return struct.pack("<BQ24sQ", ST_INJURY_MINT, ordinal, parent_kid, seq)


def pack_rotation(old_key_id: bytes, new_key_id: bytes, new_pubkey: bytes) -> bytes:
    return struct.pack("<B16s16s32s", ST_ROTATION, old_key_id, new_key_id, new_pubkey)


def pack_tick_ext(codes: list[int]) -> bytes:
    return struct.pack("<BI", ST_TICK_EXT, len(codes)) + b"".join(
        struct.pack("<H", c) for c in codes)


def pack_grid(milli: int) -> bytes:
    return struct.pack("<BH", ST_GRID, milli)


def pack_params(params_hash: bytes, count: int, final_end: int,
                runs: list[tuple[int, int, bytes]]) -> bytes:
    out = [struct.pack("<B32sQQI", ST_PARAMS, params_hash, count, final_end, len(runs))]
    for start, width, h in runs:
        out.append(struct.pack("<QQ32s", start, width, h))
    return b"".join(out)


def pack_genesis(writers: list[bytes], anchor_key_id: bytes, anchor_pubkey: bytes,
                 grid_milli: int = 100, namespace: int = 0,
                 rules_version: int = 1, extra_grids: list[int] | None = None) -> bytes:
    out = [struct.pack("<BI", ST_GENESIS, len(writers))]
    for w in writers:
        out.append(struct.pack("<I", len(w)) + w)
    out.append(struct.pack("<16s32sHQ Q".replace(" ", ""), anchor_key_id,
                           anchor_pubkey, grid_milli, namespace, rules_version))
    if extra_grids is not None:
        out.append(struct.pack("<I", len(extra_grids)))
        for m in extra_grids:
            out.append(struct.pack("<H", m))
    return b"".join(out)


# --- Op 6 degraded record: 97 B fixed + burns appendix ---
_DEGRADED = struct.Struct("<QQ32sQQ32sB")
assert _DEGRADED.size == 97
EVIDENCE_START_ESTIMATED = 0x01
EVIDENCE_VOIDING = 0x02


def degraded_commitment(start_e: int, end_e: int, count: int,
                        burns: list[tuple[bytes, int]]) -> bytes:
    h = hashlib.sha256()
    h.update(struct.pack("<QQQ I".replace(" ", ""), start_e, end_e, count, len(burns)))
    for key_id, max_seq in burns:
        h.update(struct.pack("<16sQ", key_id, max_seq))
    return h.digest()


def pack_degraded(start_e: int, end_e: int, pinned_head: bytes,
                  rejected_count: int, inference_count: int,
                  commitment: bytes, evidence_flags: int,
                  burns: list[tuple[bytes, int]]) -> bytes:
    burns = sorted(burns, key=lambda b: b[0])
    out = [_DEGRADED.pack(start_e, end_e, pinned_head, rejected_count,
                          inference_count, commitment, evidence_flags),
           struct.pack("<I", len(burns))]
    for key_id, max_seq in burns:
        out.append(struct.pack("<16sQ", key_id, max_seq))
    return b"".join(out)


def unpack_degraded(payload: bytes):
    if len(payload) < 101:
        raise Reject("payload_length")
    start_e, end_e, head, rejected, inferences, commitment, flags = \
        _DEGRADED.unpack(payload[:97])
    (n,) = struct.unpack("<I", payload[97:101])
    if len(payload) != 101 + 24 * n:
        raise Reject("payload_length")
    burns = []
    for i in range(n):
        key_id, max_seq = struct.unpack("<16sQ", payload[101 + 24 * i:125 + 24 * i])
        burns.append((key_id, max_seq))
    if burns != sorted(burns, key=lambda b: b[0]) or \
            len({b[0] for b in burns}) != n:
        raise Reject("burns_not_sorted_distinct")
    return start_e, end_e, head, rejected, inferences, commitment, flags, burns


# --- Op 9 layout ---
def pack_layout(tensor_id: int, tile_rows: int, tile_cols: int,
                shard_axis: int, transpose: int, supersedes: int) -> bytes:
    return struct.pack("<IHHBBQ", tensor_id, tile_rows, tile_cols,
                       shard_axis, transpose, supersedes)


# --- Op 8 consolidation ---
def pack_consolidation(branch_id: int, alloc_base: int, alloc_size: int,
                       head_a: bytes, head_b: bytes, commitment: bytes,
                       lineage: list[tuple[int, int]], branch_root: bytes) -> bytes:
    out = [struct.pack("<QQQ32s32s32sI", branch_id, alloc_base, alloc_size,
                       head_a, head_b, commitment, len(lineage))]
    for b_ord, m_ord in lineage:
        out.append(struct.pack("<QQ", b_ord, m_ord))
    out.append(branch_root)
    return b"".join(out)


def unpack_consolidation(payload: bytes):
    if len(payload) < 8 * 3 + 96 + 4 + 32:
        raise Reject("payload_length")
    branch_id, base, size, head_a, head_b, commitment, n = struct.unpack(
        "<QQQ32s32s32sI", payload[:124])
    if len(payload) != 124 + 16 * n + 32:
        raise Reject("payload_length")
    lineage = [struct.unpack("<QQ", payload[124 + 16 * i:140 + 16 * i])
               for i in range(n)]
    return branch_id, base, size, head_a, head_b, commitment, lineage, payload[-32:]


def key_id_of(pubkey: bytes) -> bytes:
    return hashlib.sha256(pubkey).digest()[:16]


def make_kid(birth_tick: int, born_at_unix: int, seq: int) -> bytes:
    """Canonical KID: three big-endian u64 (kid.py / store.rs)."""
    return struct.pack(">QQQ", birth_tick, born_at_unix, seq)
