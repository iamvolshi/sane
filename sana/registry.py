"""SANA registry state (spec v2 section 5).

Writers, allocations, dictionaries, grids, params. The registry root
authenticates this state in every anchor. All validation raises
events.Reject with a typed kind; rejected events never ledger.
"""
from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass, field

from sana.events import (
    Reject, SCOPE_RECORD, SCOPE_REGISTRY, key_id_of,
)

DICT_SOURCE, DICT_REASON = 0, 1
GENESIS_SOURCES = {0: None, 1: "birth", 2: "injury-runtime"}  # 0 = anchor writer only
BRANCH_GENESIS_SOURCES = {0: None, 1: "branch-import", 2: "injury-runtime", 3: "birth"}
REASON_TRUNCATION = 1


@dataclass
class Writer:
    key_id: bytes
    pubkey: bytes
    scope: int
    ceiling_milli: int
    source_ref: int
    sustained: int
    burst: int
    introduced_version: int = 0
    revoked_at: int = 0  # 0 = standing


@dataclass
class Allocation:
    namespace: int
    base: int
    size: int
    requester: bytes
    burned: bool = False
    superseded: bool = False


@dataclass
class Registry:
    namespace: int = 0
    version: int = 0
    writers: dict[bytes, Writer] = field(default_factory=dict)
    system_key_id: bytes = b""
    anchor_key_id: bytes = b""
    anchor_key_history: set[bytes] = field(default_factory=set)
    allocations: list[Allocation] = field(default_factory=list)
    dictionaries: dict[int, dict[int, bytes]] = field(default_factory=dict)
    grids: dict[int, int] = field(default_factory=dict)  # id -> milli
    active_grid_id: int = 0
    rules_version: int = 1
    params: dict[bytes, int] = field(default_factory=dict)  # hash -> count
    tick_codes: list[int] = field(default_factory=list)
    genesis_done: bool = False
    import_done: bool = False
    seal_done: bool = False
    branch: bool = False

    # --- root serialization ---
    def root_bytes(self) -> bytes:
        out = []
        writers = sorted(self.writers.values(), key=lambda w: w.key_id)
        out.append(struct.pack("<I", len(writers)))
        for w in writers:
            out.append(struct.pack("<16s32sIHI IIQQ".replace(" ", ""),
                                   w.key_id, w.pubkey, w.scope, w.ceiling_milli,
                                   w.source_ref, w.sustained, w.burst,
                                   w.introduced_version, w.revoked_at))
        allocs = sorted(self.allocations,
                        key=lambda a: (a.base, a.size, a.namespace, a.requester))
        out.append(struct.pack("<I", len(allocs)))
        for a in allocs:
            out.append(struct.pack("<QQQ16sB", a.namespace, a.base, a.size,
                                   a.requester, 1 if a.burned else 0))
        entries = []
        for kind in sorted(self.dictionaries):
            for did in sorted(self.dictionaries[kind]):
                entries.append((kind, did, self.dictionaries[kind][did]))
        out.append(struct.pack("<I", len(entries)))
        for kind, did, s in entries:
            out.append(struct.pack("<BIH", kind, did, len(s)) + s)
        out.append(struct.pack("<I", len(self.grids)))
        for gid in sorted(self.grids):
            out.append(struct.pack("<IH", gid, self.grids[gid]))
        params = sorted((h, c) for h, c in self.params.items() if c > 0)
        out.append(struct.pack("<I", len(params)))
        for h, c in params:
            out.append(struct.pack("<32sQ", h, c))
        return b"".join(out)

    def root(self) -> bytes:
        return hashlib.sha256(self.root_bytes()).digest()

    # --- writers ---
    def _validate_writer_fields(self, key_id, pubkey, scope, ceiling,
                                source_ref, sustained, burst,
                                genesis=False):
        if key_id != key_id_of(pubkey):
            raise Reject("key_id_derivation")
        if scope & ~0b1111100:
            raise Reject("scope_bits")
        if ceiling > 1000:
            raise Reject("ceiling")
        if genesis:
            allowed = BRANCH_GENESIS_SOURCES if self.branch else GENESIS_SOURCES
            if source_ref not in allowed:
                raise Reject("source_ref")
            if source_ref == 0 and key_id != self.anchor_key_id:
                raise Reject("source_ref")
        else:
            if source_ref != 0 and source_ref not in self.dictionaries.get(DICT_SOURCE, {}):
                raise Reject("source_ref")
            if source_ref == 0 and key_id != self.anchor_key_id:
                raise Reject("source_ref")
            birth_id = 3 if self.branch else 1
            if source_ref == birth_id:
                raise Reject("birth_source_bar")

    def register_writer(self, key_id, pubkey, scope, ceiling, source_ref,
                        sustained, burst, signer_key_id, supersedes=0,
                        genesis=False):
        self._validate_writer_fields(key_id, pubkey, scope, ceiling,
                                     source_ref, sustained, burst, genesis)
        existing = self.writers.get(key_id)
        if existing is not None and not supersedes:
            raise Reject("duplicate_writer")
        if key_id in self.anchor_key_history:
            raise Reject("anchor_writer_bar")
        if existing is not None and existing.revoked_at:
            raise Reject("writer_revoked")
        if scope & SCOPE_RECORD and signer_key_id != self.system_key_id and not genesis:
            raise Reject("bit5_grant")
        if key_id == self.system_key_id and existing is not None:
            if not (scope & SCOPE_REGISTRY and scope & SCOPE_RECORD):
                raise Reject("system_writer_bits")
            if sustained < 1 or burst < 1:
                raise Reject("system_writer_rates")
        self.version += 1
        self.writers[key_id] = Writer(
            key_id, pubkey, scope, ceiling, source_ref, sustained, burst,
            introduced_version=self.version,
            revoked_at=existing.revoked_at if existing else 0)

    def revoke_writer(self, key_id, e):
        w = self.writers.get(key_id)
        if w is None:
            raise Reject("unknown_writer")
        if key_id == self.system_key_id:
            raise Reject("system_writer_revoke")
        if key_id in self.anchor_key_history:
            raise Reject("anchor_writer_revoke")
        if w.revoked_at:
            raise Reject("writer_revoked")
        self.version += 1
        w.revoked_at = e

    def rotate_anchor(self, old_key_id, new_key_id, new_pubkey, signer_key_id):
        if old_key_id != self.anchor_key_id or signer_key_id != old_key_id:
            raise Reject("rotation_signer")
        if new_key_id != key_id_of(new_pubkey):
            raise Reject("key_id_derivation")
        if new_key_id in self.writers:
            raise Reject("duplicate_writer")
        old = self.writers.get(old_key_id)
        self.version += 1
        if old is not None:
            old.revoked_at = self.version  # revoked_at carries version here; e stamped by caller via note
        self.writers[new_key_id] = Writer(
            new_key_id, new_pubkey, SCOPE_REGISTRY, 1000, 0, 1, 1,
            introduced_version=self.version)
        self.anchor_key_id = new_key_id
        self.anchor_key_history.add(new_key_id)

    # --- allocations ---
    def allocate(self, namespace, base, size, requester, supersedes_alloc=None):
        if namespace != self.namespace:
            raise Reject("namespace")
        if base < 1:
            raise Reject("allocation_base")
        if size < 1:
            raise Reject("allocation_size")
        if base + size > 2**64:
            raise Reject("allocation_overflow")
        for a in self.allocations:
            if supersedes_alloc is not None and a is supersedes_alloc:
                continue
            if base < a.base + a.size and a.base < base + size:
                raise Reject("allocation_overlap")
        self.version += 1
        alloc = Allocation(namespace, base, size, requester)
        self.allocations.append(alloc)
        if supersedes_alloc is not None:
            supersedes_alloc.superseded = True
        return alloc

    def burn(self, namespace, base, size, minted_ranges):
        for a in self.allocations:
            if a.namespace == namespace and a.base == base and a.size == size:
                if a.burned:
                    raise Reject("double_burn")
                for lo, hi in minted_ranges:
                    if lo < a.base + a.size and a.base < hi:
                        raise Reject("burn_minted")
                self.version += 1
                a.burned = True
                return a
        raise Reject("burn_no_match")

    # --- dictionaries / grids / params ---
    def register_dictionary(self, kind, string: bytes):
        if len(string) > 256:
            raise Reject("dictionary_length")
        d = self.dictionaries.setdefault(kind, {})
        if string in d.values():
            raise Reject("duplicate_dictionary_entry")
        self.version += 1
        new_id = (max(d) + 1) if d else (2 if kind == DICT_REASON else 3)
        if kind == DICT_SOURCE and not self.branch and new_id < 3:
            new_id = 3
        d[new_id] = string
        return new_id

    def register_grid(self, milli):
        # Pinned KRecord: grid must divide 1.0 (1/g integer).
        if milli <= 0 or milli > 1000 or 1000 % milli != 0:
            raise Reject("grid_must_divide_1")
        if milli in self.grids.values():
            raise Reject("duplicate_grid")
        self.version += 1
        gid = (max(self.grids) + 1) if self.grids else 0
        self.grids[gid] = milli
        return gid

    def register_params(self, params_hash, count):
        self.version += 1
        self.params[params_hash] = count

    def extend_ticks(self, codes):
        if not codes:
            raise Reject("tick_ext_empty")
        if codes != sorted(codes) or len(set(codes)) != len(codes):
            raise Reject("tick_ext_order")
        if any(c in self.tick_codes for c in codes):
            raise Reject("tick_ext_duplicate")
        self.version += 1
        self.tick_codes.extend(codes)

    # --- genesis ---
    def apply_genesis(self, payload: bytes, branch=False):
        if self.genesis_done:
            raise Reject("genesis_singleton")
        self.branch = branch
        off = 1
        (count,) = struct.unpack_from("<I", payload, off); off += 4
        writer_payloads = []
        for _ in range(count):
            (ln,) = struct.unpack_from("<I", payload, off); off += 4
            writer_payloads.append(payload[off:off + ln]); off += ln
        anchor_key_id, anchor_pubkey, grid_milli, namespace, rules_v = \
            struct.unpack_from("<16s32sHQQ", payload, off); off += 16 + 32 + 2 + 8 + 8
        extra_grids = []
        if off < len(payload):
            (n,) = struct.unpack_from("<I", payload, off); off += 4
            for _ in range(n):
                (m,) = struct.unpack_from("<H", payload, off); off += 2
                extra_grids.append(m)
        if off != len(payload):
            raise Reject("payload_length")
        if namespace != self.namespace:
            raise Reject("namespace")
        if anchor_key_id != key_id_of(anchor_pubkey):
            raise Reject("key_id_derivation")
        self.anchor_key_id = anchor_key_id
        self.anchor_key_history.add(anchor_key_id)
        # Synthesized dictionaries.
        if branch:
            self.dictionaries[DICT_SOURCE] = {1: b"branch-import", 2: b"injury-runtime", 3: b"birth"}
        else:
            self.dictionaries[DICT_SOURCE] = {1: b"birth", 2: b"injury-runtime"}
        self.dictionaries[DICT_REASON] = {REASON_TRUNCATION: b"truncation"}
        for m in [grid_milli, *extra_grids]:
            if m <= 0 or m > 1000 or 1000 % m != 0:
                raise Reject("grid_must_divide_1")
        self.grids[0] = grid_milli
        for m in extra_grids:
            if m == grid_milli or m in self.grids.values():
                raise Reject("duplicate_grid")
            self.grids[max(self.grids) + 1] = m
        self.rules_version = rules_v
        seen = set()
        for i, wp in enumerate(writer_payloads):
            if wp[0] != 8:
                raise Reject("genesis_writer_payload")
            key_id, pubkey, scope, ceiling, source_ref, sustained, burst = \
                struct.unpack_from("<16s32sIHI II".replace(" ", ""), wp, 1)
            if key_id in seen or key_id == anchor_key_id:
                raise Reject("duplicate_writer")
            seen.add(key_id)
            if i == 0:
                self.system_key_id = key_id
                if source_ref != 2:
                    raise Reject("system_source_ref")
                if not (scope & SCOPE_REGISTRY and scope & SCOPE_RECORD):
                    raise Reject("system_writer_bits")
                if sustained < 1 or burst < 1:
                    raise Reject("system_writer_rates")
            birth_id = 3 if branch else 1
            if source_ref == birth_id and i != 0:
                raise Reject("birth_source_bar")
            self._validate_writer_fields(key_id, pubkey, scope, ceiling,
                                         source_ref, sustained, burst,
                                         genesis=True)
            self.writers[key_id] = Writer(key_id, pubkey, scope, ceiling,
                                          source_ref, sustained, burst,
                                          introduced_version=0)
        if not writer_payloads:
            raise Reject("genesis_no_writers")
        self.writers[anchor_key_id] = Writer(anchor_key_id, anchor_pubkey,
                                             SCOPE_REGISTRY, 1000, 0, 1, 1,
                                             introduced_version=0)
        self.genesis_done = True
        self.version = 0
