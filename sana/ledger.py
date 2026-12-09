"""SANA ledger (spec v2 section 6): WAL, write-time verification,
Merkle frontier, anchors.

Verification order (before any state change reaches inference):
signature; writer standing; writer seq; scope; rate token
(reserved); predecessor; payload schema; semantics. Any failure
rejects typed and unledgered: no seq or token commits.
"""
from __future__ import annotations

import hashlib
import os
import struct
import time
from pathlib import Path

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey, Ed25519PublicKey,
)

from sana.events import (
    Event, OP_REGISTRY, Reject, SUBTYPE_SCOPE, key_id_of,
)

INIT_COMMITMENT_PLACEHOLDER = b"\x00" * 32
ANCHOR_SIZE = 288
ANCHOR_CADENCE_EVENTS = 1024
ANCHOR_CADENCE_SECONDS = 60
GOVERNED_RATE = 500  # events/s sustained (bench-measured floor, spec v2)


def sign_event(priv: Ed25519PrivateKey, ev: Event) -> Event:
    ev.signature = priv.sign(ev.signed_bytes())
    return ev


class MerkleFrontier:
    """Binary Merkle frontier over leaves in e order, odd promoted."""

    def __init__(self):
        self.peaks: list[bytes] = []  # subtree roots, largest first by range start
        self.leaf_count = 0

    @staticmethod
    def _hash_pair(a: bytes, b: bytes) -> bytes:
        return hashlib.sha256(a + b).digest()

    def append(self, leaf: bytes):
        carry = leaf
        n = self.leaf_count
        # Merge while the binary decomposition requires it.
        while n % 2 == 1:
            carry = self._hash_pair(self.peaks.pop(), carry)
            n //= 2
        self.peaks.append(carry)
        self.leaf_count += 1

    def root(self) -> bytes:
        if self.leaf_count == 0:
            return hashlib.sha256(b"").digest()
        acc = self.peaks[-1]
        for peak in reversed(self.peaks[:-1]):
            acc = self._hash_pair(peak, acc)
        return acc

    def serialize(self) -> tuple[int, list[bytes]]:
        return self.leaf_count, list(self.peaks)

    @classmethod
    def from_leaves(cls, leaves: list[bytes]) -> "MerkleFrontier":
        f = cls()
        for leaf in leaves:
            f.append(leaf)
        return f


class RateBuckets:
    """Per-writer token buckets: refill sustained/s, cap burst."""

    def __init__(self):
        self.state: dict[bytes, tuple[int, int]] = {}  # key -> (tokens, refill_t)

    def _refilled(self, key_id, sustained, burst, now):
        tokens, refill_t = self.state.get(key_id, (burst, now))
        if now > refill_t:
            tokens = min(burst, tokens + sustained * (now - refill_t))
            refill_t = now
        return tokens, refill_t

    def try_reserve(self, key_id, sustained, burst, now) -> bool:
        tokens, refill_t = self._refilled(key_id, sustained, burst, now)
        if tokens < 1:
            self.state[key_id] = (tokens, refill_t)
            return False
        self.state[key_id] = (tokens - 1, refill_t)
        return True

    def cap(self, key_id, new_burst):
        if key_id in self.state:
            tokens, refill_t = self.state[key_id]
            self.state[key_id] = (min(tokens, new_burst), refill_t)


class Ledger:
    """Append-only WAL ledger with write-time verification.

    The semantic validator is injected: validate(ev, registry) raises
    Reject for semantic failures and applies state changes on success
    (record layer). The ledger owns ordering, signatures, seqs,
    buckets, heads, frontier, anchors, and durability.
    """

    def __init__(self, wal_path: str | Path, init_commitment: bytes,
                 anchor_priv: Ed25519PrivateKey | None = None,
                 clock=time.time):
        self.wal_path = Path(wal_path)
        self.init_commitment = init_commitment
        self.anchor_priv = anchor_priv
        self.clock = clock
        self.events: list[Event] = []
        self.frontier = MerkleFrontier()
        self.global_head = init_commitment
        self.main_head = init_commitment
        self.writer_last_seq: dict[bytes, int] = {}
        self.buckets = RateBuckets()
        self.anchors: list[bytes] = []
        self.last_anchor_t = 0
        self._wal = open(self.wal_path, "ab")

    # --- heads ---
    @staticmethod
    def _chain(head: bytes, leaf: bytes, e: int) -> bytes:
        return hashlib.sha256(head + leaf + struct.pack("<Q", e)).digest()

    def successor_head(self) -> bytes:
        return self.global_head

    # --- append path ---
    def append(self, ev: Event, registry, validate, fsync=True,
               signer=None) -> Event:
        """Verify then ledger. Raises Reject; nothing commits on reject.

        Runtime stamps e, receipt t, prev_hash, registry version;
        the writer then signs the stamped bytes (signer callback
        receives signed_bytes and returns the signature), and the
        signature verifies before semantics run.
        """
        now = int(self.clock())
        ev.e = len(self.events)
        ev.receipt_t = now
        ev.prev_hash = self.global_head
        ev.registry_version = registry.version
        if signer is not None:
            ev.signature = signer(ev.signed_bytes())
        writer = registry.writers.get(ev.writer_key_id)
        genesis_bootstrap = (ev.e == 0 and ev.op == OP_REGISTRY
                             and ev.payload[:1] == bytes([10]))
        if writer is None and not genesis_bootstrap:
            raise Reject("unknown_writer")
        # Signature (genesis self-signs; key from its own payload,
        # verified inside registry.apply_genesis via validate).
        if writer is not None:
            pub = Ed25519PublicKey.from_public_bytes(writer.pubkey)
        else:
            pub = self._genesis_pubkey(ev)
        # Writer seq.
        last = self.writer_last_seq.get(ev.writer_key_id, 0)
        if ev.writer_seq != last + 1:
            raise Reject("writer_seq")
        # Scope.
        if writer is not None and not genesis_bootstrap:
            if writer.revoked_at:
                raise Reject("writer_revoked")
            self._check_scope(ev, writer)
        # Rate token (reserved; released implicitly by not committing
        # bucket state on later rejection paths below: reserve last
        # before semantic validation, and roll back on Reject).
        reserved = False
        bucket_snapshot = None
        if writer is not None and not genesis_bootstrap:
            bucket_snapshot = dict(self.buckets.state)
            if not self.buckets.try_reserve(
                    ev.writer_key_id, writer.sustained, writer.burst, now):
                raise Reject("quota_exceeded")
            reserved = True
        try:
            # Signature must verify over the stamped event: the
            # writer signs after runtime stamping (two-phase: caller
            # signs via sign_event on the stamped core). Here the
            # signature arrives with the event; verify it.
            try:
                pub.verify(ev.signature, ev.signed_bytes())
            except InvalidSignature:
                raise Reject("signature")
            # Semantics (record layer): may mutate registry/standing.
            validate(ev, registry)
        except Reject:
            if reserved:
                self.buckets.state = bucket_snapshot
            raise
        # Commit: WAL write + fsync before seq/head commit visible.
        data = ev.serialize()
        self._wal.write(struct.pack("<I", len(data)) + data)
        self._wal.flush()
        if fsync:
            os.fsync(self._wal.fileno())
        leaf = ev.leaf_hash()
        self.events.append(ev)
        self.frontier.append(leaf)
        self.global_head = self._chain(self.global_head, leaf, ev.e)
        if not (ev.flags & 0x01):
            self.main_head = self._chain(self.main_head, leaf, ev.e)
        self.writer_last_seq[ev.writer_key_id] = ev.writer_seq
        return ev

    def _genesis_pubkey(self, ev: Event) -> Ed25519PublicKey:
        # First writer payload in genesis carries the system pubkey.
        off = 1
        (count,) = struct.unpack_from("<I", ev.payload, off); off += 4
        if count < 1:
            raise Reject("genesis_no_writers")
        (ln,) = struct.unpack_from("<I", ev.payload, off); off += 4
        wp = ev.payload[off:off + ln]
        key_id, pubkey = struct.unpack_from("<16s32s", wp, 1)
        if key_id != ev.writer_key_id or key_id != key_id_of(pubkey):
            raise Reject("genesis_signer")
        return Ed25519PublicKey.from_public_bytes(pubkey)

    def _check_scope(self, ev: Event, writer):
        if ev.op == OP_REGISTRY:
            subtype = ev.payload[0] if ev.payload else -1
            needed = SUBTYPE_SCOPE.get(subtype)
            if needed is None:
                raise Reject("subtype")
            if not (writer.scope & needed):
                raise Reject("scope")
        elif ev.op in (0, 1, 2, 3, 4, 9):
            if not (writer.scope & 0b100):  # bit2 registry-class mutations
                raise Reject("scope")
        elif ev.op in (6, 7, 8):
            if not (writer.scope & 0b100000):  # bit5 record-ops
                raise Reject("scope")
        else:
            raise Reject("op")

    # --- anchors ---
    def make_anchor(self, registry, map_root: bytes, voided_span=False) -> bytes:
        if self.anchor_priv is None:
            raise Reject("no_anchor_key")
        covered_e = len(self.events) - 1
        flags = 1 if voided_span else 0
        prev_anchor_hash = (hashlib.sha256(self.anchors[-1]).digest()
                            if self.anchors else self.init_commitment)
        wal_head_hash = (hashlib.sha256(self.events[-1].serialize()).digest()
                         if self.events else self.init_commitment)
        # 288 B anchor (GePeTto Dec 9 2:24 AM): header 32 + six
        # authenticated hashes + 64 signature. Anchor 0 carries the
        # model init commitment in the previous-anchor-hash slot.
        body = struct.pack(
            "<IIQQq32s32s32s32s32s32s",
            1, flags, covered_e, covered_e + 1, int(self.clock()),
            self.frontier.root(), self.global_head, registry.root(),
            map_root, prev_anchor_hash, wal_head_hash)
        assert len(body) == 224, len(body)
        anchor = body + self.anchor_priv.sign(body)
        assert len(anchor) == ANCHOR_SIZE
        self.anchors.append(anchor)
        self.last_anchor_t = int(self.clock())
        return anchor

    def anchor_due(self, batch_live: bool) -> bool:
        if batch_live:
            return False
        covered = (struct.unpack_from("<Q", self.anchors[-1], 8)[0]
                   if self.anchors else -1)
        if len(self.events) - 1 - covered >= ANCHOR_CADENCE_EVENTS:
            return True
        return int(self.clock()) - self.last_anchor_t >= ANCHOR_CADENCE_SECONDS \
            and len(self.events) > covered + 1

    # --- WAL load / replay ---
    @classmethod
    def load(cls, wal_path, init_commitment, anchor_priv=None, clock=time.time):
        ledger = cls.__new__(cls)
        ledger.wal_path = Path(wal_path)
        ledger.init_commitment = init_commitment
        ledger.anchor_priv = anchor_priv
        ledger.clock = clock
        ledger.events = []
        ledger.frontier = MerkleFrontier()
        ledger.global_head = init_commitment
        ledger.main_head = init_commitment
        ledger.writer_last_seq = {}
        ledger.buckets = RateBuckets()
        ledger.anchors = []
        ledger.last_anchor_t = 0
        data = ledger.wal_path.read_bytes() if ledger.wal_path.exists() else b""
        off = 0
        while off + 4 <= len(data):
            (ln,) = struct.unpack_from("<I", data, off); off += 4
            ev = Event.parse(data[off:off + ln]); off += ln
            ledger.events.append(ev)
            leaf = ev.leaf_hash()
            ledger.frontier.append(leaf)
            ledger.global_head = cls._chain(ledger.global_head, leaf, ev.e)
            if not (ev.flags & 0x01):
                ledger.main_head = cls._chain(ledger.main_head, leaf, ev.e)
            ledger.writer_last_seq[ev.writer_key_id] = ev.writer_seq
        ledger._wal = open(ledger.wal_path, "ab")
        return ledger

    def close(self):
        self._wal.close()
