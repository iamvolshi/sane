"""Build slice 2 tests: record layer end to end on a small tensor.

Genesis -> allocations -> import -> batch mint -> birth seal ->
canonical replace gate (candidate / reaffirmed / seated) -> injury
KID lazy mint + scar -> WAL reload reproduces heads.
Discrimination: forged signature and op-mismatch must reject.
"""
import hashlib

import numpy as np
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from sana.events import (
    Event, OP_REGISTRY, OP_SEAT, Reject, key_id_of, pack_genesis,
    pack_writer,
)
from sana.ledger import Ledger
from sana.record_layer import RecordLayer
from sana.registry import Registry

TABLE = np.array([0x0000, 0x3F80, 0x4000, 0x4040, 0xBF80, 0xC000], dtype=np.uint16)
INIT = hashlib.sha256(b"sana-test-init").digest()


def build(tmp_path):
    system_priv = Ed25519PrivateKey.generate()
    anchor_priv = Ed25519PrivateKey.generate()
    system_pub = system_priv.public_key().public_bytes_raw()
    anchor_pub = anchor_priv.public_key().public_bytes_raw()
    system_kid = key_id_of(system_pub)
    registry = Registry()
    ledger = Ledger(tmp_path / "wal.bin", INIT, anchor_priv=anchor_priv)
    layer = RecordLayer(registry, ledger, system_priv, system_kid, TABLE, INIT)
    # System writer: bits 2,3,4,5; source ref 2; generous rates.
    writer_payload = pack_writer(system_kid, system_pub, 0b1111100, 1000, 2, 100000, 100000)
    genesis = Event(e=0, receipt_t=0, writer_key_id=system_kid, writer_seq=1,
                    op=OP_REGISTRY, flags=0, registry_version=0, prev_hash=b"",
                    kid=b"\x00" * 24, field_id=0, k=0,
                    payload=pack_genesis([writer_payload], key_id_of(anchor_pub),
                                         anchor_pub))
    ledger.append(genesis, registry, layer.validate,
                  signer=lambda b: system_priv.sign(b))
    return layer, registry, ledger, system_priv


def test_seat_and_gate(tmp_path):
    layer, registry, ledger, _ = build(tmp_path)
    rng = np.random.default_rng(7)
    codes = TABLE[rng.integers(0, len(TABLE), size=(8, 5))].astype(np.uint16)
    result = layer.seat_tensor(codes, "test.weight",
                               hashlib.sha256(b"ckpt").digest(),
                               hashlib.sha256(b"trav").digest())
    assert result["neurons"] == 8
    assert registry.seal_done
    # Standing ticks reproduce the seated codes.
    for i in range(8):
        for j in range(5):
            tick = layer.standing_tick(i, j)
            assert TABLE[tick - 1] == codes[i, j]
    # Weaker claim -> candidate, standing unchanged.
    before = layer.standing_tick(0, 0)
    assert layer.replace(0, 0, 3, 400, 2) == "candidate"
    assert layer.standing_tick(0, 0) == before
    # Stronger claim seats (source becomes injury-runtime).
    assert layer.replace(0, 0, 4, 800, 2) == "seated"
    assert layer.standing_tick(0, 0) == 4
    # Equal authority, same source -> reaffirmed (value not compared).
    assert layer.replace(0, 0, 5, 800, 2) == "reaffirmed"
    assert layer.standing_tick(0, 0) == 4


def test_injury_lazy_mint_and_scar(tmp_path):
    layer, registry, ledger, _ = build(tmp_path)
    codes = TABLE[np.zeros((4, 3), dtype=int)].astype(np.uint16)
    layer.seat_tensor(codes, "t.weight", hashlib.sha256(b"c").digest(),
                      hashlib.sha256(b"t").digest())
    assert layer.scar(0) == 0
    layer.injure(0)
    assert 0 in layer.injury
    assert layer.injury[0]["pressure"] == 180
    assert layer.deficit(0) == 60
    for _ in range(4):
        layer.injure(0)
    assert layer.injury[0]["pressure"] == 900
    assert layer.scar(0) > 0
    layer.heal(0)
    assert layer.injury[0]["pressure"] == 810


def test_forged_signature_rejects(tmp_path):
    layer, registry, ledger, system_priv = build(tmp_path)
    codes = TABLE[np.zeros((2, 2), dtype=int)].astype(np.uint16)
    layer.seat_tensor(codes, "t.weight", hashlib.sha256(b"c").digest(),
                      hashlib.sha256(b"t").digest())
    rec = layer.neurons[0]
    from sana.events import Mutation
    mut = Mutation(2, 900, 0, 2, 0, 0, 0, 0)
    ev = layer._system_event(OP_SEAT, mut.pack(), kid=rec.kid, field_id=0)
    attacker = Ed25519PrivateKey.generate()
    with pytest.raises(Reject) as exc:
        ledger.append(ev, registry, layer.validate,
                      signer=lambda b: attacker.sign(b))
    assert exc.value.kind == "signature"


def test_wal_reload_heads(tmp_path):
    layer, registry, ledger, _ = build(tmp_path)
    codes = TABLE[np.zeros((4, 3), dtype=int)].astype(np.uint16)
    layer.seat_tensor(codes, "t.weight", hashlib.sha256(b"c").digest(),
                      hashlib.sha256(b"t").digest())
    layer.replace(1, 1, 5, 900, 2)
    head_before = ledger.global_head
    root_before = ledger.frontier.root()
    n_events = len(ledger.events)
    ledger.close()
    reloaded = Ledger.load(tmp_path / "wal.bin", INIT)
    assert len(reloaded.events) == n_events
    assert reloaded.global_head == head_before
    assert reloaded.frontier.root() == root_before
    reloaded.close()


def test_serialized_lengths_match_declared_layout():
    """V2-2 pin: mutation signed payload 150 B, serialized 214 B."""
    from sana.events import Event, Mutation
    mut = Mutation(12345, 500, 0, 2, 0, 0, 1, 0)
    assert len(mut.pack()) == 27
    ev = Event(e=7, receipt_t=1700000000, writer_key_id=b"\x01" * 16,
               writer_seq=3, op=3, flags=0, registry_version=2,
               prev_hash=b"\x02" * 32, kid=b"\x03" * 24, field_id=5,
               k=42, payload=mut.pack())
    assert len(ev.signed_bytes()) == 150
    ev.signature = b"\x00" * 64
    assert len(ev.serialize()) == 214


def test_anchor_is_288_bytes(tmp_path):
    layer, registry, ledger, _ = build(tmp_path)
    anchor = ledger.make_anchor(registry, b"\x00" * 32)
    assert len(anchor) == 288


def test_template_hash_matches_canonical():
    from sana.record_layer import _row_hash, _row_hash_fast
    for v in (0.0, 0.5, 1e-6, 12345 / 100000, 99999 / 100000, 1 / 100000):
        assert _row_hash(7, "kidABC", "w42", v, 0.5, "birth", 7,
                         "ab" * 32, "") == \
            _row_hash_fast(7, "kidABC", "w42", v, 0.5, "birth", 7,
                           "ab" * 32, "")


def test_grid_must_divide_one():
    """Cain v2-1: grid milli 300 admitted by registry, rejected by
    pinned KRecord (grid must divide 1.0)."""
    from sana.registry import Registry
    from sana.events import Reject
    reg = Registry()
    try:
        reg.register_grid(300)
        raise AssertionError("grid 300 admitted")
    except Reject:
        pass
    assert reg.register_grid(100) == 0


def test_authority_quantization_single_path():
    """Cain v2-1 split: claim 590 dock 40 must seat 0.5 (pinned
    float path) on every path."""
    from sana.record_layer import q_float, q_milli
    # Pinned float subtraction: 0.59 - 0.04 = 0.5499... seats 0.5.
    assert q_float(590 / 1000 - 40 / 1000, 100) == 0.5
    assert q_milli(590, 100) == 600  # claim gate quantizes the claim
    for milli in range(0, 1001, 7):
        assert q_milli(milli, 100) == round(q_float(milli / 1000, 100) * 1000)
