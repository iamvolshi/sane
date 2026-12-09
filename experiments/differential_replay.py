"""Gate C: differential replay, SANA record layer vs pinned KRecord.

Identical operation sequences into both; after every operation compare
outcome, row count, full row equality (hashes and seals included),
standing state, and historical reconstruction at every k boundary.
Scar/deficit compare against pinned ScarState (deficit exact, scar
within 1 milli: canonical float pressure accumulation vs SANA milli
state, stated in the receipt).

Run: ~/workspace/.fwvenv/bin/python experiments/differential_replay.py > receipts/gate-c-differential-replay.json
"""
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path.home() / "workspace/kt-neuron-pinned"))
from kt_neuron.record import KRecord
from kt_neuron.scar import ScarState

from sana.events import Event, OP_REGISTRY, key_id_of, pack_genesis, pack_writer
from sana.ledger import Ledger
from sana.record_layer import GRID, RecordLayer, kid_str, scar_milli
from sana.registry import Registry

TABLE = np.array([0x0000, 0x3F80, 0x4000, 0x4040, 0xBF80, 0xC000], dtype=np.uint16)
INIT = hashlib.sha256(b"sana-gate-c-init").digest()
FIELDS = ["w0", "w1", "w2", "b"]


def build_sana(tmp):
    system_priv = Ed25519PrivateKey.generate()
    anchor_priv = Ed25519PrivateKey.generate()
    system_pub = system_priv.public_key().public_bytes_raw()
    anchor_pub = anchor_priv.public_key().public_bytes_raw()
    system_kid = key_id_of(system_pub)
    registry = Registry()
    ledger = Ledger(Path(tmp) / "wal.bin", INIT, anchor_priv=anchor_priv)
    layer = RecordLayer(registry, ledger, system_priv, system_kid, TABLE, INIT)
    writer_payload = pack_writer(system_kid, system_pub, 0b1111100, 1000, 2, 100000, 100000)
    genesis = Event(e=0, receipt_t=0, writer_key_id=system_kid, writer_seq=1,
                    op=OP_REGISTRY, flags=0, registry_version=0, prev_hash=b"",
                    kid=b"\x00" * 24, field_id=0, k=0,
                    payload=pack_genesis([writer_payload], key_id_of(anchor_pub), anchor_pub))
    ledger.append(genesis, registry, layer.validate, signer=lambda b: system_priv.sign(b))
    return layer, ledger


def standing_at(rows, field, k):
    for row in rows:
        if row["field"] == field and row["k_start"] <= k and \
                (row["k_end"] is None or k < row["k_end"]):
            return (row["value"], row["authority"], row["source"])
    return None


def main():
    tmp = tempfile.mkdtemp()
    layer, ledger = build_sana(tmp)
    codes = TABLE[np.array([[1, 2, 3], [4, 5, 0]])].astype(np.uint16)
    layer.seat_tensor(codes, "gatec.weight", hashlib.sha256(b"c").digest(),
                      hashlib.sha256(b"t").digest())

    # Canonical side: same kid string, same birth opens.
    sana_rec = layer.neurons[0]
    canon = KRecord(sana_rec.kid_s, grid=0.1)
    ticks0 = [round(sana_rec.open_rows[f]["value"] * GRID) for f in ["w0", "w1", "w2"]]
    for j, t in enumerate(ticks0):
        canon.open_belief(f"w{j}", t / GRID, 0.5, "birth")
    canon.open_belief("b", 0.0, 0.5, "birth")

    scar = ScarState()
    checks = []
    failures = []

    def compare(step, outcome_sana=None, outcome_canon=None):
        ok = True
        detail = {}
        if outcome_sana is not None:
            detail["outcome"] = [outcome_sana, outcome_canon]
            ok &= outcome_sana == outcome_canon
        detail["rows"] = [len(sana_rec.rows()), len(canon.rows)]
        ok &= sana_rec.rows() == canon.rows
        ok &= sana_rec.k == canon.k
        # Historical reconstruction at every k boundary.
        hist_ok = True
        for k in range(canon.k + 1):
            for f in FIELDS:
                if standing_at(sana_rec.rows(), f, k) != standing_at(canon.rows, f, k):
                    hist_ok = False
        detail["historical_all_k"] = hist_ok
        ok &= hist_ok
        verify = canon.verify()
        detail["canon_verify"] = verify
        ok &= verify.startswith("OK")
        checks.append({"step": step, "ok": bool(ok), **detail})
        if not ok:
            failures.append(step)

    compare("initial seating")

    # (field_id, tick, authority_milli, source_ref, dock_milli, label)
    ops = [
        (0, 4, 400, 2, 0, "candidate weaker claim"),
        (0, 5, 800, 2, 0, "seated stronger claim"),
        (0, 2, 800, 2, 0, "reaffirmed different value"),
        (1, 5, 900, 2, 0, "seated w1"),
        (0, 1, 700, 2, 0, "candidate after seat"),
        (2, 3, 600, 2, 100, "seated with dock"),
        (1, 0, 1000, 2, 0, "seated w1 again (interleaved closures)"),
        (0, 3, 900, 2, 0, "seated w0 third time"),
        (2, 5, 500, 2, 0, "candidate w2"),
        (2, 5, 550, 2, 0, "seated w2 equal-ish"),
    ]
    for field_id, tick, auth, source_ref, dock, label in ops:
        field = "b" if field_id == 2**31 - 1 else f"w{field_id}"
        out_sana = layer.replace(0, field_id, tick, auth, source_ref, dock)
        out_canon, _ = canon.replace(field, tick / GRID, auth / 1000,
                                     "injury-runtime", authority_dock=dock / 1000)
        compare(label, out_sana, out_canon)

    # Scar trajectory: injure x6 (through the 0.75 hump), heal x4.
    scar_checks = []
    for i in range(6):
        layer.injure(0)
        scar.injure()
        s_sana = layer.scar(0)
        s_canon = round(scar.scar * 1000)
        scar_checks.append({"step": f"injure {i+1}", "sana_milli": s_sana,
                            "canon_milli": s_canon,
                            "deficit_sana": layer.deficit(0),
                            "deficit_canon": round(scar.deficit * 1000),
                            "ok": abs(s_sana - s_canon) <= 1 and
                            layer.deficit(0) == round(scar.deficit * 1000)})
    for i in range(4):
        layer.heal(0)
        scar.heal()
        s_sana = layer.scar(0)
        s_canon = round(scar.scar * 1000)
        scar_checks.append({"step": f"heal {i+1}", "sana_milli": s_sana,
                            "canon_milli": s_canon,
                            "deficit_sana": layer.deficit(0),
                            "deficit_canon": round(scar.deficit * 1000),
                            "ok": abs(s_sana - s_canon) <= 1 and
                            layer.deficit(0) == round(scar.deficit * 1000)})
    compare("after scar trajectory (rows unchanged by injury)")

    # Two-neuron isolation: mutate neuron 1, neuron 0 rows unchanged.
    rows0_before = [dict(r) for r in sana_rec.rows()]
    layer.replace(1, 0, 5, 900, 2)
    isolation_ok = sana_rec.rows() == rows0_before
    checks.append({"step": "two-neuron isolation", "ok": bool(isolation_ok)})
    if not isolation_ok:
        failures.append("two-neuron isolation")

    # Restart: reload WAL, heads reproduce.
    head_before = ledger.global_head
    ledger.close()
    reloaded = Ledger.load(Path(tmp) / "wal.bin", INIT)
    restart_ok = reloaded.global_head == head_before
    checks.append({"step": "restart WAL reload heads", "ok": bool(restart_ok)})
    if not restart_ok:
        failures.append("restart")
    reloaded.close()

    receipt = {
        "gate": "C differential replay vs pinned KRecord 0a3ae744",
        "cases": checks,
        "scar_trajectory": scar_checks,
        "scar_note": "SANA pressure state is milli-canonical; canonical ScarState accumulates float pressure (+0.18 steps). Scar compared within 1 milli, deficit exact.",
        "failures": failures,
        "pass": not failures and all(c["ok"] for c in scar_checks),
    }
    print(json.dumps(receipt, indent=2))
    return 0 if receipt["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
