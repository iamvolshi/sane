"""SANA record layer (spec v2 sections 2, 3, 7): standing state,
canonical gate semantics, batch mint and birth seal, injury KIDs.

Canonical rows mirror pinned KRecord (0a3ae744) exactly: hash over
canonical JSON of (seq, kid, field, value, authority, source,
k_start, prev_hash[, prev_seal]); close_seal over {hash, k_end,
kid, seq}; prev_seal from the last close with k_end <= k_start;
k advances only on open. SANA events ledger the mutations; rows
derive deterministically. Candidate/reaffirm outcomes ledger as
behavioral events with no canonical row.
"""
from __future__ import annotations

import base64
import hashlib
import json
import struct

from sana.events import (
    Event, FIELD_BIAS, FIELD_INJURY_DEFICIT, FIELD_INJURY_PRESSURE,
    FIELD_INJURY_SCAR, Mutation, OP_CANDIDATE, OP_CLOSE, OP_OPEN,
    OP_REAFFIRM, OP_REGISTRY, OP_SEAT, Reject, ST_ALLOCATION,
    ST_BIRTH_SEAL, ST_IMPORT, ST_INJURY_MINT, make_kid, pack_allocation,
    pack_birth_seal, pack_import, pack_injury_mint,
)
from sana.packing import ticks_from_codes

GRID = 100_000
BIRTH_AUTHORITY_MILLI = 500


def kid_str(kid_bytes: bytes) -> str:
    return base64.urlsafe_b64encode(kid_bytes).decode().rstrip("=")


def q_milli(authority_milli: int, grid_milli: int) -> int:
    """Canonical authority quantization in milliunits.

    Delegates to the pinned float path q_float so milli and float
    seats can never split (Cain v2-1: claim 590 dock 40 seats 0.5
    on the float path, 0.6 on a milli-integer path). One path.
    """
    return round(q_float(authority_milli / 1000, grid_milli) * 1000)


def scar_shape(pressure: float) -> float:
    if pressure <= 0.30:
        return 0.0
    if pressure <= 0.75:
        return (pressure - 0.30) / 0.45
    return max(0.0, 1.0 - (pressure - 0.75) / 0.25 * 0.5)


def scar_milli(pressure_milli: int) -> int:
    return round(1.2 * scar_shape(pressure_milli / 1000) * 1000)


def _row_hash(seq, kid_s, field, value, authority, source, k_start,
              prev_hash, prev_seal="") -> str:
    # Pinned record.py: prev_seal is always present ("" before any
    # close) and always inside the birth hash.
    body = {"seq": seq, "kid": kid_s, "field": field, "value": value,
            "authority": authority, "source": source, "k_start": k_start,
            "prev_hash": prev_hash, "prev_seal": prev_seal}
    return hashlib.sha256(
        json.dumps(body, sort_keys=True).encode()).hexdigest()


def q_float(a: float, grid_milli: int) -> float:
    """Canonical q(a, g): round(clamp(a,0,1)*n)/n, n = round(1/g)."""
    n = round(1000 / grid_milli)
    return round(min(1.0, max(0.0, a)) * n) / n


def _row_hash_fast(seq, kid_s, field, value, authority, source,
                   k_start, prev_hash, prev_seal="") -> str:
    """Template form of _row_hash: byte-identical canonical JSON.

    json.dumps(sort_keys=True) orders keys alphabetically and uses
    float repr; the template reproduces both. Verified against
    _row_hash in tests over tick values and edge floats. Full-model
    seating (5.1B rows) needs this path; json.dumps per row does
    not scale.
    """
    body = ('{"authority": %r, "field": %s, "k_start": %d, '
            '"kid": %s, "prev_hash": %s, "prev_seal": %s, '
            '"seq": %d, "source": %s, "value": %r}'
            % (authority, json.dumps(field), k_start,
               json.dumps(kid_s), json.dumps(prev_hash),
               json.dumps(prev_seal), seq, json.dumps(source), value))
    return hashlib.sha256(body.encode()).hexdigest()


def _close_seal(row_hash, k_end, kid_s, seq) -> str:
    body = {"hash": row_hash, "k_end": k_end, "kid": kid_s, "seq": seq}
    return hashlib.sha256(
        json.dumps(body, sort_keys=True).encode()).hexdigest()


class NeuronRecord:
    """Canonical per-neuron record state (mirrors pinned KRecord).

    Memory-sparse storage: initial (birth) rows derive from
    (kid, field order, values array, birth authority/source) and
    are materialized on demand; post-birth opens/closes are kept as
    a compact ops log plus standing overrides. Row materialization
    (rows()) reproduces the canonical dicts exactly; Gate C proves
    it against pinned KRecord. Seating 6,144 neurons x 1,537 fields
    as row dicts OOM-killed the VM at 6 GB; this form holds the
    same state in ~80 MB.
    """

    def __init__(self, kid_bytes: bytes):
        self.kid = kid_bytes
        self.kid_s = kid_str(kid_bytes)
        self.k = 0
        self.seq = 0
        self.last_hash = "GENESIS"
        self._last_seal = ""
        self._init_fields = None      # shared list[str]
        self._init_values = None      # array('d') aligned to fields
        self._init_authority = 0.5
        self._init_source = "birth"
        self._init_hashes = None      # lazy list[str]
        self._ops = []                # ("open", field, value, auth, source) / ("close", seq)
        self._standing = {}           # field -> row tuple (post-birth)
        self._closed = {}             # seq -> (k_end, seal)
        self._touched = set()         # fields closed or reopened post-birth

    # --- initial seating (fast path) ---
    def seat_initial(self, field_names, values, authority=0.5,
                     source="birth", grid_milli=100):
        """Open all birth rows streaming: keep values, not row dicts."""
        from array import array
        authority = q_float(authority, grid_milli)
        self._init_fields = field_names
        self._init_values = array("d", values)
        self._init_authority = authority
        self._init_source = source
        prev = "GENESIS"
        for i, field in enumerate(field_names):
            h = _row_hash_fast(i, self.kid_s, field,
                               float(self._init_values[i]),
                               authority, source, i, prev, "")
            prev = h
        self.seq = len(field_names)
        self.k = len(field_names)
        self.last_hash = prev if field_names else "GENESIS"
        return self

    def _initial_hashes(self):
        if self._init_hashes is None:
            hashes = []
            prev = "GENESIS"
            for i, field in enumerate(self._init_fields):
                h = _row_hash(i, self.kid_s, field,
                              float(self._init_values[i]),
                              self._init_authority, self._init_source,
                              i, prev, "")
                hashes.append(h)
                prev = h
            self._init_hashes = hashes
        return self._init_hashes

    def _initial_row(self, field):
        i = self._init_fields.index(field)
        hashes = self._initial_hashes()
        return {"seq": i, "kid": self.kid_s, "field": field,
                "value": float(self._init_values[i]),
                "authority": self._init_authority,
                "source": self._init_source, "k_start": i, "k_end": None,
                "prev_hash": hashes[i - 1] if i else "GENESIS",
                "prev_seal": "", "hash": hashes[i]}

    # --- canonical operations ---
    def standing_row(self, field):
        if field in self._standing:
            return self._standing[field]
        if (self._init_fields is not None and field in self._init_fields
                and field not in self._touched):
            return self._initial_row(field)
        return None

    @property
    def open_rows(self):
        fields = list(self._init_fields or [])
        out = {}
        for f in fields:
            r = self.standing_row(f)
            if r is not None:
                out[f] = r
        for f, r in self._standing.items():
            out[f] = r
        return out

    def open_belief(self, field, value, authority, source, grid_milli=100):
        if self.standing_row(field) is not None:
            raise ValueError("field already has an open belief")
        authority = q_float(authority, grid_milli)
        k_start = self.k
        self.k += 1
        h = _row_hash(self.seq, self.kid_s, field, value, authority,
                      source, k_start, self.last_hash, self._last_seal)
        row = {"seq": self.seq, "kid": self.kid_s, "field": field,
               "value": value, "authority": authority, "source": source,
               "k_start": k_start, "k_end": None, "prev_hash": self.last_hash,
               "prev_seal": self._last_seal, "hash": h}
        self._ops.append(("open", field, value, authority, source))
        self._standing[field] = row
        self._touched.add(field)
        self.last_hash = h
        self.seq += 1
        return row

    def close_belief(self, field):
        row = self.standing_row(field)
        if row is None:
            raise KeyError(field)
        seal = _close_seal(row["hash"], self.k, self.kid_s, row["seq"])
        self._closed[row["seq"]] = (self.k, seal)
        self._last_seal = seal
        self._ops.append(("close", row["seq"]))
        self._standing.pop(field, None)
        self._touched.add(field)
        closed = dict(row)
        closed["k_end"] = self.k
        closed["close_seal"] = seal
        return closed

    def rows(self):
        """Materialize canonical row dicts (initial + ops replay)."""
        out = []
        if self._init_fields is not None:
            hashes = self._initial_hashes()
            for i, field in enumerate(self._init_fields):
                row = self._initial_row(field)
                if i in self._closed:
                    row["k_end"], row["close_seal"] = self._closed[i]
                out.append(row)
        seq = len(self._init_fields or [])
        k = seq
        last_hash = self._initial_hashes()[-1] if self._init_fields else "GENESIS"
        last_seal = ""
        open_by_seq = {}
        for op in self._ops:
            if op[0] == "close":
                last_seal = self._closed[op[1]][1]
                continue
            _, field, value, authority, source = op
            h = _row_hash(seq, self.kid_s, field, value, authority,
                          source, k, last_hash, last_seal)
            row = {"seq": seq, "kid": self.kid_s, "field": field,
                   "value": value, "authority": authority, "source": source,
                   "k_start": k, "k_end": None, "prev_hash": last_hash,
                   "prev_seal": last_seal, "hash": h}
            if seq in self._closed:
                row["k_end"], row["close_seal"] = self._closed[seq]
            out.append(row)
            last_hash = h
            seq += 1
            k += 1
        return out

    def head_hash(self) -> bytes:
        return (bytes.fromhex(self.last_hash)
                if self.seq else b"\x00" * 32)


class RecordLayer:
    """Standing state + mutation semantics over the ledger."""

    def __init__(self, registry, ledger, system_priv, system_key_id,
                 table, init_commitment):
        self.registry = registry
        self.ledger = ledger
        self.system_priv = system_priv
        self.system_key_id = system_key_id
        self.table = table
        self.init_commitment = init_commitment
        self.neurons: list[NeuronRecord] = []
        self.neuron_kids: list[bytes] = []
        self.injury: dict[int, dict] = {}  # ordinal -> injury state
        self.injury_minted = 0
        self.injury_alloc = None
        self.neuron_alloc = None
        self.degraded = False
        self.degraded_inferences = 0
        self._signer = lambda b: system_priv.sign(b)

    # --- ledger plumbing ---
    def _append(self, ev: Event):
        return self.ledger.append(ev, self.registry, self.validate,
                                  signer=self._signer)

    def _system_event(self, op, payload, kid=b"\x00" * 24, field_id=0, k=0):
        seq = self.ledger.writer_last_seq.get(self.system_key_id, 0) + 1
        return Event(e=0, receipt_t=0, writer_key_id=self.system_key_id,
                     writer_seq=seq, op=op, flags=0, registry_version=0,
                     prev_hash=b"", kid=kid, field_id=field_id, k=k,
                     payload=payload)

    # --- seating ---
    def seat_tensor(self, codes, tensor_name: str, checkpoint_hash: bytes,
                    traversal_hash: bytes):
        """Batch mint + import + birth seal for one tensor (slice scope).

        Full-model seating repeats per tensor under one seal; this
        slice seats a single tensor end to end.
        """
        import numpy as np
        rows, cols = codes.shape
        ticks = ticks_from_codes(self.table, codes)
        # Allocations: neuron first, injury second (designation).
        self._append(self._system_event(
            OP_REGISTRY, pack_allocation(0, 1, rows, self.system_key_id)))
        self._append(self._system_event(
            OP_REGISTRY, pack_allocation(0, 1 + rows, rows, self.system_key_id)))
        self.neuron_alloc = self.registry.allocations[-2]
        self.injury_alloc = self.registry.allocations[-1]
        # Import record.
        tick_hash = hashlib.sha256(self.table.astype("<u2").tobytes()).digest()
        self._append(self._system_event(
            OP_REGISTRY, pack_import(checkpoint_hash, traversal_hash,
                                     self.init_commitment, 1, tick_hash)))
        # Mint neurons and open initial rows (authority 0.5, "birth").
        born_at = int(self.ledger.clock())
        run_table = struct.pack("<IQQ", 1, 0, born_at)
        heads = []
        field_names = [f"w{j}" for j in range(cols)] + ["b"]
        for i in range(rows):
            kid = make_kid(0, born_at, self.neuron_alloc.base + i)
            rec = NeuronRecord(kid)
            values = [int(t) / GRID for t in ticks[i]] + [0.0]
            rec.seat_initial(field_names, values, 0.5, "birth")
            self.neurons.append(rec)
            self.neuron_kids.append(kid)
            heads.append(rec.head_hash())
        heads_commitment = hashlib.sha256(b"".join(heads)).digest()
        run_hash = hashlib.sha256(run_table).digest()
        # Params: default entry for every neuron.
        default_params = hashlib.sha256(b"sana-default-kernel-params-v1").digest()
        self.registry.params[default_params] = rows
        params_dict_hash = hashlib.sha256(
            struct.pack("<I32sQ", 1, default_params, rows)).digest()
        runs_ser = struct.pack("<IQQ32s", 1, 0, rows, default_params)
        runs_hash = hashlib.sha256(runs_ser).digest()
        import_hash = self.ledger.events[-1].leaf_hash()
        layout_hash = hashlib.sha256(
            struct.pack("<I", 1) + tensor_name.encode()).digest()
        seal = hashlib.sha256(b"".join([
            struct.pack("<Q", self.neuron_alloc.base), run_hash,
            heads_commitment, params_dict_hash, runs_hash, import_hash,
            traversal_hash, tick_hash, layout_hash, self.registry.root(),
            struct.pack("<Q", self.injury_alloc.base),
            struct.pack("<Q", self.injury_alloc.size)])).digest()
        self._append(self._system_event(
            OP_REGISTRY, pack_birth_seal(
                seal, self.neuron_alloc.base, run_hash, heads_commitment,
                self.registry.root(), self.injury_alloc.base,
                self.injury_alloc.size)))
        return {"neurons": rows, "seal": seal.hex(),
                "heads_commitment": heads_commitment.hex()}

    # --- standing reads ---
    def standing_tick(self, ordinal: int, field_id: int) -> int:
        rec = self.neurons[ordinal]
        field = "b" if field_id == FIELD_BIAS else f"w{field_id}"
        row = rec.open_rows[field]
        return round(row["value"] * GRID)

    def scar(self, ordinal: int) -> int:
        st = self.injury.get(ordinal)
        return scar_milli(st["pressure"]) if st else 0

    def deficit(self, ordinal: int) -> int:
        st = self.injury.get(ordinal)
        return st["deficit"] if st else 0

    # --- mutations ---
    def replace(self, ordinal: int, field_id: int, new_tick: int,
                authority_milli: int, source_ref: int, dock_milli: int = 0):
        """Canonical replace gate. Returns outcome string."""
        if self.degraded:
            raise Reject("record_unavailable")
        rec = self.neurons[ordinal]
        field = "b" if field_id == FIELD_BIAS else f"w{field_id}"
        standing = rec.open_rows[field]
        grid_milli = self.registry.grids[self.registry.active_grid_id]
        claim_q = q_float(authority_milli / 1000, grid_milli)
        standing_q = standing["authority"]
        source_str = self.registry.dictionaries[0][source_ref].decode()
        if claim_q < standing_q:
            outcome, op = "candidate", OP_CANDIDATE
        elif claim_q == standing_q and source_str == standing["source"]:
            outcome, op = "reaffirmed", OP_REAFFIRM
        else:
            outcome, op = "seated", OP_SEAT
        mut = Mutation(new_tick, authority_milli, dock_milli, source_ref,
                       0, 0, self.registry.active_grid_id, 0)
        ev = self._system_event(op, mut.pack(), kid=rec.kid,
                                field_id=field_id, k=rec.k)
        ev._outcome = outcome  # validated against re-derivation
        self._append(ev)
        return outcome

    def injure(self, ordinal: int):
        self._injury_step(ordinal, +180, +60)

    def heal(self, ordinal: int):
        self._injury_step(ordinal, -90, -10)

    def _injury_step(self, ordinal, d_pressure, d_deficit):
        if self.degraded:
            raise Reject("record_unavailable")
        st = self.injury.get(ordinal)
        if st is None:
            # Lazy injury KID mint (subtype 7, range-fill).
            seq = self.injury_alloc.base + self.injury_minted
            self._append(self._system_event(
                OP_REGISTRY,
                pack_injury_mint(ordinal, self.neuron_kids[ordinal], seq)))
            st = {"kid": make_kid(0, int(self.ledger.clock()), seq),
                  "pressure": 0, "deficit": 0}
            self.injury[ordinal] = st
            self.injury_minted += 1
        st["pressure"] = max(0, min(1000, st["pressure"] + d_pressure))
        st["deficit"] = max(0, min(400, st["deficit"] + d_deficit))
        for field_id, milli in ((FIELD_INJURY_PRESSURE, st["pressure"]),
                                (FIELD_INJURY_SCAR, scar_milli(st["pressure"])),
                                (FIELD_INJURY_DEFICIT, st["deficit"])):
            mut = Mutation(milli, 500, 0, 2, 0, 0,
                           self.registry.active_grid_id, 0)
            self._append(self._system_event(
                OP_SEAT, mut.pack(), kid=st["kid"], field_id=field_id))

    # --- ledger validate() ---
    def validate(self, ev: Event, registry):
        if ev.op == OP_REGISTRY:
            self._validate_registry(ev, registry)
            return
        if ev.op in (OP_OPEN, OP_CLOSE, OP_SEAT, OP_CANDIDATE, OP_REAFFIRM):
            self._validate_mutation(ev, registry)
            return
        raise Reject("op")

    def _validate_registry(self, ev, registry):
        subtype = ev.payload[0]
        p = ev.payload
        if subtype == 10:
            registry.apply_genesis(p, branch=bool(ev.flags & 1))
            return
        if subtype == ST_ALLOCATION:
            _, namespace, base, size, _res, requester = struct.unpack(
                "<BQQQ8s16s", p)
            registry.allocate(namespace, base, size, requester)
            return
        if subtype == ST_IMPORT:
            if registry.import_done:
                raise Reject("import_singleton")
            registry.import_done = True
            registry.version += 1
            return
        if subtype == ST_BIRTH_SEAL:
            if registry.seal_done:
                raise Reject("seal_singleton")
            standing = [a for a in registry.allocations
                        if not a.burned and not a.superseded]
            if len(standing) != 2:
                raise Reject("seal_allocations")
            _, seal, base_seq, *_rest, ibase, isize = struct.unpack(
                "<B32sQ32s32s32sQQ", p)
            if base_seq != standing[0].base:
                raise Reject("seal_base")
            if ibase != standing[1].base or isize != standing[1].size:
                raise Reject("seal_injury")
            registry.seal_done = True
            registry.version += 1
            return
        if subtype == ST_INJURY_MINT:
            _, ordinal, parent_kid, seq = struct.unpack("<BQ24sQ", p)
            alloc = self.injury_alloc
            if alloc is None or not (alloc.base <= seq < alloc.base + alloc.size):
                raise Reject("mint_range")
            registry.version += 1
            return
        raise Reject("subtype_unimplemented")

    def _validate_mutation(self, ev, registry):
        mut = Mutation.unpack(ev.payload)
        writer = registry.writers.get(ev.writer_key_id)
        if writer is None or mut.source_ref != writer.source_ref:
            # Injury steps sign with the system writer (source ref 2).
            if mut.source_ref != 2:
                raise Reject("source_mismatch")
        if ev.field_id in (FIELD_INJURY_PRESSURE, FIELD_INJURY_SCAR,
                           FIELD_INJURY_DEFICIT):
            return  # injury state applied by _injury_step; bounds in milli
        # Find neuron by kid.
        try:
            ordinal = self.neuron_kids.index(ev.kid)
        except ValueError:
            raise Reject("unknown_kid")
        rec = self.neurons[ordinal]
        field = "b" if ev.field_id == FIELD_BIAS else f"w{ev.field_id}"
        standing = rec.open_rows.get(field)
        if standing is None:
            raise Reject("no_standing")
        grid_milli = registry.grids[mut.grid_id] \
            if mut.grid_id in registry.grids else None
        if grid_milli is None:
            raise Reject("grid_mismatch")
        claim_q = q_float(mut.authority_milli / 1000, grid_milli)
        standing_q = standing["authority"]
        source_str = registry.dictionaries[0][mut.source_ref].decode()
        if claim_q < standing_q:
            expected_op = OP_CANDIDATE
        elif claim_q == standing_q and source_str == standing["source"]:
            expected_op = OP_REAFFIRM
        else:
            expected_op = OP_SEAT
        if ev.op != expected_op:
            raise Reject("op_mismatch")
        if ev.op == OP_SEAT:
            # Pinned: seated = q(authority - authority_dock) with
            # float subtraction (0.59 - 0.04 = 0.5499... seats 0.5;
            # milli-integer subtraction would seat 0.6).
            seated = q_float(mut.authority_milli / 1000
                             - mut.dock_milli / 1000, grid_milli)
            rec.close_belief(field)
            rec.open_belief(field, mut.value_tick / GRID, seated,
                            source_str, grid_milli=grid_milli)
