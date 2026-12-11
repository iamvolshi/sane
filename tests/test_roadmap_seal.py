"""Cain delta 8 J1/J3 discrimination tests for the resealed
road map.

J1: the sealed sequence must NOT decode from package files
alone (manifest KID + census hash shipped in the package).
Only the wrapper-held key unseals it.
J3: wipe must overwrite payload bytes (bytearray zeroing),
with the reachable-bytes measurement method stated.
"""
import hashlib
import json
import os
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "package"))
import roadmap_sealed as rs

MANIFEST_PATH = REPO.parent / "sana-package-dec9" / "manifest.json"
if not MANIFEST_PATH.exists():
    pytest.skip("sana-package-dec9/manifest.json not present "
                "(record-side package; fresh clones skip)",
                allow_module_level=True)
MANIFEST = json.load(open(MANIFEST_PATH))
KEY_FILE = REPO / ".run" / "wrapper_key.txt"


def test_manifest_only_decode_fails():
    """Cain's delta-8 attack: derive key from shipped values.
    Must fail on resealed code."""
    entry = MANIFEST["road_map"]
    # Old attack: key = sha256(KID + census_sha256)
    import base64, zlib
    raw = zlib.decompress(base64.b64decode(rs._SEALED_B64))
    old_key = hashlib.sha256(
        (rs.KID + entry["census_sha256"]).encode()).digest()
    canon = bytes(b ^ old_key[i % len(old_key)]
                  for i, b in enumerate(raw))
    assert hashlib.sha256(canon).hexdigest() != \
        entry["sealed_sequence_sha256"]
    # No key at all: loader refuses
    with pytest.raises(ValueError):
        rs.load_priority_sequence(MANIFEST, wrapper_key=None,
                                  key_file=None)
    # Wrong key: hash gate refuses
    with pytest.raises(ValueError):
        rs.load_priority_sequence(MANIFEST,
                                  wrapper_key=b"\x00" * 32)


def test_wrapper_key_unseals():
    if not KEY_FILE.exists():
        pytest.skip("wrapper key file not present (record-side)")
    seq = rs.load_priority_sequence(MANIFEST,
                                    key_file=str(KEY_FILE))
    assert len(seq.names) == 277
    assert seq.names[0] == \
        "model.language_model.per_layer_model_projection"
    seq.wipe()


def test_wipe_zeroes_payload():
    if not KEY_FILE.exists():
        pytest.skip("wrapper key file not present (record-side)")
    seq = rs.load_priority_sequence(MANIFEST,
                                    key_file=str(KEY_FILE))
    before = seq.reachable_bytes()
    canon_ref = seq._canon
    assert before > 0
    assert any(canon_ref)
    seq.wipe()
    # payload overwritten in place: the same bytearray object
    # now reads all zeros, and reachable bytes measure 0
    assert not any(canon_ref)
    assert seq.reachable_bytes() == 0
    assert seq.names is None
