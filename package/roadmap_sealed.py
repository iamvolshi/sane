"""Sealed road map priority sequence (Darren map protection,
Dec 9, 10:55 AM EST).

The usage census was minted at translation time into the
record as a KID-bound entry. This package ships no readable
census bytes: the census touch order is compiled here as a
sealed priority sequence (encoded and hash-bound), and the
loader consumes it only after verifying the manifest KID +
hash entry. After derivation completes, the loader wipes the
sequence from memory (Mission Impossible wipe).
"""
import base64
import gc
import hashlib
import json
import zlib

KID = "kid:sana:roadmap:nemotron-3.5-bolt-e2b:20261209"

_SEALED_B64 = (
    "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"
    "KcKgyQ=="
)


def _decode(census_sha256):
    raw = zlib.decompress(base64.b64decode(_SEALED_B64))
    key = hashlib.sha256((KID + census_sha256).encode()).digest()
    canon = bytes(b ^ key[i % len(key)] for i, b in enumerate(raw))
    return canon


def load_priority_sequence(manifest):
    """Verify the manifest KID entry and return the sealed
    priority sequence (list of module names, touch order)."""
    entry = manifest.get("road_map") or {}
    if entry.get("kid") != KID:
        raise ValueError("road map KID mismatch: loader refuses "
                         "an unauthenticated road map")
    canon = _decode(entry["census_sha256"])
    digest = hashlib.sha256(canon).hexdigest()
    if digest != entry.get("sealed_sequence_sha256"):
        raise ValueError("sealed priority sequence hash mismatch "
                         "against manifest KID entry")
    seq = json.loads(canon.decode())
    if len(seq) != entry.get("sealed_sequence_count"):
        raise ValueError("sealed priority sequence count mismatch")
    return seq


def wipe_priority_sequence(seq):
    """Mission Impossible wipe: overwrite and release the
    priority sequence / census-derived data from memory."""
    if seq is not None:
        for i in range(len(seq)):
            seq[i] = ""
        seq.clear()
    gc.collect()
