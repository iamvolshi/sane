"""Sealed road map priority sequence (Darren map protection,
Dec 9, 10:55 AM EST; resealed after Cain delta 8 J1;
KID reissued kid:sane after the Dec 9 11:43 AM EST rename
SANA -> SANE, State-Addressed Neural Engineering. Sealed
payload bytes unchanged; predecessor kid:sana lineage is
recorded in manifest.json road_map.lineage).

The usage census was minted at translation time into the
record as a KID-bound entry. This package ships no readable
census bytes and no key material: the census touch order is
sealed here under a wrapper-held key. The key lives in the
VOLSHi wrapper (supplied to the loader at runtime via
SANA_WRAPPER_KEY or --wrapper-key-file), never in the model
package files. The manifest carries the KID + hashes for
integrity binding only; those shipped values cannot decode
the sequence (proven by tests/test_roadmap_seal.py: a
manifest-only decode attempt fails, the wrapper key
succeeds).

Honest scope (free tier): the seal stops the map from
traveling readable with a shared model file. A determined
reverse-engineer of the wrapper itself is out of scope for
the free tier; the paid tier adds server-issued activation
permits (Darren, Dec 9, 10:57-11:00 AM EST).

After derivation completes, the loader wipes the sequence:
the canonical bytes live in a bytearray that is zeroed
in place before release (Mission Impossible wipe).
"""
import base64
import gc
import hashlib
import json
import os
import zlib

KID = "kid:sane:roadmap:nemotron-3.5-bolt-e2b:20261209"

_SEALED_B64 = (
    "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"
    "YKdiOQ=="
)


def _keystream(wrapper_key):
    return hashlib.sha256(b"sana-roadmap-seal-v2" + wrapper_key).digest()


def resolve_wrapper_key(key_file=None):
    """Wrapper-held key: explicit file, else SANA_WRAPPER_KEY
    env (hex). Never read from package files."""
    if key_file:
        return bytes.fromhex(open(key_file).read().strip())
    env = os.environ.get("SANA_WRAPPER_KEY")
    if env:
        return bytes.fromhex(env.strip())
    raise ValueError(
        "wrapper key required: the road map seal key is held "
        "by the wrapper, not shipped in the model package")


class SealedSequence:
    """Decoded priority sequence held in a scrubbable buffer."""

    def __init__(self, canon_bytearray, names):
        self._canon = canon_bytearray
        self.names = names

    def reachable_bytes(self):
        n = len(self._canon) if self._canon is not None else 0
        if self.names:
            n += sum(len(x.encode()) for x in self.names)
        return n

    def wipe(self):
        """Zero the canonical bytearray in place, then release
        references. Payload bytes are overwritten, not merely
        dereferenced."""
        if self._canon is not None:
            for i in range(len(self._canon)):
                self._canon[i] = 0
            self._canon = None
        if self.names is not None:
            self.names.clear()
            self.names = None
        gc.collect()


def load_priority_sequence(manifest, wrapper_key=None,
                           key_file=None):
    """Verify the manifest KID entry (integrity) and unseal
    the priority sequence with the wrapper-held key.
    Returns a SealedSequence; call .wipe() after derivation."""
    entry = manifest.get("road_map") or {}
    if entry.get("kid") != KID:
        raise ValueError("road map KID mismatch: loader refuses "
                         "an unauthenticated road map")
    if wrapper_key is None:
        wrapper_key = resolve_wrapper_key(key_file)
    raw = zlib.decompress(base64.b64decode(_SEALED_B64))
    ks = _keystream(wrapper_key)
    canon = bytearray(b ^ ks[i % len(ks)]
                      for i, b in enumerate(raw))
    digest = hashlib.sha256(bytes(canon)).hexdigest()
    if digest != entry.get("sealed_sequence_sha256"):
        for i in range(len(canon)):
            canon[i] = 0
        raise ValueError("sealed priority sequence hash mismatch "
                         "(wrong wrapper key or tampered seal)")
    names = json.loads(bytes(canon).decode())
    if len(names) != entry.get("sealed_sequence_count"):
        raise ValueError("sealed priority sequence count mismatch")
    return SealedSequence(canon, names)


def wipe_priority_sequence(seq):
    if seq is not None:
        seq.wipe()
