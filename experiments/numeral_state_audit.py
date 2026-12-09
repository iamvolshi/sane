"""Lossless numeral-state audit for a 2-D Nemotron rank tensor (.npy).
Offline storage diagnostic only: no change to the native KTN firing path.
Run: ~/workspace/.fwvenv/bin/python experiments/numeral_state_audit.py ranks.npy
"""
import json
import sys
import zlib
import numpy as np

MAX_RANK = 16633


def audit(ranks):
    r = np.asarray(ranks)
    if r.ndim != 2 or not r.size or r.dtype.kind not in 'ui':
        raise ValueError('expected a nonempty 2-D integer rank array')
    if r.min() < 1 or r.max() > MAX_RANK:
        raise ValueError('rank outside pinned Nemotron table')
    r = r.astype('<u2')
    q, d = r // 10, (r % 10).astype('u1')
    n = r.size
    def entropy(a):
        counts = np.bincount(a.ravel())
        p = counts[counts > 0] / a.size
        return float(-np.sum(p * np.log2(p)))
    # Row-local anchor plus signed step. First rank in each row is absolute.
    delta = np.diff(r.astype('i4'), axis=1, prepend=0)
    zz = np.where(delta >= 0, 2 * delta, -2 * delta - 1).astype('<u2')
    def pack(*arrays):
        return zlib.compress(b''.join(a.tobytes() for a in arrays), 9)
    def split_decode(raw):
        return (10 * np.frombuffer(raw, '<u2', count=n).astype('i4') +
                np.frombuffer(raw, 'u1', count=n, offset=2*n)).reshape(r.shape)
    def delta_decode(raw):
        a = np.frombuffer(raw, '<u2').astype('i4').reshape(r.shape)
        return np.cumsum(np.where(a % 2 == 0, a // 2, -(a // 2) - 1), axis=1)
    arms = [
        ('rank', pack(r), lambda b: np.frombuffer(b, '<u2').reshape(r.shape)),
        ('base_trim', pack(q.astype('<u2'), d), split_decode),
        ('row_anchor_delta', pack(zz), delta_decode),
    ]
    results = {}
    for name, payload, decode in arms:
        decoded = decode(zlib.decompress(payload))
        if not np.array_equal(r, decoded):
            raise RuntimeError(f'{name}: round trip failed')
        header = json.dumps({'codec':name,'shape':list(r.shape),'version':1}, separators=(',', ':')).encode()
        size = 4 + len(header) + len(payload) # length prefix + header + payload
        results[name] = {'bytes':size,'bits_per_rank':8*size/n,'exact':True}
    h_rank, h_base, h_trim = map(entropy, (r,q,d))
    return {'shape':list(r.shape),'ranks':n,'rank_entropy':h_rank,
            'base_entropy':h_base,'trim_entropy':h_trim,
            'conditional_trim_entropy':h_rank-h_base,
            'zero_trim_fraction':float(np.mean(d==0)),
            'zero_delta_fraction':float(np.mean(delta==0)),
            'fixed_rank_bits':15,'arms':results,
            'scope':'Serialized diagnostic streams including headers, excluding shared BF16 table, KATIE record and runtime memory. Not a SANA model bundle.'}


if __name__ == '__main__':
    print(json.dumps(audit(np.load(sys.argv[1], allow_pickle=False)), indent=2))
