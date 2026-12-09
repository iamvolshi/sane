"""Exact, CPU-only trim generator experiment. Run with a 2-D rank .npy file.
This is a storage experiment, not a production neuron kernel or KATIE record.
"""
import json
import struct
import sys
import zlib
import numpy as np

MAX_RANK = 16633
B = 64
K = 32


def packed(a, bits):
    a = np.asarray(a, dtype=np.uint32).ravel()
    return np.packbits(((a[:, None] >> np.arange(bits, dtype=np.uint32)) & 1).astype('u1').ravel(), bitorder='little').tobytes()


def unpack(raw, n, bits):
    a = np.unpackbits(np.frombuffer(raw, 'u1'), bitorder='little', count=n*bits).reshape(n, bits)
    return (a.astype('u2') << np.arange(bits, dtype='u2')).sum(axis=1).astype('u2')


def blocks(a):
    return np.pad(a, ((0,0),(0,(-a.shape[1]) % B))).reshape(-1,B)


def assign(a, p):
    out = np.empty(len(a), 'u1')
    for i in range(0, len(a), 512):
        out[i:i+512] = (a[i:i+512,None,:] != p[None,:,:]).sum(axis=2).argmin(axis=1)
    return out


def fit(a):
    # Recover exact repeated patterns when the sample admits them.
    # Otherwise cluster categorical trim digits. Every model byte counts.
    rng = np.random.default_rng(29)
    s = a[rng.choice(len(a), min(4096,len(a)), replace=False)]
    unique = np.unique(s, axis=0)
    if len(unique) <= K:
        p = np.resize(unique, (K,B))
        return p, assign(a,p)
    p = s[rng.choice(len(s), K, replace=len(s)<K)].copy()
    for _ in range(5):
        ids = assign(s,p)
        for i in range(K):
            group = s[ids == i]
            if len(group):
                p[i] = np.stack([(group == d).sum(axis=0) for d in range(10)]).argmax(axis=0)
    return p, assign(a,p)


def blob(method, shape, streams):
    parts = [zlib.compress(s,9) for s in streams]
    h = json.dumps([method,list(shape),[len(p) for p in parts]],separators=(',',':')).encode()
    return struct.pack('<I',len(h)) + h + b''.join(parts)


def encode(r, method):
    q, d = r//10, (r%10).astype('u1')
    n = r.size
    if method == 'rank':
        return blob(method,r.shape,[r.astype('<u2').tobytes()]),0
    base = q.astype('<u2').tobytes()
    if method == 'direct_trim':
        return blob(method,r.shape,[base,packed(d,4)]),0
    counts = np.bincount((q.astype('i4')*10+d).ravel(),minlength=(MAX_RANK//10+1)*10).reshape(-1,10)
    f = counts.argmax(axis=1).astype('u1')
    pred = f[q] if method in ('base_mode','base_pattern') else np.zeros_like(d)
    streams = [base]
    if method in ('base_mode','base_pattern'):
        streams.append(packed(f,4))
    if method in ('pattern','base_pattern'):
        a = blocks((d.astype('i2')-pred)%10).astype('u1')
        p, ids = fit(a)
        correction = p[ids].reshape(r.shape[0],-1)[:,:r.shape[1]]
        pred = (pred+correction)%10
        streams.extend([packed(p,4),packed(ids,5)])
    mask = pred != d
    streams.extend([packed(mask,1),packed(d[mask],4)])
    return blob(method,r.shape,streams),int(mask.sum())


def decode(data):
    hlen, = struct.unpack_from('<I',data)
    method,shape,sizes = json.loads(data[4:4+hlen])
    pos = 4+hlen
    ss=[]
    for size in sizes:
        ss.append(zlib.decompress(data[pos:pos+size])); pos+=size
    if pos != len(data): raise ValueError('trailing data')
    n = shape[0]*shape[1]
    q=np.frombuffer(ss[0],'<u2').reshape(shape)
    if method=='rank': return q.copy()
    if method=='direct_trim': return q*10+unpack(ss[1],n,4).reshape(shape)
    j=1
    if method in ('base_mode','base_pattern'):
        f=unpack(ss[j],MAX_RANK//10+1,4); j+=1
        pred=f[q].copy()
    else: pred=np.zeros(shape,'u2')
    if method in ('pattern','base_pattern'):
        p=unpack(ss[j],K*B,4).reshape(K,B)
        ids=unpack(ss[j+1],shape[0]*((shape[1]+B-1)//B),5); j+=2
        pred=(pred+p[ids].reshape(shape[0],-1)[:,:shape[1]])%10
    mask=unpack(ss[j],n,1).reshape(shape).astype(bool)
    pred[mask]=unpack(ss[j+1],int(mask.sum()),4)
    return q*10+pred


def audit(r):
    r=np.asarray(r)
    if r.ndim!=2 or not r.size or r.dtype.kind not in 'ui' or r.min()<1 or r.max()>MAX_RANK:
        raise ValueError('expected 2-D integer ranks in 1..16633')
    r=r.astype('<u2')
    result={}
    for method in ('rank','direct_trim','base_mode','pattern','base_pattern'):
        data, misses=encode(r,method)
        if not np.array_equal(r,decode(data)): raise RuntimeError(method+' reconstruction failed')
        result[method]={'bytes':len(data),'bits_per_rank':8*len(data)/r.size,'exact':True}
        if method not in ('rank','direct_trim'):
            result[method]['correction_fraction']=misses/r.size
    return {'shape':list(r.shape),'arms':result,'scope':'Serialized base, generator, selectors, corrections and framing; excludes BF16 table, KATIE ledger and runtime memory.'}


if __name__=='__main__':
    print(json.dumps(audit(np.load(sys.argv[1],allow_pickle=False)),indent=2))
