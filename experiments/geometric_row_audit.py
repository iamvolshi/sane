"""CPU exact BF16 board-row inheritance audit; numpy only.
Run: ~/workspace/.fwvenv/bin/python experiments/geometric_row_audit.py [tensor_codes.npy]
Input: 2-D uint16 BF16 bit patterns in original tensor order, not ranks.
No permutation, quality loss, or checkpoint modification.
"""
import hashlib
import json
import struct
import sys
import zlib
import numpy as np


def pack(a, bits):
    a = np.asarray(a, dtype=np.uint16).ravel()
    return np.packbits(((a[:, None] >> np.arange(bits, dtype=np.uint16)) & 1).astype('u1').ravel(), bitorder='little').tobytes()


def unpack(b, n, bits):
    x = np.unpackbits(np.frombuffer(b, 'u1'), bitorder='little', count=n*bits).reshape(n,bits)
    return (x.astype('u2') << np.arange(bits,dtype='u2')).sum(axis=1).astype('u2')


def modes(a, width):
    # Mode per group, without allocating a groups x 512 histogram.
    rows, cols = a.shape
    out = np.empty((rows, (cols+width-1)//width), 'u2')
    for start in range(0, rows, 128):
        x = a[start:start+128]
        padded = np.pad(x, ((0,0),(0,(-cols)%width)), constant_values=512)
        groups = padded.reshape(-1,width)
        # Encode group and row into one histogram; bound working size.
        for i in range(0,len(groups),1024):
            g = groups[i:i+1024].astype('i4')
            count = np.bincount((g+513*np.arange(len(g))[:,None]).ravel(),minlength=513*len(g)).reshape(-1,513)
            out[start:start+len(x)].flat[i:i+len(g)] = count[:,:512].argmax(axis=1)
    return out


def make_blob(method, shape, width, streams):
    parts = [zlib.compress(s,9) for s in streams]
    h = json.dumps([method,list(shape),width,[len(p) for p in parts]],separators=(',',':')).encode()
    return struct.pack('<I',len(h))+h+b''.join(parts)


def encode(a, method, width=0):
    r,c = a>>7,a&127
    if method=='direct': return make_blob(method,a.shape,0,[a.astype('<u2').tobytes()]),None
    if method=='split': return make_blob(method,a.shape,0,[pack(r,9),pack(c,7)]),None
    if method=='implicit':
        # Explicit hypothesis: tensor row determines board row; skip nonfinite row 255.
        y=np.arange(a.shape[0],dtype='u2')%510
        pred=np.broadcast_to((y+(y>=255))[:,None],a.shape)
        streams=[]
    elif method=='parent':
        p=modes(r,width)
        pred=np.repeat(p,width,axis=1)[:,:a.shape[1]]
        streams=[pack(p,9)]
    else: raise ValueError(method)
    mask=pred!=r
    streams.extend([pack(mask,1),pack(r[mask],9),pack(c,7)])
    return make_blob(method,a.shape,width,streams),float(mask.mean())


def decode(b):
    hlen,=struct.unpack_from('<I',b)
    method,shape,width,sizes=json.loads(b[4:4+hlen]); pos=4+hlen
    ss=[]
    for size in sizes:
        ss.append(zlib.decompress(b[pos:pos+size])); pos+=size
    if pos!=len(b): raise ValueError('trailing bytes')
    n,m=shape; count=n*m
    if method=='direct': return np.frombuffer(ss[0],'<u2').reshape(shape)
    if method=='split': return ((unpack(ss[0],count,9)<<7)|unpack(ss[1],count,7)).reshape(shape)
    if method=='implicit':
        y=np.arange(n,dtype='u2')%510
        r=np.broadcast_to((y+(y>=255))[:,None],shape).copy(); j=0
    elif method=='parent':
        p=unpack(ss[0],n*((m+width-1)//width),9).reshape(n,-1)
        r=np.repeat(p,width,axis=1)[:,:m].copy(); j=1
    else: raise ValueError(method)
    mask=unpack(ss[j],count,1).reshape(shape).astype(bool)
    r[mask]=unpack(ss[j+1],int(mask.sum()),9)
    return (r<<7)|unpack(ss[j+2],count,7).reshape(shape)


def audit(a):
    if a.dtype!=np.dtype('uint16') or a.ndim!=2 or not a.size or np.any(((a>>7)&255)==255):
        raise ValueError('expected nonempty finite BF16 uint16 matrix')
    arms={}
    for method,width in [('direct',0),('split',0),('implicit',0)]+[('parent',w) for w in sorted(set([8,32,64,128,a.shape[1]]))]:
        b,miss=encode(a,method,width)
        if not np.array_equal(a,decode(b)): raise RuntimeError('roundtrip failure')
        arms[f'{method}:{width}']={'bytes':len(b),'bits_per_weight':8*len(b)/a.size,'row_inherited_fraction':None if miss is None else 1-miss}
    return {'shape':list(a.shape),'sha256':hashlib.sha256(a.astype('<u2').tobytes()).hexdigest(),'arms':arms,'best':min(arms,key=lambda k:arms[k]['bytes'])}


if __name__=='__main__':
    if len(sys.argv)==2:
        result={'source':'provided matrix; provenance must be verified separately','matrix':audit(np.load(sys.argv[1],allow_pickle=False))}
    else:
        rng=np.random.default_rng(29); shape=(256,512)
        c=rng.integers(0,128,shape,dtype='u2'); y=np.arange(shape[0],dtype='u2')%510
        row=np.broadcast_to((y+(y>=255))[:,None],shape)
        def finite_rows(shape):
            a=rng.integers(0,510,shape,dtype='u2'); return a+(a>=255)
        shared=np.repeat(finite_rows((shape[0],8)),64,axis=1)
        noisy=shared.copy(); mask=rng.random(shape)<.1; noisy[mask]=finite_rows((int(mask.sum()),))
        vals={'implicit_geometry':row,'shared_64':shared,'shared_64_10pct_noise':noisy,'random':finite_rows(shape)}
        result={'source':'synthetic, seed 29; NOT Nemotron','matrices':{k:audit((v<<7)|c) for k,v in vals.items()}}
    result['scope']='Exact serialized diagnostic including headers, parent rows, masks, exceptions and columns. Excludes KATIE ledger, runtime memory and model metadata.'
    print(json.dumps(result,indent=2))
