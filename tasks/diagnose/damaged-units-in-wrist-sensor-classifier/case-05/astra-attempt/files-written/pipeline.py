
import numpy as np
K=np.load("/work/seed_constraints.npz"); M=K["masks"]; rhs=K["rhs"]
S=np.load("/work/source.npz")
want=np.rint((S["W3"][[0,0,1],[46,138,46]]+.0625)*2**27).astype(np.uint32)
def filt(seeds,start,stop):
    if not len(seeds):return seeds
    s=seeds.copy(); accum=np.zeros((stop-start,len(s)),dtype=np.uint32)
    tmp=np.empty_like(accum)
    for j in range(241):
        if j:s=np.uint32(1812433253)*(s^(s>>np.uint32(30)))+np.uint32(j)
        np.bitwise_and(M[start:stop,j,None],s[None,:],out=tmp)
        np.bitwise_xor(accum,tmp,out=accum)
    ok=np.all((np.bitwise_count(accum)&1)==rhs[start:stop,None],axis=0)
    return seeds[ok]
def block(lo,hi,batch=32768):
    survivors=[]; exact=[]
    for k in range(lo,hi,batch):
        x=np.arange(k,min(k+batch,hi),dtype=np.uint32)
        x=filt(x,0,4);x=filt(x,4,8);x=filt(x,8,32)
        survivors.extend(x.tolist())
        for seed in x:
            z=np.random.RandomState(int(seed)).randint(0,2**32,size=4795,dtype=np.uint32)
            if np.array_equal(z[[4538,4630,4794]]&0xffffff,want):
                exact.append(int(seed))
    return survivors,exact


def pipeline(lo,hi):
    first=[filt(np.arange(k,min(k+32768,hi),dtype=np.uint32),0,4) for k in range(lo,hi,32768)]
    x=np.concatenate(first)
    second=[filt(x[k:k+32768],4,8) for k in range(0,len(x),32768)]
    x=np.concatenate(second) if second else np.array([],dtype=np.uint32)
    x=filt(x,8,32)
    exact=[]
    for seed in x:
        z=np.random.RandomState(int(seed)).randint(0,2**32,size=4795,dtype=np.uint32)
        if np.array_equal(z[[4538,4630,4794]]&0xffffff,want):exact.append(int(seed))
    return x.tolist(),exact
