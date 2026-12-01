# WHY: Build and benchmark a staged, weight-derived initialization-seed search.
import numpy as np,time,concurrent.futures
code=r'''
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
'''
open("/work/seedsearch.py","w").write(code)
exec(code)
for threads in [1,2]:
    t=time.time();N=2**23
    if threads==1:r=block(0,N)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as p:
            r=list(p.map(lambda x:block(*x),[(0,N//2),(N//2,N)]))
    dt=time.time()-t
    print("threads",threads,"seconds",dt,"full-range estimate",dt*512,"results",r)
