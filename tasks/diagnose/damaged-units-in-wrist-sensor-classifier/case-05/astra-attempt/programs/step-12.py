# WHY: Benchmark a vectorized seed filter derived solely from exact weight constraints.
import numpy as np,time
K=np.load("/work/seed_constraints.npz"); M=K["masks"]; rhs=K["rhs"]
def filt(seeds,ncon):
    s=seeds.copy(); accum=np.zeros((ncon,len(s)),dtype=np.uint32)
    tmp=np.empty_like(accum)
    for j in range(242):
        if j:
            s=np.uint32(1812433253)*(s^(s>>np.uint32(30)))+np.uint32(j)
        np.bitwise_and(M[:ncon,j,None],s[None,:],out=tmp)
        np.bitwise_xor(accum,tmp,out=accum)
    ok=np.all((np.bitwise_count(accum)&1)==rhs[:ncon,None],axis=0)
    return seeds[ok]
for nc in [1,4,8]:
    t=time.time();N=2**20;hits=[]
    for lo in range(0,N,2**15):
        hits.append(filt(np.arange(lo,lo+2**15,dtype=np.uint32),nc))
    h=np.concatenate(hits)
    print(nc,"constraints:",len(h),"survive; seconds",time.time()-t,
          "projected full-search seconds",(time.time()-t)*4096)
np.save("/work/seed_filter_sample.npy",h)
