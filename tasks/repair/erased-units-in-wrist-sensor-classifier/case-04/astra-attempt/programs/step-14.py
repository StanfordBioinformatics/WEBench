# WHY: Search exact PRNG weight signatures while allowing unknown earlier random draws.
import numpy as np,time
w=np.load("/work/source_weights.npz")
sig=np.rint((w["W3"][124]+.25)*2**25).astype(np.uint32)
start=time.time();found=[]
length=1_000_000
for seed in range(1000,20000):
    raw=np.random.RandomState(seed).randint(0,2**32,size=length,dtype=np.uint32)&0xffffff
    pos=np.flatnonzero(raw==sig[0])
    for p in pos:
        if p+16<=length and np.array_equal(raw[p:p+16],sig):
            found.append((seed,int(p),int(p-38160)))
            print("EXACT MATCH",found[-1])
            break
    if found:break
print("seconds",time.time()-start,"matches",found)
np.savez("/work/seed_search_offset.npz",matches=np.array(found,dtype=np.int64).reshape(-1,3))
