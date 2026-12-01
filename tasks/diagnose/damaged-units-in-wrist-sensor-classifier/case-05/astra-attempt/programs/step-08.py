# WHY: Test initialization layout/offset hypotheses against exact untouched weights; this does not evaluate a network.
import numpy as np,time
S=np.load("/work/source.npz")
v=np.rint((S["W3"][[0,1,2],[46,46,46]]+.0625)*2**27).astype(np.uint32)
t=time.time();hits=[]
ranges=[(0,100000),(20200000,20300000)]
for lo,hi in ranges:
    for seed in range(lo,hi):
        raw=np.random.RandomState(seed).randint(0,2**32,size=150000,dtype=np.uint32)
        r=raw&0xffffff
        ix=np.flatnonzero(r[:-512]==v[0])
        for k in ix:
            for step in (1,256):
                if r[k+step]==v[1] and r[k+2*step]==v[2]:
                    hits.append((seed,int(k),step,"low"))
        # High-bit convention is checked only for the small-seed range.
        if seed<100000:
            r=raw>>8
            ix=np.flatnonzero(r[:-512]==v[0])
            for k in ix:
                for step in (1,256):
                    if r[k+step]==v[1] and r[k+2*step]==v[2]:
                        hits.append((seed,int(k),step,"high"))
        if hits:
            print("MATCHES",hits)
            break
    if hits:break
    print("finished range",lo,hi,"seconds",time.time()-t)
print("seconds",time.time()-t)
if hits:
    h=hits[0]
    np.savez("/work/initialization_key.npz",seed=h[0],index=h[1],step=h[2],bits=h[3])
