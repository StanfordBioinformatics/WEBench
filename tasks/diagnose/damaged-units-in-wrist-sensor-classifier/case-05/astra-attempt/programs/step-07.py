# WHY: Search initialization offsets by exact weight matches, allowing prior RNG use before model construction.
import numpy as np,time
S=np.load("/work/source.npz")
wanted=np.rint((S["W3"][[0,0,1],[46,138,46]]+.0625)*2**27).astype(np.uint32)
t=time.time(); hits=[]
seeds=list(range(10000))
# Include conventional large fixed seeds; these are initialization hypotheses, not external data.
seeds += [12345,123456,1234567,12345678,123456789,314159,3141592,31415926,
          271828,2718281,8675309,20240101,20250101,20260101,20250308,20250501,20250601,
          20250701,20250801,20250901,20251001,20251101,20251201,20260301,
          0xdeadbeef,0xc0ffee]
for seed in seeds:
    r=np.random.RandomState(seed).randint(0,2**32,size=200000,dtype=np.uint32)&0xffffff
    idx=np.flatnonzero(r[:-256]==wanted[0])
    for k in idx:
        if r[k+92]==wanted[1] and r[k+256]==wanted[2]:
            hits.append((seed,int(k)))
            print("MATCH",seed,"W3 offset",int(k)-46)
    if hits:break
print("matches",hits,"seconds",time.time()-t)
if hits:
    np.savez("/work/initialization_key.npz",seed=hits[0][0],off3=hits[0][1]-46)
