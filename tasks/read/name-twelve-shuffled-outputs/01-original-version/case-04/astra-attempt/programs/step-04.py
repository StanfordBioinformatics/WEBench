# WHY: Search for a shared initialization fingerprint using only fc1 weights and PRNG sequences.
import numpy as np, heapq, time
f=np.asarray(W["fc1_w"])
rows=np.array([14,46,55,57,61,62,63,65,80,102,104,108,120])
for i in rows:
    x=f[i]
    print("row",i,"range",np.round([x.min(),x.max()],6),
          "mean/std",np.round([x.mean(),x.std()],6),
          "kurtosis",np.mean((x-x.mean())**4)/x.std()**4)
offsets=np.array([308896,309024,309440,309568])
indices=offsets[:,None]+(rows[:,None]*128+np.arange(128)).ravel()[None,:]
target=f[rows].ravel(); target-=target.mean()
tn=np.linalg.norm(target)
best=[]; t=time.time()
for seed in range(10000):
    r=np.random.RandomState(seed).randint(0,2**32,size=int(indices.max()+1),dtype=np.uint32)
    x=(r[indices] & 0xffffff).astype(np.float64)/16777216.0-0.5
    scores=x@target/(np.linalg.norm(x,axis=1)*tn)
    k=int(np.argmax(scores)); item=(float(scores[k]),seed,int(offsets[k]))
    if len(best)<20: heapq.heappush(best,item)
    elif item[0]>best[0][0]: heapq.heapreplace(best,item)
print("Best head initialization matches:",sorted(best,reverse=True))
print("seconds:",time.time()-t)
np.save("/work/head_seed_scan.npy",np.array(sorted(best,reverse=True)))
