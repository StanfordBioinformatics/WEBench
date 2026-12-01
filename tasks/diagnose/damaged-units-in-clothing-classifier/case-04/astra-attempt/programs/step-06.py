# WHY: Test initialization fingerprints jointly across rows, robustly allowing three replacements.
import numpy as np,time,heapq
z=np.load("/work/source_weights.npz"); A=z["W1"]; b=z["b1"]
ix=np.array([0,27,756,783])
obs=A[:,ix]+b[:,None]
rank=[]
start=time.time()
for seed in range(50000):
    r=np.random.RandomState(seed).randint(0,2**32,size=9420,dtype=np.uint32)
    init=((r&0xffffff).astype(np.float64)/2**24*2-1)/28
    expected=init[:9408].reshape(12,784)[:,ix]+init[9408:,None]
    err=np.sqrt(np.mean((obs-expected)**2,axis=1))
    score=float(np.mean(np.sort(err)[:9]))
    item=(-score,seed,err)
    if len(rank)<20:
        heapq.heappush(rank,item)
    elif score < -rank[0][0]:
        heapq.heapreplace(rank,item)
print("seconds",time.time()-start)
for negscore,seed,err in sorted(rank,key=lambda t:-t[0]):
    print(seed,-negscore,np.round(err,6))
np.savez("/work/seed_search_joint.npz",seeds=[t[1] for t in rank],errors=[t[2] for t in rank])
