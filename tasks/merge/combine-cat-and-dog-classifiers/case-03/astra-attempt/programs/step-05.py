# WHY: Search common MT19937 initialization seeds using weight correlation only, to identify learned versus initialization components.
import numpy as np, time, heapq
S=np.load('/work/sources.npz')
target=np.stack([S[p+'_c1_W'].ravel()[:192] for p in ('A','B')])
target=target-target.mean(1,keepdims=True)
target/=np.linalg.norm(target,axis=1,keepdims=True)
best=[[],[]]; hits=[]
start=time.time()
seeds=list(range(200000))+[20200101+i for i in range(0,70101,100)]+[2024,2025,2026,314159,123456,1234567,12345678,123456789,8675309]
for seed in seeds:
    rs=np.random.RandomState(seed)
    a=(rs.randint(0,2**32,size=192,dtype=np.uint32)&0xffffff).astype(np.float64)
    a-=a.mean(); a/=np.linalg.norm(a)
    corr=target@a
    for j in range(2):
        item=(float(corr[j]),seed)
        if len(best[j])<5: heapq.heappush(best[j],item)
        elif item>best[j][0]: heapq.heapreplace(best[j],item)
    if np.max(corr)>.65: hits.append((seed,corr.tolist()))
print("seconds",time.time()-start)
print("best", [sorted(b,reverse=True) for b in best])
print("hits",hits)
np.savez('/work/seedsearch.npz', best=np.array([sorted(b,reverse=True) for b in best]))
