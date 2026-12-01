# WHY: Search standard MT19937 initializations for agreement with nearly inactive stored weight columns.
import numpy as np, time, heapq
w=np.load("/work/source_weights.npz")
C=w["W3"]
offset=320*96+320+16*320+16
nrows=24
cols=np.array([4,7,13])
target=C[:nrows,cols]
best=[]
start=time.time()
seeds=list(range(20000))+[20240,20241,20242,20243,20244,20245,20246,20247,20248,20249,31415,314159,12345,123456,1234567,202401,202402,202403,202501,202502,202503,202504,202505,202506,202601,202602,202603,271828,8675309]
for seed in seeds:
    rng=np.random.RandomState(seed)
    u=rng.randint(0,2**32,size=offset+nrows*16,dtype=np.uint32)[offset:].reshape(nrows,16)
    init=((u[:,cols]&0xffffff).astype(np.float64)/2**24-.5)*.5
    err=float(np.mean((init-target)**2))
    if len(best)<10: heapq.heappush(best,(-err,seed))
    elif err < -best[0][0]: heapq.heapreplace(best,(-err,seed))
best=sorted([(-e,s) for e,s in best])
print("seconds",time.time()-start,"best errors/seeds",best)
np.savez("/work/seed_search.npz",errors=np.array([v[0] for v in best]),seeds=np.array([v[1] for v in best]))
