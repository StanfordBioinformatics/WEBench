# WHY: Recover possible initialization seeds by matching bias-invariant border-weight differences.
import numpy as np, time
z=np.load("/work/source_weights.npz"); A=z["W1"]
obs=A[:,1:3]-A[:,0,None]
best=[[] for _ in range(12)]
hits=[]
start=time.time()
for seed in range(50000):
    rs=np.random.RandomState(seed)
    u=rs.randint(0,2**32,size=9408,dtype=np.uint32).reshape(12,784)[:,:3]
    init=((u&0xffffff).astype(np.float64)/2**24*2-1)/28
    dif=init[:,1:3]-init[:,0,None]
    errors=np.max(np.abs(obs[:,None,:]-dif[None,:,:]),axis=2)
    mins=errors.min(axis=1); ids=errors.argmin(axis=1)
    for j in range(12):
        if len(best[j])<4 or mins[j]<best[j][-1][0]:
            best[j].append((float(mins[j]),seed,int(ids[j])))
            best[j]=sorted(best[j])[:4]
        if mins[j]<1e-5:
            hits.append((j,float(mins[j]),seed,int(ids[j])))
print("seconds",time.time()-start)
for j in range(12):
    print(j,best[j])
print("tight matches",hits)
np.savez("/work/seed_search.npz",best=np.array(best),hits=np.array(hits))
