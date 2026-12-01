# WHY: Complete the finite initialization-fingerprint search, accepting evidence only from broad multi-row agreement.
import numpy as np,time,sys
sys.path.insert(0,"/work")
from seed_numpy import scan,rank
A=np.load("/work/source.npz")["W1"]
target=float(A[0,0]-A[0,1])
start=time.time(); allbest=[]
for lo in range(1000000000,2**32,500000000):
    hi=min(2**32,lo+500000000)
    seeds=scan(lo,hi,target)
    np.save(f"/work/seeds_{lo}_{hi}.npy",seeds)
    best=rank(seeds,A)
    allbest.extend(best)
    print("range",lo,hi,"elapsed",round(time.time()-start,1),"best",best[:2],flush=True)
    strong=[r for r in best if r[1]>=15]
    if strong:
        print("STRONG MATCH",strong)
        break
np.save("/work/seeds_rank_remaining.npy",np.array(allbest))
print("top",sorted(allbest,reverse=True)[:15])
