# WHY: Extend the initialization-only search and verify candidates against many independent weight differences.
import numpy as np,time,sys
sys.path.insert(0,"/work")
from seed_numpy import scan,rank
A=np.load("/work/source.npz")["W1"]
target=float(A[0,0]-A[0,1])
t=time.time()
seeds=scan(10000000,1000000000,target)
np.save("/work/seeds_1b.npy",seeds)
print("elapsed",time.time()-t,"pair matches",len(seeds))
best=rank(seeds,A)
print("multicorner candidates",best[:30])
np.save("/work/seeds_rank_1b.npy",np.array(best))
