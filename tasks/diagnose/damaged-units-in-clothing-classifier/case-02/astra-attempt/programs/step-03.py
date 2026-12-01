# WHY: Search initialization fingerprints in corner-weight differences; this compares weights only and does not execute a network.
import numpy as np, time
from scipy.ndimage import gaussian_filter
z=np.load("/work/source.npz"); a=z["W1"]
corners=np.array([0,1,26,27])
target=a[:,corners]-a[:,corners].mean(1,keepdims=True)
best=[]
t=time.time()
for seed in range(20000):
    rng=np.random.RandomState(seed)
    raw=rng.randint(0,2**32,size=12*784,dtype=np.uint32)
    ini=((raw&0xffffff).astype(np.float64)/2**24*2-1).reshape(12,784)/28
    q=ini[:,corners]-ini[:,corners].mean(1,keepdims=True)
    err=np.sqrt(np.mean((q-target)**2,axis=1))
    score=np.sort(err)[8]
    if len(best)<12 or score<best[-1][0]:
        best.append((score,seed,err))
        best.sort(key=lambda t:t[0]); best=best[:12]
np.set_printoptions(precision=8,suppress=True)
print("seconds",time.time()-t)
for score,seed,err in best:
    print("seed",seed,"9th error",score,"row errors",err)
np.savez("/work/seed_scan.npz",seeds=np.array([q[1] for q in best]),errors=np.stack([q[2] for q in best]))
