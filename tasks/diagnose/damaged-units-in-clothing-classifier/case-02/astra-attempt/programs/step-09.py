# WHY: Compare bias-plus-corner invariants against possible initial weights; this is independent weight-only localization evidence.
import numpy as np,time
z=np.load("/work/source.npz");a=z["W1"];b=z["b1"]
obs=a[:,0]+b
best=[];t=time.time()
for seed in range(50000):
    r=np.random.RandomState(seed).randint(0,2**32,size=12*784+12,dtype=np.uint32)
    f=((r&0xffffff).astype(np.float64)/2**24*2-1)/28
    pred=f[np.arange(12)*784]+f[12*784:]
    err=np.abs(pred-obs)
    score=np.sort(err)[8]
    if len(best)<10 or score<best[-1][0]:
        best.append((score,seed,err));best.sort(key=lambda q:q[0]);best=best[:10]
np.set_printoptions(precision=8,suppress=True)
print("seconds",time.time()-t,"observed",obs)
for v in best:print(v)
