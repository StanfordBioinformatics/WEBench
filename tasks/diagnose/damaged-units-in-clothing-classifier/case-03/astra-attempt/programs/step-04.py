# WHY: Search initialization fingerprints retained in constant-background weights; this uses only weight differences.
import numpy as np, time
s=np.load("/work/source.npz"); A=s["W1"]
t=time.time()
# PyTorch's CPU uniform float generator takes the low 24 bits of MT19937 output.
# Common shifts from training cancel in differences of never-lit corner pixels.
p=np.array([0,1,27,28])
obs=A[0,p]-A[0,0]
best=[]
matches=[]
for seed in range(100000):
    r=np.random.RandomState(seed).randint(0,2**32,size=29,dtype=np.uint32)
    u=((r[p]&0xffffff).astype(np.float64)/2**24*2-1)/28
    delta=u-u[0]
    err=float(np.max(abs(delta-obs)))
    if err<.002:
        best.append((err,seed))
    if err<2e-6:
        matches.append((err,seed))
print("elapsed",time.time()-t,"exact matches",matches)
print("closest",sorted(best)[:12])
np.savez("/work/seed_scan.npz",best=np.array(sorted(best)))
for _,seed in sorted(best)[:3]:
    r=np.random.RandomState(seed).randint(0,2**32,size=12*784+12+64*12+64+10*64+10,dtype=np.uint32)
    u=(r&0xffffff).astype(float)/2**24*2-1
    init=u[:12*784].reshape(12,784)/28
    initb=u[12*784:12*784+12]/28
    errs=[]
    for j in range(12):
        res=A[j,p]-init[j,p]
        errs.append(np.ptp(res))
    print("seed",seed,"per-row corner residual ranges",errs)
    print("bias initial",initb)
