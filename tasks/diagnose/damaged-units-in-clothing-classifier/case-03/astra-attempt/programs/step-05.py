# WHY: Test initialization fingerprints across all rows, with robust comparisons that tolerate nonconstant corner pixels.
import numpy as np,time
s=np.load("/work/source.npz"); A=s["W1"]
p=np.array([0,1,2,27,28,55,756,783])
obs=A[:,p]-A[:,[0]]
best=[]
t=time.time()
for seed in range(100000):
    r=np.random.RandomState(seed).randint(0,2**32,size=12*784+12,dtype=np.uint32)
    ini=((r[:12*784].reshape(12,784)[:,p]&0xffffff).astype(float)/2**24*2-1)/28
    dif=ini-ini[:,[0]]
    e=np.abs(dif[:,1:]-obs[:,1:])
    # Count close corner-difference matches; use the first two adjacent pairs separately.
    count=int(np.sum(e<2e-6))
    row2=int(np.sum(np.max(e[:,:2],axis=1)<2e-6))
    if count>=4 or row2>=1:
        best.append((row2,count,seed,float(np.median(e))))
print("elapsed",time.time()-t)
print("best",sorted(best,reverse=True)[:30])
np.savez("/work/seed_scan_all.npz",best=np.array(best))
for _,_,seed,_ in sorted(best,reverse=True)[:3]:
    r=np.random.RandomState(seed).randint(0,2**32,size=12*784+12,dtype=np.uint32)
    ini=((r[:12*784].reshape(12,784)[:,p]&0xffffff).astype(float)/2**24*2-1)/28
    print("seed",seed,"corner difference errors\n",np.round(ini-ini[:,[0]]-obs,6))
