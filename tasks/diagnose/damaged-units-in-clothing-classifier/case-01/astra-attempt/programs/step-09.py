# WHY: Compare likely initialization-dominated weight rows with generated initializer patterns to infer provenance.
import numpy as np,time
D=np.load("/work/source.npz"); B=D["W2"]
rows=np.array([0,4,11,18,30,58])
template=B[0]-B[0].mean(); tt=template@template
allidx=(rows[:,None]*12+np.arange(12)[None,:]).ravel()
T=B[rows]
best=[]; t=time.time()
for seed in range(10000):
    raw=np.random.RandomState(seed).randint(0,2**32,size=81000,dtype=np.uint32)
    u=(raw&np.uint32(0xffffff)).astype(np.float64)/(2**24)*2/np.sqrt(12)-1/np.sqrt(12)
    # Score each possible alignment of the first 12-weight template.
    cs=np.r_[0,np.cumsum(u)]; cs2=np.r_[0,np.cumsum(u*u)]
    sm=cs[12:]-cs[:-12]; ss=cs2[12:]-cs2[:-12]
    cross=np.correlate(u,template,"valid")
    err=(ss-sm*sm/12+tt-2*cross)/12
    possible=np.flatnonzero(err[:80000]<.0025)
    possible=possible[possible+allidx[-1]<len(u)]
    if len(possible):
        R=T[None,:,:]-u[possible[:,None]+allidx].reshape(-1,len(rows),12)
        centered=R-R.mean(axis=2,keepdims=True)
        errs=np.mean(centered**2,axis=(1,2))
        q=np.argmin(errs)
        score=float(errs[q])
        if len(best)<10 or score<best[-1][0]:
            best.append((score,seed,int(possible[q]),float(err[possible[q]])))
            best=sorted(best)[:10]
print("elapsed",time.time()-t)
print("best multi-row initializer alignments",best)
np.savez("/work/upper_seed_scan.npz",results=np.array(best))
