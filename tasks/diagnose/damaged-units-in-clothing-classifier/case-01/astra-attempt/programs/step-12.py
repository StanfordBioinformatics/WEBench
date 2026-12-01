# WHY: Finish the weight-only initialization provenance check over larger seeds and longer RNG offsets.
import numpy as np,time,sys
sys.path.insert(0,"/work")
from init_search import get_init
D=np.load("/work/source.npz"); B=D["W2"]
rows=np.array([0,4,11,18,30,58]); allidx=(rows[:,None]*12+np.arange(12)).ravel()
target=B[rows]; centered=target-target.mean(axis=1,keepdims=True)
best=[]; t=time.time()
for start in range(100000,1500000,4000):
    seeds=np.arange(start,start+4000,dtype=np.uint32)
    ini=get_init(seeds,9420+allidx).T.reshape(-1,len(rows),12)
    ini-=ini.mean(axis=2,keepdims=True)
    err=np.mean((ini-centered[None])**2,axis=(1,2))
    q=err.argmin(); best.append((float(err[q]),int(seeds[q]),9420))
    best=sorted(best)[:10]
print("fixed-offset best",best,"elapsed",time.time()-t)
template=centered[0]; tt=template@template; best2=[]
for seed in range(3000):
    raw=np.random.RandomState(seed).randint(0,2**32,size=251000,dtype=np.uint32)
    u=(raw&np.uint32(0xffffff)).astype(np.float64)/(2**24)*2/np.sqrt(12)-1/np.sqrt(12)
    cs=np.r_[0,np.cumsum(u)]; cs2=np.r_[0,np.cumsum(u*u)]
    sm=cs[12:]-cs[:-12]; ss=cs2[12:]-cs2[:-12]
    err=(ss-sm*sm/12+tt-2*np.correlate(u,template,"valid"))/12
    possible=np.flatnonzero(err[80000:250000]<.0036)+80000
    R=target[None]-u[possible[:,None]+allidx].reshape(-1,len(rows),12)
    R-=R.mean(axis=2,keepdims=True)
    errs=np.mean(R*R,axis=(1,2))
    if len(errs):
        q=errs.argmin(); best2.append((float(errs[q]),seed,int(possible[q])))
        best2=sorted(best2)[:10]
print("long-offset best",best2,"total elapsed",time.time()-t)
np.savez("/work/final_seed_scan.npz",fixed=np.array(best),offset=np.array(best2))
