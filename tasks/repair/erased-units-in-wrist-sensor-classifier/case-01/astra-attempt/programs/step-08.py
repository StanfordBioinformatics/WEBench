# WHY: Test whether the first-layer initialization is recoverable from its residual correlation with stored weights.
import numpy as np, time
target=W["W1"].ravel()[:1024].copy();target-=target.mean()
scale=np.linalg.norm(target)*np.sqrt(len(target)/12)
best=[]; match=None;t=time.time()
for seed in range(1000000):
    rr=np.random.RandomState(seed).randint(0,2**32,size=1024,dtype=np.uint32)
    r=(rr&np.uint32(2**24-1)).astype(float)/2**24-.5
    score=float(r@target/scale)
    if len(best)<8 or score>best[-1][0]:
        best=sorted(best+[(score,seed)],reverse=True)[:8]
    if score>.30:
        rr=np.random.RandomState(seed).randint(0,2**32,size=41296,dtype=np.uint32)
        ci=((rr[36176:].reshape(320,16)[:,[2,4]]&np.uint32(2**24-1)).astype(float)/2**24-.5)*.5
        err=float(np.mean((ci-W["W3"][:,[2,4]])**2))
        print("possible",seed,score,"C error",err)
        if err<.003:
            match=seed;break
print("best",best,"match",match,"seconds",time.time()-t)
np.savez("/work/init_seed_search.npz",best=np.array(best),match=np.array(-1 if match is None else match))
