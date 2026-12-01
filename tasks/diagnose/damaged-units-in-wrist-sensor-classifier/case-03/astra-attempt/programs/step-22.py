# WHY: Search weight fingerprints for nearby donor seeds; no network evaluation or behavioral fitting.
import numpy as np,time
from scipy.fft import dct
D=np.load("/work/source.npz")
bad=np.array([0,2,9])
T=dct(D["W1"][bad].reshape(3,2,48),axis=-1,norm="ortho")[:,:,12:].reshape(3,-1)
T/=np.linalg.norm(T,axis=1,keepdims=True)
seeds=list(range(310965649-20000,310965649+20001))
seeds+=list(range(10000))
best=[]; t=time.time()
for seed in seeds:
    r=np.random.RandomState(seed).randint(0,2**32,size=1152,dtype=np.uint32)
    x=(r&np.uint32(0xffffff)).astype(np.float64).reshape(12,2,48)/2**24-.5
    f=dct(x,axis=-1,norm="ortho")[:,:,12:].reshape(12,-1)
    f/=np.linalg.norm(f,axis=1,keepdims=True)
    sim=T@f.T
    score=float(np.max(sim))
    if len(best)<12 or score>best[-1][0]:
        p,q=np.unravel_index(np.argmax(sim),sim.shape)
        best=sorted(best+[(score,seed,int(bad[p]),int(q),sim.max(1).tolist())],reverse=True)[:12]
print("Best donor fingerprints",best,"seconds",time.time()-t)
import json
json.dump(best,open("/work/donor_seeds.json","w"))
