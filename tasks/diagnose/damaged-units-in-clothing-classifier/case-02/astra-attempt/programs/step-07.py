# WHY: Search a larger seed range for a strong initialization fingerprint, with a cheap corner prefilter.
import numpy as np, time
z=np.load("/work/source.npz"); a=z["W1"]
corn=np.array([0,1,26,27]);tar=a[:,corn]-a[:,corn].mean(1,keepdims=True)
best=[]; matches=[];t=time.time(); tested=0
for seed in range(1000000):
    rng=np.random.RandomState(seed)
    r=rng.randint(0,2**32,size=28,dtype=np.uint32)
    f=((r&0xffffff).astype(np.float64)/2**24*2-1)/28
    q=f[corn];q-=q.mean()
    err0=np.sqrt(np.mean((q-tar[0])**2))
    if err0>0.003:
        continue
    tested+=1
    rng=np.random.RandomState(seed)
    r=rng.randint(0,2**32,size=12*784,dtype=np.uint32)
    ini=((r&0xffffff).astype(np.float64)/2**24*2-1).reshape(12,784)/28
    q=ini[:,corn];q-=q.mean(1,keepdims=True)
    err=np.sqrt(np.mean((q-tar)**2,axis=1))
    score=np.sort(err)[8]
    if len(best)<10 or score<best[-1][0]:
        best.append((score,seed,err));best.sort(key=lambda x:x[0]);best=best[:10]
    if err0<0.0002:matches.append((seed,err0,score))
print("seconds",time.time()-t,"passed prefilter",tested)
np.set_printoptions(precision=8,suppress=True)
for item in best:print(item)
print("Individual close matches",matches[:100])
np.savez("/work/large_seed_scan.npz",seeds=[p[1] for p in best],errors=np.stack([p[2] for p in best]))
