# WHY: Extend weight-only initialization matching to larger seeds using independent corner differences.
import numpy as np,time
z=np.load("/work/source_weights.npz"); A=z["W1"]; b=z["b1"]
obs1=A[:,1:3]-A[:,0,None]
obs2=A[:,[27,756,783]]-A[:,0,None]
hits=[]; strong=[]; bestscore=(1e9,None,None)
start=time.time()
for seed in range(50000,1000000):
    r=np.random.RandomState(seed).randint(0,2**32,size=9420,dtype=np.uint32)
    v=((r&0xffffff).astype(np.float64)/2**24*2-1)/28
    init=v[:9408].reshape(12,784)
    d1=init[:,1:3]-init[:,0,None]
    err=np.max(np.abs(obs1[:,None,:]-d1[None,:,:]),axis=2)
    ii,jj=np.where(err<1e-5)
    for i,j in zip(ii,jj):
        e2=np.max(np.abs(obs2[i]-(init[j,[27,756,783]]-init[j,0])))
        hits.append((seed,int(i),int(j),float(err[i,j]),float(e2)))
        if e2<1e-4:
            print("CORROBORATED",hits[-1],flush=True)
            strong.append(hits[-1])
    corners=init[:,[0,27,756,783]]+v[9408:,None]
    errs=np.sqrt(np.mean((A[:,[0,27,756,783]]+b[:,None]-corners)**2,axis=1))
    score=float(np.mean(np.sort(errs)[:9]))
    if score<bestscore[0]:
        bestscore=(score,seed,errs.copy())
    if np.sum(errs<1e-4)>=8:
        print("SOURCE SEED",seed,"errors",errs,flush=True)
        break
print("stopped at",seed,"seconds",time.time()-start)
print("best joint",bestscore)
print("fingerprint hits",hits)
np.savez("/work/seed_search_extended.npz",hits=np.array(hits),strong=np.array(strong),
         best_seed=bestscore[1],best_errors=bestscore[2],last_seed=seed)
