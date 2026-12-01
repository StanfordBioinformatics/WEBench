# WHY: Identify the source initialization seed by correlation with unchanged weight tensors, not network behavior.
import numpy as np, time
a=np.load('/work/source_weights.npz')
B=a['W2'].ravel(); C=a['W3'].ravel()
B0=B-B.mean()
records=[]
t=time.time()
for seed in range(50000):
    z=np.random.RandomState(seed).randint(0,2**32,size=10902,dtype=np.uint32)
    u=(z&0xffffff).astype(float)/2**24*2-1
    v=u[9420:10188]
    corr=(v@B0)/np.sqrt((v@v)*(B0@B0))
    if corr>.16:
        c=u[10252:10892]
        cc=(c@C)/np.sqrt((c@c)*(C@C))
        records.append((corr,cc,seed))
records.sort(reverse=True)
print('elapsed',time.time()-t,'top candidates',records[:20])
np.save('/work/rng_candidates.npy',np.array(records))
