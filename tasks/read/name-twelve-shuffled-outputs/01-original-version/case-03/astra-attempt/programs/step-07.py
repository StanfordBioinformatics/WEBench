# WHY: Extend initialization alignment to larger seeds; inspect compiler availability
# solely to accelerate this numerical computation.
import numpy as np, time, sys, shutil
sys.path.insert(0,"/work")
from prng import first_mt
print("Local C compilers:",shutil.which("gcc"),shutil.which("cc"))
a=W["conv1_w"].reshape(32,45).copy()
a/=np.linalg.norm(a,axis=1,keepdims=True)
flat=a.ravel()
t=a[0]-a[0].mean(); t/=np.linalg.norm(t)
print("First-filter kurtosis:",float(np.mean(t**4)/(np.mean(t**2)**2)-3))
hits=[]; best=(-1,None)
t0=time.time()
for start in range(1000000,30000000,8192):
    seeds=np.arange(start,min(start+8192,30000000),dtype=np.uint32)
    r=first_mt(seeds,n=45)
    z=(r&0xffffff).astype(float)/2**24-.5
    z-=z.mean(axis=0)
    s=(t@z)/np.linalg.norm(z,axis=0)
    ii=int(np.argmax(s))
    if s[ii]>best[0]: best=(float(s[ii]),int(seeds[ii]))
    for i in np.flatnonzero(s>.72):
        seed=int(seeds[i])
        rr=np.random.RandomState(seed).randint(0,2**32,1440,dtype=np.uint32)
        zz=(rr&0xffffff).astype(float)/2**24-.5
        full=float(np.dot(flat,zz)/(np.linalg.norm(flat)*np.linalg.norm(zz)))
        hits.append((full,seed,float(s[i])))
    if hits and max(x[0] for x in hits)>.5: break
print("Best first-filter match:",best)
print("Full-tensor matches:",sorted(hits,reverse=True)[:30])
print("Searched through:",int(seeds[-1]),"seconds:",time.time()-t0)
np.savez("/work/extended_seed_hits.npz",hits=np.array(hits))
