# WHY: Extend initialization fingerprinting; all comparisons are between generated initialization weights and supplied weights.
import numpy as np, time, sys
sys.path.insert(0,"/work")
from seedscan import scan
a=W["conv1_w"].reshape(32,45)
target=(a/np.linalg.norm(a,axis=1,keepdims=True)).ravel()
start=time.time()
best=[]
found=[]
maxpartial=(-1,0)
for first in range(2000000,202000000,100000):
    hits,top=scan(np.arange(first,first+100000,dtype=np.uint32),target)
    maxpartial=max(maxpartial,top)
    for partial,seed in hits:
        raw=np.random.RandomState(seed).randint(0,2**32,size=1440,dtype=np.uint32)
        u=(raw&0xffffff).astype(float)/8388608.-1
        corr=float(u@target/(np.linalg.norm(u)*np.sqrt(32)))
        best.append((corr,seed,partial))
        if corr>.35:
            found.append((corr,seed,partial))
    if found:
        break
best.sort(reverse=True)
print("searched through:",first+100000,"elapsed:",time.time()-start)
print("best full matches:",best[:10],"max partial:",maxpartial)
print("convincing matches:",found)
np.savez("/work/seed_range_2m_202m.npz",best=np.array(best[:100]),found=np.array(found),
         next_seed=np.array(first+100000))
