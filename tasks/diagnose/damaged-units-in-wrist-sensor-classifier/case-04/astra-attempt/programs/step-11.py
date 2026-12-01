# WHY: Search a large seed range efficiently, accepting only complete unchanged-row fingerprint matches.
import numpy as np,time,sys
sys.path.insert(0,'/work')
from mtfinger import fingerprint
S=np.load('/work/source.npz')
q=np.round((S['W2'][107]*np.sqrt(12)/2+.5)*2**24).astype(np.int64)
lookup=np.zeros(2**24,dtype=np.uint8)
for x in q:
    lookup[x-1:x+2]=1
# Benchmark fixed batch sizes on RNG calculations only.
timings=[]
for batch in [5000,10000,20000,50000,100000]:
    t=time.time()
    for a in range(0,1000000,batch):
        fingerprint(np.arange(a,a+batch,dtype=np.uint32))
    timings.append((time.time()-t,batch))
print('batch timings',timings)
batch=min(timings)[1]
t=time.time(); found=[]; raw=0
for start in range(0,100000000,batch):
    z=fingerprint(np.arange(start,min(start+batch,100000000),dtype=np.uint32))&np.uint32(0xffffff)
    hits=np.flatnonzero(lookup[z]);raw+=len(hits)
    for h in hits:
        seed=int(start+h)
        full=np.random.RandomState(seed).randint(0,2**32,size=2460,dtype=np.uint32)
        row=(full[2448:2460]&np.uint32(0xffffff)).astype(np.int64)
        if np.max(np.abs(np.sort(row)-np.sort(q)))<=1:
            found.append(seed)
    if found:break
print('searched through',min(start+batch,100000000),'raw matches',raw,'verified',found,'seconds',time.time()-t,'batch',batch)
np.save('/work/seed_progress.npy',np.array([min(start+batch,100000000),batch]))
if found: np.save('/work/recovered_seed.npy',np.array(found))
