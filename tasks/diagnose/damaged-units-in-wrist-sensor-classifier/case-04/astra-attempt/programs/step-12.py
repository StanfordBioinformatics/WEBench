# WHY: Continue exhaustive weight-fingerprint seed recovery; only RNG outputs and supplied parameters are compared.
import numpy as np,time,sys
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,'/work')
from mtfinger import fingerprint
S=np.load('/work/source.npz')
q=np.round((S['W2'][107]*np.sqrt(12)/2+.5)*2**24).astype(np.int64)
lookup=np.zeros(2**24,dtype=np.uint8)
for x in q:lookup[x-1:x+2]=1
batch=100000
def search_chunk(bounds):
    lo,hi=bounds; out=[]; raw=0
    for start in range(lo,hi,batch):
        z=fingerprint(np.arange(start,min(start+batch,hi),dtype=np.uint32))&np.uint32(0xffffff)
        hits=np.flatnonzero(lookup[z]);raw+=len(hits)
        for h in hits:
            seed=int(start+h)
            full=np.random.RandomState(seed).randint(0,2**32,size=2460,dtype=np.uint32)
            row=(full[2448:2460]&np.uint32(0xffffff)).astype(np.int64)
            if np.max(np.abs(np.sort(row)-np.sort(q)))<=1:out.append(seed)
    return out,raw
# Select parallelism solely by timing this exact arithmetic, not network behavior.
t=time.time()
search_chunk((100000000,104000000))
single=time.time()-t
t=time.time()
with ThreadPoolExecutor(max_workers=2) as pool:
    list(pool.map(search_chunk,[(104000000,106000000),(106000000,108000000)]))
double=time.time()-t
workers=2 if double<single else 1
print('timing 4M, single/two',single,double,'workers',workers,flush=True)
lo=100000000; found=[]; raw=0;t=time.time()
with ThreadPoolExecutor(max_workers=workers) as pool:
    while lo<2**32 and time.time()-t<2300:
        bounds=[]
        for i in range(workers):
            a=lo+i*5000000;b=min(a+5000000,2**32)
            if a<b:bounds.append((a,b))
        res=list(pool.map(search_chunk,bounds))
        for f,r in res:found+=f;raw+=r
        lo=bounds[-1][1]
        np.save('/work/seed_progress.npy',np.array([lo,batch]))
        if found:break
print('searched through',lo,'raw matches',raw,'verified',found,'seconds',time.time()-t)
if found:np.save('/work/recovered_seed.npy',np.array(found,dtype=np.int64))
