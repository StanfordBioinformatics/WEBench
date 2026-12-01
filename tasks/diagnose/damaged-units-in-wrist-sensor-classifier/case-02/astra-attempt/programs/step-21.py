# WHY: Recover an initialization seed by exhaustive exact comparison with unchanged weights, using two local CPU threads.
import sys, numpy as np, time, concurrent.futures
sys.path.insert(0,'/work')
from mt_seed_kernel import build
target=np.load('/work/exact_seed_search.npz')['target']
fn,mem,template,code=build(int(target[0]))
# Additional arithmetic checks at high unsigned seeds.
for seed in [123456789,2147484425,4294967000]:
    q=int(np.random.RandomState(seed).randint(0,2**32,size=3193,dtype=np.uint32)[-1]&0xffffff)
    vf,vm,va,_=build(q);o=np.zeros(16,np.uint64)
    n=vf(seed//8*8,8,o.ctypes.data,va.ctypes.data)
    assert seed//8*8 in o[:n]
step=2**26
def scan(lo):
    arr=template.copy(); out=np.zeros(1024,dtype=np.uint64)
    n=fn(lo,step,out.ctypes.data,arr.ctypes.data)
    full=[]
    for batch in out[:n]:
        for seed in range(int(batch),int(batch)+8):
            r=np.random.RandomState(seed).randint(0,2**32,size=3204,dtype=np.uint32)
            if np.array_equal(r[3192:3204]&0xffffff,target):
                full.append(seed)
    return lo,out[:n].copy(),full
t=time.time(); hits=[]; partial=[]; completed=[]
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
    nextlo=0; pending={}
    for _ in range(2):
        pending[ex.submit(scan,nextlo)]=nextlo; nextlo+=step
    while pending:
        done,_=concurrent.futures.wait(pending,return_when=concurrent.futures.FIRST_COMPLETED)
        for fut in done:
            pending.pop(fut)
            lo,pp,ff=fut.result();completed.append(lo);partial.extend(map(int,pp));hits.extend(ff)
            if ff: print('EXACT SEED MATCH',ff,flush=True)
            if len(completed)%8==0:
                print('completed chunks',len(completed),'of 64','elapsed',round(time.time()-t,2),flush=True)
            if nextlo<2**32 and not hits:
                pending[ex.submit(scan,nextlo)]=nextlo;nextlo+=step
        if hits:
            for fut in pending: fut.cancel()
            break
print('finished seconds',time.time()-t,'exact seeds',hits,'fingerprint-only batches',len(partial))
np.savez('/work/full_seed_scan.npz',hits=np.array(hits,dtype=np.uint64),
         partial=np.array(partial,dtype=np.uint64),completed=np.array(completed,dtype=np.uint64))
