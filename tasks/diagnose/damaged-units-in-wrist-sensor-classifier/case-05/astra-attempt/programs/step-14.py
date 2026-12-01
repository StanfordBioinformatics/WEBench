# WHY: Search initialization seeds using only parity constraints and exact matches from untouched weights.
import numpy as np,time
exec(open("/work/seedsearch.py").read())
def pipeline(lo,hi):
    first=[]
    for k in range(lo,hi,32768):
        first.append(filt(np.arange(k,min(k+32768,hi),dtype=np.uint32),0,4))
    x=np.concatenate(first)
    second=[filt(x[k:k+32768],4,8) for k in range(0,len(x),32768)]
    x=np.concatenate(second) if second else np.array([],dtype=np.uint32)
    x=filt(x,8,32)
    exact=[]
    for seed in x:
        z=np.random.RandomState(int(seed)).randint(0,2**32,size=4795,dtype=np.uint32)
        if np.array_equal(z[[4538,4630,4794]]&0xffffff,want):exact.append(int(seed))
    return x.tolist(),exact
t=time.time();false_hits=[];found=[]
for lo in range(0,2**31,2**22):
    h,e=pipeline(lo,lo+2**22);false_hits.extend(h)
    if e:
        found.extend(e);break
    if (lo+2**22)%(2**28)==0:
        print("completed through",lo+2**22,"seconds",time.time()-t,flush=True)
    if time.time()-t>1450:
        break
end=lo+2**22
print("searched through",end,"constraint hits",false_hits,"exact",found,"seconds",time.time()-t)
np.savez("/work/seed_search_progress.npz",end=end,hits=np.array(false_hits,dtype=np.uint32))
if found:np.save("/work/source_seed.npy",np.array(found[0],dtype=np.uint32))
open("/work/pipeline.py","w").write(
    open("/work/seedsearch.py").read()+"\n"+'''
def pipeline(lo,hi):
    first=[filt(np.arange(k,min(k+32768,hi),dtype=np.uint32),0,4) for k in range(lo,hi,32768)]
    x=np.concatenate(first)
    second=[filt(x[k:k+32768],4,8) for k in range(0,len(x),32768)]
    x=np.concatenate(second) if second else np.array([],dtype=np.uint32)
    x=filt(x,8,32)
    exact=[]
    for seed in x:
        z=np.random.RandomState(int(seed)).randint(0,2**32,size=4795,dtype=np.uint32)
        if np.array_equal(z[[4538,4630,4794]]&0xffffff,want):exact.append(int(seed))
    return x.tolist(),exact
''')
