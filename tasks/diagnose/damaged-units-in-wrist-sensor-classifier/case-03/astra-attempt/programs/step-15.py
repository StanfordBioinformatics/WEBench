# WHY: Recover the initialization seed through exact comparisons with untouched weights, using two CPU workers.
import numpy as np,time,sys,multiprocessing as mp
sys.path.insert(0,"/work")
D=np.load("/work/source.npz")
target=np.rint((D["W3"][:8,61]+.0625)*2**27).astype(np.uint32)
goal=int(round((D["W2"][61,0]+1/np.sqrt(12))/(2/np.sqrt(12))*2**24))
code=r'''
import numpy as np
from seed_fast import draw_fast
GOAL=GOAL_VALUE
TARGET=np.array(TARGET_VALUE,dtype=np.uint32)
def search_chunk(arg):
    lo,hi=arg; hits=[]; matches=[]
    for start in range(lo,hi,131072):
        seeds=np.arange(start,min(start+131072,hi),dtype=np.uint32)
        vals=draw_fast(seeds)&np.uint32(0xffffff)
        for seed in seeds[vals==GOAL]:
            seed=int(seed); hits.append(seed)
            r=np.random.RandomState(seed).randint(0,2**32,size=4554+7*256,dtype=np.uint32)
            if np.array_equal(r[4553+np.arange(8)*256]&np.uint32(0xffffff),TARGET):
                matches.append(seed)
    return lo,hi,hits,matches
'''
code=code.replace("GOAL_VALUE",repr(goal)).replace("TARGET_VALUE",repr(target.tolist()))
open("/work/seed_search_worker.py","w").write(code)
from seed_search_worker import search_chunk
t=time.time()
chunks=[(i,min(i+2**24,2**29)) for i in range(0,2**29,2**24)]
results=[]
with mp.get_context("fork").Pool(2) as pool:
    for result in pool.imap_unordered(search_chunk,chunks):
        results.append(result)
        if result[3]: print("EXACT MATCH",result,flush=True)
print("Checked seeds [0,2**29); seconds",time.time()-t)
print("Hits",[(r[0],r[2],r[3]) for r in sorted(results) if r[2]])
import json
json.dump(results,open("/work/seed_scan_0.json","w"))
