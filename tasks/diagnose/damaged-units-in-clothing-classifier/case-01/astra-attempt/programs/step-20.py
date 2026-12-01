# WHY: Continue the checkpointed initializer-fingerprint search; validate only against supplied weights.
import multiprocessing as mp,time,sys
from pathlib import Path
sys.path.insert(0,"/work")
from seed_full import scan
start=int(Path("/work/seed_search_next.txt").read_text()); end=1500000000
t=time.time(); hits=[]
if not Path("/work/recovered_initialization.npz").exists():
    ranges=[(i,min(i+25000000,end)) for i in range(start,end,25000000)]
    with mp.get_context("fork").Pool(2) as pool:
        for lo,hi,hh in pool.imap_unordered(scan,ranges):
            hits.extend(hh)
            if hh: print("fingerprint candidates",hh,flush=True)
Path("/work/seed_search_next.txt").write_text(str(end))
print("searched through",end,"seconds",time.time()-t,"candidate count",len(hits))
if Path("/work/recovered_initialization.npz").exists():
    import numpy as np
    R=np.load("/work/recovered_initialization.npz")
    print("validated seed",R["seed"],"row residuals",R["residual"])
else: print("no validated seed yet")
