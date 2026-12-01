# WHY: Search the independent row-1 initialization fingerprint, checking all-row weight agreement for every hit.
import multiprocessing as mp,time,sys
from pathlib import Path
sys.path.insert(0,"/work")
from seed_row1 import scan
end=1000000000; t=time.time()
ranges=[(i,min(i+25000000,end)) for i in range(0,end,25000000)]
with mp.get_context("fork").Pool(2) as pool:
    for lo,hi,hh in pool.imap_unordered(scan,ranges):
        if hh: print("fingerprint candidates",hh,flush=True)
Path("/work/seed_row1_next.txt").write_text(str(end))
print("row-1 search through",end,"seconds",time.time()-t)
if Path("/work/recovered_initialization.npz").exists():
    import numpy as np
    R=np.load("/work/recovered_initialization.npz")
    print("validated seed",R["seed"],"row residuals",R["residual"])
else: print("no validated seed yet")
