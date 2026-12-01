# WHY: Finish the independent 32-bit initialization check; the provisional submission is already saved and format-checked.
import multiprocessing as mp,time,sys
from pathlib import Path
sys.path.insert(0,"/work")
from seed_row1 import scan
start=int(Path("/work/seed_row1_next.txt").read_text()); end=2**32; t=time.time()
if not Path("/work/recovered_initialization.npz").exists():
    ranges=[(i,min(i+25000000,end)) for i in range(start,end,25000000)]
    with mp.get_context("fork").Pool(2) as pool:
        for lo,hi,hh in pool.imap_unordered(scan,ranges):
            if hh: print("fingerprint candidates",hh,flush=True)
Path("/work/seed_row1_next.txt").write_text(str(end))
print("row-1 search complete; seconds",time.time()-t)
if Path("/work/recovered_initialization.npz").exists():
    import numpy as np
    R=np.load("/work/recovered_initialization.npz")
    print("validated seed",R["seed"],"row residuals",R["residual"])
else: print("no validated initialization; neither assumed corner fingerprint established provenance")
