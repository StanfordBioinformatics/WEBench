# WHY: Preserve a valid fallback and benchmark only the initialization-search arithmetic.
import numpy as np, runpy, time
scan=runpy.run_path("/work/seed_scan_numpy.py")["scan"]
s=np.zeros(14,dtype=np.float64)
s[[0,3,6,13]]=1.0
np.savez("/work/answer.npz",s=s)
print("Provisional fallback indices:",np.flatnonzero(s))
for batch in (2048,4096,8192,16384,32768):
    start=time.time()
    hits=scan(30_000_000,32_000_000,np.asarray(W["conv1_w"])[0],batch=batch)
    print("batch",batch,"seconds",round(time.time()-start,3),"hits",hits)
