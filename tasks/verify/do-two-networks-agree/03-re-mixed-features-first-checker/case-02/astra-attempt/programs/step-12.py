# WHY: Package the remaining precomputed LP witnesses in the fixed, weight-derived order for permitted EXECUTE comparisons.
import numpy as np
from pathlib import Path
D=np.load("/work/gate_gap_optima.npz")
xs=D["x"][D["order"]]
for k,start in enumerate(range(0,len(xs),8),1):
    batch=xs[start:start+8]
    assert np.all(batch>=-1) and np.all(batch<=1)
    np.save(f"/work/gap_batch_{k}.npy",batch)
print("Prepared",int(np.ceil(len(xs)/8)),"batches of precomputed exact gate-gap LP witnesses.")
# Also keep a valid provisional result file, to be replaced once a qualifying witness is confirmed.
ans={"verdict":np.array([0.]),"x":xs[0].copy()}
for n in ("a","b"):
    ans[n+"_kind"]=np.zeros((3,256),dtype=np.float64)
    ans[n+"_group"]=np.zeros((3,256),dtype=np.float64)
    ans[n+"_scale"]=np.ones((3,256),dtype=np.float64)
np.savez("/work/provisional_answer.npz",**ans)
