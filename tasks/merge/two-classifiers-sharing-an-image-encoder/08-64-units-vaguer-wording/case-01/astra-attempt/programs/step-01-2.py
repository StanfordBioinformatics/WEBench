# WHY: Inspect supplied weights for sign constraints, ranks, and unit redundancy; no network execution.
import numpy as np
from pathlib import Path
print("W type:", type(W))
print("keys:", list(W.keys()))
for head in ["A", "B"]:
    w = np.asarray(W[head+"_fc1_w"])
    b = np.asarray(W[head+"_fc1_b"])
    v = np.asarray(W[head+"_fc2_w"])
    print("\nHEAD", head)
    print("fc1 norm quantiles", np.quantile(np.linalg.norm(w,axis=1), [0,.1,.25,.5,.75,.9,1]))
    print("fc1 bias quantiles", np.quantile(b, [0,.1,.25,.5,.75,.9,1]))
    print("negative entries per fc1 row:", np.sum(w<0,axis=1))
    print("nonnegative affine rows", np.flatnonzero((w.min(axis=1)>=0)&(b>=0)))
    print("nonpositive affine rows", np.flatnonzero((w.max(axis=1)<=0)&(b<=0)))
    print("fc1 singular values", np.linalg.svd(np.c_[w,b],compute_uv=False))
    print("fc2 column norm quantiles", np.quantile(np.linalg.norm(v,axis=0), [0,.1,.25,.5,.75,.9,1]))
Path("/work").mkdir(exist_ok=True)
np.savez("/work/source_weights.npz", **{k:np.asarray(v) for k,v in W.items()})
