# WHY: Inspect source weight structure, ranks, and unit norms without evaluating either network.
import numpy as np
from pathlib import Path
print("W keys:", list(W.keys()))
for p in ("A", "B"):
    print("\nSOURCE", p)
    for k in ("W_ih", "W_hh", "b_ih", "b_hh", "V", "c"):
        a = np.asarray(W[p+"_"+k])
        print(k, a.shape, "range", (a.min(),a.max()), "norm", np.linalg.norm(a),
              "zeros", np.sum(a==0))
        if a.ndim==2:
            s=np.linalg.svd(a,compute_uv=False)
            print("singular values:", np.round(s,5))
    wi=np.asarray(W[p+"_W_ih"]).reshape(3,64,8)
    wh=np.asarray(W[p+"_W_hh"]).reshape(3,64,64)
    v=np.asarray(W[p+"_V"])
    print("input unit norms",np.round(np.linalg.norm(wi,axis=(0,2)),4))
    print("rec incoming",np.round(np.linalg.norm(wh,axis=(0,2)),4))
    print("rec outgoing",np.round(np.linalg.norm(wh,axis=(0,1)),4))
    print("output columns",np.round(np.linalg.norm(v,axis=0),4))
np.savez("/work/sources.npz", **{k:np.asarray(v) for k,v in W.items()})
