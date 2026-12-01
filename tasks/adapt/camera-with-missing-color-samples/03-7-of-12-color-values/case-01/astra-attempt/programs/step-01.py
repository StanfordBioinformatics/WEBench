# WHY: Inspect only supplied weights and camera response matrices to design an analytic camera correction.
import numpy as np
from pathlib import Path
print("Keys:", list(W.keys()))
R=np.asarray(W["cam_resp"])
print("cam_resp =", R)
for a in range(2):
    for b in range(2):
        u,s,v=np.linalg.svd(R[a,b])
        print("site",a,b,"singular values",s,"row sums",R[a,b].sum(axis=1))
K=np.asarray(W["conv1_w"]).reshape(96,12)
print("conv1 singular values:",np.linalg.svd(K,compute_uv=False))
for name in ["bn1_g","bn1_b","bn1_mean","bn1_var"]:
    w=np.asarray(W[name])
    print(name,"min/max/mean",w.min(),w.max(),w.mean())
np.savez("/work/source_arrays.npz",**{k:np.asarray(v) for k,v in W.items()})
