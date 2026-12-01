# WHY: Inspect supplied weights and camera ranks to design an analytic, weight-only adaptation.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
R = np.asarray(W["cam_resp"])
print("cam_resp:\n", R)
for a in range(2):
    for b in range(2):
        print("site", a, b, "rank", np.linalg.matrix_rank(R[a,b]), 
              "singular values", np.linalg.svd(R[a,b], compute_uv=False),
              "row sums", R[a,b].sum(axis=1))
print("stack singular values", np.linalg.svd(R.reshape(-1,3),compute_uv=False))
for key in ["conv1_w","bn1_g","bn1_b","bn1_mean","bn1_var"]:
    x = np.asarray(W[key])
    print(key,x.shape,"range",x.min(),x.max(),"mean",x.mean(),"std",x.std())
print("work files", [p.name for p in Path("/work").iterdir()])
np.savez("/work/source_weights.npz", **{k:np.asarray(v,dtype=np.float64) for k,v in W.items()})
