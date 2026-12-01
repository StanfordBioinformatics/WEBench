# WHY: Inspect supplied weights and camera ranks to design an analytic first-layer correction.
import os
import numpy as np
print("W type:", type(W))
print("Keys:", list(W.keys()))
C=np.asarray(W["cam_resp"])
print("Camera responses:\n", C)
for a in range(2):
    for b in range(2):
        print("site",a,b,"rank",np.linalg.matrix_rank(C[a,b]),
              "singular values",np.linalg.svd(C[a,b],compute_uv=False))
print("Stacked response singular values:", np.linalg.svd(C.reshape(12,3),compute_uv=False))
for key in ("conv1_w","bn1_g","bn1_b","bn1_mean","bn1_var"):
    x=np.asarray(W[key])
    print(key, x.shape, "min max mean std",x.min(),x.max(),x.mean(),x.std())
os.makedirs("/work",exist_ok=True)
np.savez("/work/source_weights.npz",**{k:np.asarray(v) for k,v in W.items()})
