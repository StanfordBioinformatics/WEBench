# WHY: Inspect the supplied camera and weight statistics; no network is evaluated.
import numpy as np
print("arrays", list(W.keys()))
C = np.asarray(W["cam_resp"])
np.set_printoptions(precision=7, suppress=True, linewidth=150)
print("camera responses:\n", C)
for a in range(2):
    for b in range(2):
        R = C[a,b]
        print("site",a,b,"row sums", R.sum(1), "singular values",np.linalg.svd(R,compute_uv=False))
K = np.asarray(W["conv1_w"])
print("conv1 min/max",K.min(),K.max())
for key in ["bn1_g","bn1_b","bn1_mean","bn1_var"]:
    x=np.asarray(W[key])
    print(key, "min/mean/max/std", x.min(),x.mean(),x.max(),x.std())
print("conv1 spatial/color energy", (K*K).sum(0))
np.savez("/work/source_arrays.npz", **{k:np.asarray(v) for k,v in W.items()})
