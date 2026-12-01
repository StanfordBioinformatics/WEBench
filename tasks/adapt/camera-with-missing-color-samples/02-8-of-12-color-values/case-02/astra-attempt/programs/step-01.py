# WHY: Inspect supplied weights and camera ranks to design a weight-only adaptation.
import numpy as np
import os
print("arrays", sorted(W.keys()))
R = np.asarray(W["cam_resp"])
np.set_printoptions(precision=7, suppress=True, linewidth=150)
print("camera responses:\n", R)
for a in range(2):
    for b in range(2):
        print("site", a, b, "singular values", np.linalg.svd(R[a,b], compute_uv=False),
              "row sums", R[a,b].sum(axis=1))
A = np.asarray(W["conv1_w"]).reshape(96,12)
print("conv1 singular values", np.linalg.svd(A, compute_uv=False))
for name in ["conv1_w","bn1_g","bn1_b","bn1_mean","bn1_var"]:
    x = W[name]
    print(name, "range", x.min(), x.max(), "norm", np.linalg.norm(x))
os.makedirs("/work", exist_ok=True)
np.savez("/work/source.npz", **{k: np.array(v,dtype=np.float64) for k,v in W.items() if k != "cam_resp"})
np.save("/work/cam_resp.npy", R)
