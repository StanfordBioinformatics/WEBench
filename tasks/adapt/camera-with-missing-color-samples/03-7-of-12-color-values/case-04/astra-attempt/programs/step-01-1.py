# WHY: Inspect supplied weights and camera matrices to design an analytic first-layer adaptation.
import numpy as np
print("Arrays:", list(W.keys()))
C = np.asarray(W["cam_resp"])
for a in range(2):
    for b in range(2):
        M = C[a, b]
        print("site", (a,b), "\n", M)
        print("singular values:", np.linalg.svd(M, compute_uv=False))
A = np.asarray(W["conv1_w"]).reshape(96, 12)
print("conv1 singular values:", np.linalg.svd(A, compute_uv=False))
for key in ["bn1_g", "bn1_b", "bn1_mean", "bn1_var"]:
    v = np.asarray(W[key])
    print(key, "min/median/max:", np.min(v), np.median(v), np.max(v))
np.savez("/work/source_arrays.npz", **{k: np.asarray(v) for k,v in W.items()})
