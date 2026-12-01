# WHY: Inspect supplied camera matrices and weight statistics to choose an analytic, weight-only adaptation.
import numpy as np
from pathlib import Path

print("Arrays:", list(W.keys()))
C = np.asarray(W["cam_resp"])
np.set_printoptions(precision=7, suppress=True, linewidth=140)
print("Camera response:\n", C)
for a in range(2):
    for b in range(2):
        M = C[a,b]
        print("Site", (a,b), "rank", np.linalg.matrix_rank(M),
              "singular values", np.linalg.svd(M,compute_uv=False),
              "row sums", M.sum(axis=1))
print("Joint singular values:", np.linalg.svd(C.reshape(12,3),compute_uv=False))
for k in range(1,7):
    cw = W[f"conv{k}_w"]
    print(f"conv{k}: range", (cw.min(),cw.max()), "rms", np.sqrt(np.mean(cw**2)))
print("bn1 mean range:", W["bn1_mean"].min(), W["bn1_mean"].max())
print("bn1 var range:", W["bn1_var"].min(), W["bn1_var"].max())
np.savez("/work/source_arrays.npz", **{k:np.array(v) for k,v in W.items()})
