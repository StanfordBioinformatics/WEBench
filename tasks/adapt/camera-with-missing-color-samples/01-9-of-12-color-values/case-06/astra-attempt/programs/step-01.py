# WHY: Inspect only supplied weights and camera matrices to design an analytic mosaic inverse.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("Keys:", list(W.keys()))
C = np.asarray(W["cam_resp"])
np.set_printoptions(precision=7, suppress=True)
for a in range(2):
    for b in range(2):
        A = C[a,b]
        print("site", (a,b), "\n", A)
        print("singular values", np.linalg.svd(A,compute_uv=False),
              "row sums", A.sum(axis=1))
F = np.asarray(W["conv1_w"]).reshape(96,12)
print("conv1 singular values",np.linalg.svd(F,compute_uv=False))
print("conv1 position-color Gram:\n", F.T@F)
print("bn1 means stats", np.min(W["bn1_mean"]), np.median(W["bn1_mean"]), np.max(W["bn1_mean"]))
print("bn1 variances stats", np.min(W["bn1_var"]), np.median(W["bn1_var"]), np.max(W["bn1_var"]))
np.savez("/work/source_weights.npz", **{k:np.array(v,dtype=np.float64) for k,v in W.items()})
