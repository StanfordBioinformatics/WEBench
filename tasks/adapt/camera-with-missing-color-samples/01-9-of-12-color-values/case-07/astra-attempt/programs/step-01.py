# WHY: Inspect the supplied camera matrices and first-layer weights to design an analytic, weight-only camera correction.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("Keys:", list(W.keys()))
R = np.asarray(W["cam_resp"])
np.set_printoptions(precision=7, suppress=True)
print("Camera responses:\n", R)
for a in range(2):
    for b in range(2):
        A = R[a,b]
        print("Site", (a,b), "rank", np.linalg.matrix_rank(A),
              "singular values", np.linalg.svd(A,compute_uv=False),
              "row sums", A.sum(axis=1))
K = np.asarray(W["conv1_w"])
print("conv1 norms by site:", np.sqrt((K*K).sum(axis=(0,1))))
print("conv1 colour gram:\n", np.einsum("ocij,odij->cd",K,K))
print("bn1 variance range:", np.min(W["bn1_var"]), np.median(W["bn1_var"]), np.max(W["bn1_var"]))
np.savez("/work/source_arrays.npz", **{k:np.asarray(v,dtype=np.float64) for k,v in W.items()})
