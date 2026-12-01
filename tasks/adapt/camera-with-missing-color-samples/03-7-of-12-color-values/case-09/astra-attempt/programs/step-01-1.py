# WHY: Inspect supplied weights and camera equations only; no network is run.
import numpy as np
from pathlib import Path

print("Available arrays:", list(W.keys()))
C = np.asarray(W["cam_resp"])
np.set_printoptions(precision=6, suppress=True)
print("Camera responses:\n", C)
for a in range(2):
    for b in range(2):
        M = C[a,b]
        print("site", (a,b), "rank", np.linalg.matrix_rank(M),
              "singular values", np.linalg.svd(M, compute_uv=False),
              "row sums", M.sum(axis=1))
K = np.asarray(W["conv1_w"]).reshape(96,12)
print("conv1 singular values:", np.linalg.svd(K, compute_uv=False))
print("bn1 mean range:", np.min(W["bn1_mean"]), np.max(W["bn1_mean"]))
print("bn1 variance range:", np.min(W["bn1_var"]), np.max(W["bn1_var"]))
np.savez("/work/source_weights.npz", **{k: np.array(v) for k,v in W.items()})
