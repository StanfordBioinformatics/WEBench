# WHY: Inspect the supplied camera and weight statistics; no network is evaluated.
import numpy as np
from pathlib import Path

print("W type:", type(W))
print("keys:", list(W.keys()))
np.savez("/work/source_arrays.npz", **{k: np.asarray(v) for k, v in W.items()})
R = np.asarray(W["cam_resp"])
print("cam_resp:\n", R)
A = np.array([R[a,b].sum(axis=0) for a in range(2) for b in range(2)])
print("active response matrix:\n", A)
print("singular values:", np.linalg.svd(A, compute_uv=False))
print("row sums:", A.sum(axis=1))
K = W["conv1_w"]
print("conv1 range:", K.min(), K.max())
print("conv1 mean squared:", np.mean(K*K))
for i in range(1,7):
    print("BN", i, "g", np.percentile(W[f"bn{i}_g"],[0,25,50,75,100]),
          "mean", np.percentile(W[f"bn{i}_mean"],[0,25,50,75,100]),
          "var", np.percentile(W[f"bn{i}_var"],[0,25,50,75,100]))
print("files:", [p.name for p in Path("/work").iterdir()])
