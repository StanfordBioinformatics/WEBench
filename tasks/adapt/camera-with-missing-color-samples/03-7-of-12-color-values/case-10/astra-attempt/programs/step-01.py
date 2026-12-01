# WHY: Inspect the supplied camera and weight statistics to design an analytic input adaptation.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("W type:", type(W))
print("keys:", list(W.keys()))
C = np.array(W["cam_resp"])
print("camera responses:\n", C)
for a in range(2):
    for b in range(2):
        M = C[a,b]
        print("site", (a,b), "rank", np.linalg.matrix_rank(M), "singular values", np.linalg.svd(M, compute_uv=False))
F = np.array(W["conv1_w"]).reshape(96,12)
print("conv1 singular values:", np.linalg.svd(F, compute_uv=False))
print("conv1 RMS:", np.sqrt(np.mean(F**2)))
for k in range(1,7):
    print("BN", k, "mean range", np.min(W[f"bn{k}_mean"]), np.max(W[f"bn{k}_mean"]),
          "var quantiles", np.quantile(W[f"bn{k}_var"], [0,.25,.5,.75,1]))
np.savez("/work/source_arrays.npz", **{k: np.asarray(v,dtype=np.float64) for k,v in W.items()})
