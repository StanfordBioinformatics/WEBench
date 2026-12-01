# WHY: Inspect camera identifiability and weight statistics for a weight-only camera adaptation.
import numpy as np
print("Keys:", list(W.keys()))
R = np.asarray(W["cam_resp"])
print("Camera responses:\n", R)
for a in range(2):
    for b in range(2):
        print("Site", (a,b), "singular values", np.linalg.svd(R[a,b], compute_uv=False))
K = np.asarray(W["conv1_w"])
print("conv1 norm:", np.linalg.norm(K))
print("conv1 per-color norms:", np.sqrt((K*K).sum(axis=(0,2,3))))
print("bn1 variance range:", np.min(W["bn1_var"]), np.max(W["bn1_var"]))
np.savez("/work/source_arrays.npz", **{k:np.asarray(v,dtype=np.float64) for k,v in W.items()})
