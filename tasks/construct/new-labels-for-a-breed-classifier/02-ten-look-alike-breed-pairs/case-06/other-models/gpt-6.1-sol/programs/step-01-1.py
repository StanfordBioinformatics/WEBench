# WHY: Inspect only supplied weight tensors and the geometry of the paired output rows; no network is run.
import numpy as np
from pathlib import Path

print("W type:", type(W))
print("keys:", list(W.keys()))
for name in ["fc1_w", "fc1_b", "fc2_w", "fc2_b", "attn_q"]:
    a = np.asarray(W[name])
    print(name, a.shape, a.dtype, "min/max", (a.min(), a.max()),
          "mean/std", (a.mean(), a.std()), "norm", np.linalg.norm(a))
pairs = np.array([[10,11],[5,6],[14,19],[15,17],[3,4],
                  [0,1],[16,18],[8,9],[12,13],[2,7]])
V = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
Vc = V - V.mean(axis=0)
cos = (Vc @ Vc.T) / np.outer(np.linalg.norm(Vc,axis=1),np.linalg.norm(Vc,axis=1))
print("fc2 biases:", b)
print("centered row norms:", np.linalg.norm(Vc,axis=1))
print("pair centered cosines:", cos[pairs[:,0],pairs[:,1]])
print("centered cosines:\n", np.round(cos,2))
print("fc1 singular values:", np.linalg.svd(W["fc1_w"],compute_uv=False))
print("fc2 singular values:", np.linalg.svd(Vc,compute_uv=False))
# Save the supplied weights locally for subsequent weight-only analysis.
np.savez("/work/supplied_weights.npz", **{k:np.asarray(W[k]) for k in W})
np.save("/work/pairs.npy",pairs)
