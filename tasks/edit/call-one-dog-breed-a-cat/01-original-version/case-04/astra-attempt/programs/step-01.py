# WHY: Inspect only supplied parameters and metadata to identify weight-space structure.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype, "min/max", float(a.min()), float(a.max()),
          "mean/std", float(a.mean()), float(a.std()), "norm", float(np.linalg.norm(a)))
print("edit_spec", W["edit_spec"])
print("cand_onehot", W["cand_onehot"])
for k in ["fc1_w", "fc2_w"]:
    a=np.asarray(W[k],dtype=np.float64)
    s=np.linalg.svd(a, compute_uv=False)
    print(k, "singular values", s)
for k in ["fc1_b", "fc2_b", "attn_q"]:
    print(k, np.asarray(W[k]))
np.savez("/work/source_weights.npz", **{k:np.asarray(W[k]) for k in W})
