# WHY: Inspect only source-weight shapes, magnitudes, sparsity, and ranks to identify compression structure.
import numpy as np, os
print("W type:", type(W))
print("keys:", list(W.keys()))
for name in W:
    a = np.asarray(W[name])
    print(name, a.shape, "range", (a.min(), a.max()), "norm", np.linalg.norm(a),
          "zeros", np.mean(a == 0))
os.makedirs("/work", exist_ok=True)
np.savez("/work/sources.npz", **{k: np.asarray(W[k]) for k in W})
for p in ["A","B"]:
    for k in ["W_ih","W_hh","V"]:
        a=np.asarray(W[p+"_"+k])
        print(p,k,"singular values", np.round(np.linalg.svd(a,compute_uv=False),6))
