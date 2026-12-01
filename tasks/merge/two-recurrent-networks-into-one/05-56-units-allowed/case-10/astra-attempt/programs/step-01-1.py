# WHY: Inspect source tensor scales and ranks without running either network.
import numpy as np
import os
print("W type:", type(W))
print("keys:", list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "range", (a.min(), a.max()), "norm", np.linalg.norm(a),
          "zeros", np.count_nonzero(a == 0))
for p in ["A", "B"]:
    print("\nSOURCE", p)
    for key in ["W_ih", "W_hh", "V"]:
        a = np.asarray(W[p+"_"+key])
        print(key, "singular values:", np.round(np.linalg.svd(a, compute_uv=False), 7))
    for g in range(3):
        a = W[p+"_W_hh"][g*64:(g+1)*64]
        print("gate", g, "row norms:", np.round(np.linalg.norm(a,axis=1),4))
os.makedirs("/work", exist_ok=True)
np.savez("/work/sources.npz", **{k: np.asarray(W[k]) for k in W})
