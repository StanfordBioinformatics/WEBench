# WHY: Inspect the supplied weights and their algebraic structure; no network is run.
import numpy as np
print(type(W), list(W.keys()))
for name in W:
    a = np.asarray(W[name])
    print(name, a.shape, "range", (a.min(), a.max()), "norm", np.linalg.norm(a),
          "zeros", np.mean(a == 0))
np.savez("/work/sources.npz", **{k: np.asarray(W[k]) for k in W})
for p in ["A", "B"]:
    print("\nSOURCE", p)
    for k in ["W_ih","W_hh","V"]:
        a=np.asarray(W[p+"_"+k])
        print(k, "singular values", np.round(np.linalg.svd(a, compute_uv=False), 5))
    for k in ["W_ih","W_hh","b_ih","b_hh"]:
        a=np.asarray(W[p+"_"+k]).reshape(3,64,-1)
        print(k, "gate norms", np.linalg.norm(a, axis=(1,2)))
