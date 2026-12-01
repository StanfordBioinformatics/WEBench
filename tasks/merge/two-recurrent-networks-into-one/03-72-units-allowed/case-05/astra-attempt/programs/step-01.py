# WHY: Inspect source weight structure, sparsity, and scales using weights only.
import numpy as np
print(type(W))
print(list(W.keys()))
for key in W:
    a = np.asarray(W[key])
    print(key, a.shape, "range", (float(a.min()), float(a.max())),
          "norm", float(np.linalg.norm(a)), "zero_frac", float(np.mean(a == 0)))
for s in ("A", "B"):
    for name in ("W_ih", "W_hh", "V"):
        a = np.asarray(W[s+"_"+name])
        sv = np.linalg.svd(a, compute_uv=False)
        print(s, name, "singular values", np.round(sv, 6))
np.savez("/work/sources.npz", **{k: np.asarray(W[k]) for k in W})
