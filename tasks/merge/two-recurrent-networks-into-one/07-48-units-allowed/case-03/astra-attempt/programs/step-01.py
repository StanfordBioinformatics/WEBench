# WHY: Inspect source tensor structure, ranks, and magnitudes using weights only.
import numpy as np
print(type(W))
print(list(W.keys()))
for name in sorted(W.keys()):
    a = np.asarray(W[name])
    print(name, a.shape, "range", (a.min(), a.max()), "norm", np.linalg.norm(a),
          "zeros", np.count_nonzero(a == 0))
    if a.ndim == 2:
        s = np.linalg.svd(a, compute_uv=False)
        print("  sv:", np.round(s, 7))
np.savez("/work/sources.npz", **{k: np.asarray(W[k]) for k in W.keys()})
