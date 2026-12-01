# WHY: Inspect source weight structure, scales, and ranks to identify weight-only merge opportunities.
import numpy as np
print(type(W), list(W.keys()))
for name in W:
    a = np.asarray(W[name])
    print(name, a.shape, "min/max", (a.min(), a.max()), "norm", np.linalg.norm(a),
          "zeros", np.count_nonzero(a == 0))
    if a.ndim == 2:
        s = np.linalg.svd(a, compute_uv=False)
        print("  singular values:", np.round(s, 6))
np.savez("/work/sources.npz", **{k: np.asarray(v) for k,v in W.items()})
