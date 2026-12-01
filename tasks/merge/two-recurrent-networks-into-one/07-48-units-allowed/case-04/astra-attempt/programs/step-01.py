# WHY: Inspect source tensor statistics and matrix spectra without running either network.
import numpy as np
import os
print("W keys:", list(W.keys()))
for name in sorted(W):
    a = np.asarray(W[name])
    print(name, a.shape, "range", (a.min(), a.max()), "norm", np.linalg.norm(a),
          "zeros", np.mean(a == 0))
    if a.ndim == 2:
        s = np.linalg.svd(a, compute_uv=False)
        print("  singular values:", np.round(s, 6))
np.savez("/work/sources.npz", **{k: np.asarray(v) for k,v in W.items()})
print("Files:", os.listdir("/work"))
