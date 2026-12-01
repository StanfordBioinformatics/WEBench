# WHY: Inspect supplied weight arrays and their spectra; no network is run.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, a.dtype, "norm", np.linalg.norm(a),
          "min/max", a.min(), a.max())
np.savez('/work/source_weights.npz', **{k: np.asarray(W[k], dtype=np.float64) for k in W})
for k in ['W1','W2','W3']:
    s=np.linalg.svd(W[k], compute_uv=False)
    print(k, "singular values:", s[:24])
    print("rank8 energy", np.sum(s[:8]**2)/np.sum(s**2))
print("work files:", [p.name for p in Path('/work').iterdir()])
