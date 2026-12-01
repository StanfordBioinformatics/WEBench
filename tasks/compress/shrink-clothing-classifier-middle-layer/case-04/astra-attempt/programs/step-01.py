# WHY: Inspect the supplied weights and their spectra without evaluating any input.
import numpy as np
from pathlib import Path

print(type(W))
for k in ("W1", "b1", "W2", "b2", "W3", "b3"):
    v = np.asarray(W[k])
    print(k, v.shape, v.dtype, "range", (v.min(), v.max()),
          "norm", np.linalg.norm(v))
np.savez("/work/source_weights.npz", **{k: np.asarray(W[k], dtype=np.float64)
                                      for k in ("W1","b1","W2","b2","W3","b3")})
for k in ("W1", "W2", "W3"):
    s = np.linalg.svd(W[k], compute_uv=False)
    print(k, "singular values:", np.round(s[:40], 5))
    print(k, "energy fractions:", [(r, float(np.sum(s[:r]**2)/np.sum(s**2)))
                                   for r in (3,6,9,12) if r <= len(s)])
print("b1", np.round(W["b1"], 4))
print("b2", np.round(W["b2"], 4))
print("b3", np.round(W["b3"], 4))
