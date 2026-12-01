# WHY: Inspect weight structure and first-layer bounds over the entire box.
import numpy as np
print(type(W), list(W.keys()))
for name in sorted(W):
    a = W[name]
    print(name, a.shape, "nonzero", np.count_nonzero(a),
          "range", (float(a.min()), float(a.max())))
for n in ("A", "B"):
    w, b = W[n+"_W1"], W[n+"_b1"]
    r = np.abs(w).sum(axis=1)
    lo, hi = b-r, b+r
    print(n, "layer1 inactive", np.sum(hi <= 0), "active", np.sum(lo >= 0),
          "unstable", np.sum((lo < 0) & (hi > 0)))
