# WHY: Inspect supplied weights and whole-box first-layer bounds; no network inputs are evaluated.
import numpy as np
print(type(W))
for name in sorted(W):
    a = W[name]
    print(name, a.shape, "nonzero", np.count_nonzero(a),
          "min/max", float(np.min(a)), float(np.max(a)))
for n in ("A", "B"):
    w, b = W[n+"_W1"], W[n+"_b1"]
    r = np.abs(w).sum(axis=1)
    print(n, "layer-1 inactive/active/unstable",
          np.sum(b+r <= 0), np.sum(b-r >= 0), np.sum((b+r > 0) & (b-r < 0)))
np.savez("/work/weights.npz", **{k: W[k] for k in W})
