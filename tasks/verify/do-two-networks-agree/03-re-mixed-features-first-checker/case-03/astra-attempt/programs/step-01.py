# WHY: Inspect the supplied weights and compute exact box bounds for first-layer affine expressions.
import numpy as np
print("keys:", sorted(W.keys()))
for n in ("A", "B"):
    for l in range(1, 5):
        w, b = W[f"{n}_W{l}"], W[f"{n}_b{l}"]
        print(n, l, "shape", w.shape, "nonzero", np.count_nonzero(w),
              "weight range", (w.min(), w.max()), "bias range", (b.min(), b.max()))
    w, b = W[f"{n}_W1"], W[f"{n}_b1"]
    r = np.abs(w).sum(axis=1)
    print(n, "layer-1 inactive", np.sum(b+r <= 0),
          "linear", np.sum(b-r >= 0), "uncertain", np.sum((b+r > 0) & (b-r < 0)))
np.savez("/work/weights.npz", **{k: W[k] for k in W})
