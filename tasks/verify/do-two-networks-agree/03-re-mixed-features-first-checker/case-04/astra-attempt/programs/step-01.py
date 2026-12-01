# WHY: Inspect only the supplied weights and their algebraic structure; no network evaluation.
import numpy as np
print(type(W))
print(list(W.keys()))
for n in ("A", "B"):
    for l in range(1, 5):
        w, b = W[f"{n}_W{l}"], W[f"{n}_b{l}"]
        print(n, l, "shape", w.shape, "nonzero", np.count_nonzero(w),
              "weight range", (w.min(), w.max()), "bias range", (b.min(), b.max()))
        if l == 1:
            radius = np.abs(w).sum(axis=1)
            print("box-stable inactive/active/unstable:",
                  np.sum(b + radius <= 0), np.sum(b - radius >= 0),
                  np.sum((b + radius > 0) & (b - radius < 0)))
