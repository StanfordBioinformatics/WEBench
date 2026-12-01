# WHY: Inspect weights and whole-box first-layer bounds to guide an algebraic certificate.
import numpy as np
print(type(W))
print(list(W.keys()))
for n in ['A', 'B']:
    print("NETWORK", n)
    for l in range(1, 5):
        w, b = W[f'{n}_W{l}'], W[f'{n}_b{l}']
        print(l, w.shape, "nonzero", np.count_nonzero(w),
              "weight range", (w.min(), w.max()), "bias range", (b.min(), b.max()))
    w, b = W[f'{n}_W1'], W[f'{n}_b1']
    r = np.abs(w).sum(axis=1)
    print("L1 dead", np.sum(b+r <= 0), "linear", np.sum(b-r >= 0),
          "unstable", np.sum((b+r > 0) & (b-r < 0)))
np.savez('/work/weights.npz', **{k: np.asarray(v) for k, v in W.items()})
