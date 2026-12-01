# WHY: Inspect weight structure and dyadic precision to plan exact symbolic algebra.
import numpy as np
print(type(W))
print(sorted(W.keys()))
for n in ("A", "B"):
    for l in range(1, 5):
        m = np.asarray(W[f"{n}_W{l}"])
        b = np.asarray(W[f"{n}_b{l}"])
        vals = np.concatenate((m.ravel(), b.ravel()))
        denpowers = [float(v).as_integer_ratio()[1].bit_length()-1 for v in np.unique(vals)]
        print(n, l, "shape", m.shape, "nonzero", np.count_nonzero(m),
              "range", (float(vals.min()), float(vals.max())),
              "dyadic denominator max", max(denpowers),
              "zero rows", np.sum(np.all(m == 0, axis=1)))
np.savez("/work/weights_copy.npz", **{k: np.asarray(v) for k,v in W.items()})
