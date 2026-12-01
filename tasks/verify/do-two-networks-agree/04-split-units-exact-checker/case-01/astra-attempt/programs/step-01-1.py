# WHY: Inspect supplied weight structure and dyadic precision for exact symbolic verification.
import numpy as np
import os
print("W type:", type(W))
print("Keys:", list(W.keys()))
for n in ["A", "B"]:
    for l in range(1, 5):
        for t in ["W", "b"]:
            k = f"{n}_{t}{l}"
            a = np.asarray(W[k])
            vals = np.unique(a)
            den_exps = [float(v).as_integer_ratio()[1].bit_length()-1 for v in vals]
            print(k, a.shape, "nonzero", np.count_nonzero(a), "range", (a.min(), a.max()),
                  "unique", len(vals), "max denominator exponent", max(den_exps))
print("Work files:", os.listdir("/work"))
np.savez("/work/original_weights.npz", **{k: np.asarray(W[k]) for k in W.keys()})
