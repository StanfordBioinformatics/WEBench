# WHY: Inspect source weights for exactly linear or inactive ReLU units; no network is run.
import numpy as np
print("Available arrays:", list(W.keys()))
for name in ("A", "B"):
    U = W[name+"_fc1_w"]
    b = W[name+"_fc1_b"]
    V = W[name+"_fc2_w"]
    positive = np.all(U >= 0, axis=1) & (b >= 0)
    inactive = np.all(U <= 0, axis=1) & (b <= 0)
    print(name, "nonnegative:", int(positive.sum()),
          "inactive:", int(inactive.sum()), "remaining:", int((~(positive|inactive)).sum()))
    print("incoming range", U.min(), U.max(), "bias range", b.min(), b.max())
    print("output column norms", np.round(np.linalg.norm(V-V.mean(axis=0), axis=0), 4))
np.savez("/work/source_weights.npz", **{k: np.asarray(v) for k,v in W.items()})
