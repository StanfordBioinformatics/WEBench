# WHY: Inspect only weights to identify globally linear and inactive ReLU units on g >= 0.
import numpy as np
print(type(W))
print(list(W.keys()))
for name in ("A", "B"):
    U = np.asarray(W[name+"_fc1_w"])
    b = np.asarray(W[name+"_fc1_b"])
    V = np.asarray(W[name+"_fc2_w"])
    positive = (U.min(axis=1) >= 0) & (b >= 0)
    dead = (U.max(axis=1) <= 0) & (b <= 0)
    other = ~(positive | dead)
    print(name, "linear", int(positive.sum()), "dead", int(dead.sum()), "other", int(other.sum()))
    print("nonlinear indices", np.flatnonzero(other).tolist())
    print("negative counts per unit", (U < 0).sum(axis=1).tolist())
    print("bias range", b.min(), b.max(), "weight range", U.min(), U.max())
    print("centered fc2 column norms", np.linalg.norm(V-V.mean(axis=0),axis=0))
np.savez("/work/source_weights.npz", **{k: np.asarray(v) for k,v in W.items()})
