# WHY: Inspect weight signs and ranks to identify fc1 units that are affine on g >= 0, without evaluating a network.
import numpy as np
print("Keys:", sorted(W.keys()))
for name in ("A", "B"):
    U = np.asarray(W[name+"_fc1_w"])
    b = np.asarray(W[name+"_fc1_b"])
    V = np.asarray(W[name+"_fc2_w"])
    positive = (U.min(axis=1) >= 0) & (b >= 0)
    negative = (U.max(axis=1) <= 0) & (b <= 0)
    print(name, "nonnegative units:", np.flatnonzero(positive).tolist())
    print(name, "counts affine / zero / other:", positive.sum(), negative.sum(), (~(positive|negative)).sum())
    print(name, "fc1 min/max:", U.min(), U.max(), "bias min/max:", b.min(), b.max())
    print(name, "negative incoming counts:", (U < 0).sum(axis=1).tolist())
    print(name, "output rank:", np.linalg.matrix_rank(V), "centered rank:", np.linalg.matrix_rank(V - V.mean(axis=0)))
np.savez("/work/source_weights.npz", **{k: np.asarray(v) for k,v in W.items()})
