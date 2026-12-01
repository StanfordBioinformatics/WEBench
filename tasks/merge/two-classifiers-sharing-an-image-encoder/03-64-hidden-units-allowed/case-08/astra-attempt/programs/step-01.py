# WHY: Inspect source weight shapes and sign constraints; no network is evaluated.
import numpy as np
import os
print("W type:", type(W))
print("keys:", sorted(W.keys()))
for name in ("A", "B"):
    U = np.asarray(W[name+"_fc1_w"])
    b = np.asarray(W[name+"_fc1_b"])
    V = np.asarray(W[name+"_fc2_w"])
    positive = (U.min(axis=1) >= 0) & (b >= 0)
    negative = (U.max(axis=1) <= 0) & (b <= 0)
    print(name, "nonnegative units:", np.flatnonzero(positive).tolist())
    print(name, "counts positive, negative, remaining:", positive.sum(), negative.sum(), (~(positive|negative)).sum())
    print(name, "negative entry counts:", np.sum(U < 0, axis=1).tolist())
    print(name, "bias range:", b.min(), b.max(), "fc2 range:", V.min(), V.max())
os.makedirs("/work", exist_ok=True)
