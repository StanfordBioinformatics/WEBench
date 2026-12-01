# WHY: Inspect weight signs and ranks to plan a weight-only head compression.
import numpy as np
import os
print("W type:", type(W))
print("Keys:", list(W.keys()))
for s in ("A", "B"):
    U = np.asarray(W[s+"_fc1_w"])
    b = np.asarray(W[s+"_fc1_b"])
    V = np.asarray(W[s+"_fc2_w"])
    pos = (U.min(axis=1) >= 0) & (b >= 0)
    neg = (U.max(axis=1) <= 0) & (b <= 0)
    zero_out = (np.max(np.abs(V), axis=0) == 0)
    print(s, "always active", int(pos.sum()), "always inactive", int(neg.sum()),
          "zero outgoing", int(zero_out.sum()), "other", int((~(pos|neg|zero_out)).sum()))
    print("nonlinear indices", np.where(~(pos|neg|zero_out))[0])
    print("fc1 norms", np.quantile(np.linalg.norm(U, axis=1), [0,.1,.5,.9,1]))
    print("fc2 norms", np.quantile(np.linalg.norm(V-V.mean(axis=0), axis=0), [0,.1,.5,.9,1]))
    print("bias range", b.min(), b.max())
os.makedirs("/work", exist_ok=True)
np.savez("/work/source_weights.npz", **{k: np.asarray(W[k]) for k in W.keys()})
