# WHY: Inspect only weight tensors and sign patterns to identify exact head simplifications.
import numpy as np
from pathlib import Path
print("W type:", type(W))
print("keys:", list(W.keys()))
for name in ("A", "B"):
    U = np.asarray(W[name+"_fc1_w"])
    b = np.asarray(W[name+"_fc1_b"])
    V = np.asarray(W[name+"_fc2_w"])
    pos = (U >= 0).all(axis=1) & (b >= 0)
    neg = (U <= 0).all(axis=1) & (b <= 0)
    other = ~(pos | neg)
    print(name, "always linear:", pos.sum(), "always inactive:", neg.sum(), "other:", other.sum())
    print("other indices:", np.flatnonzero(other))
    print("fc1 weight range:", U.min(), U.max(), "bias range:", b.min(), b.max())
    print("other weight norms:", np.linalg.norm(U[other], axis=1))
    print("other centered-output norms:", np.linalg.norm(V[:,other]-V[:,other].mean(axis=0), axis=0))
Path("/work").mkdir(exist_ok=True)
np.savez("/work/source_weights.npz", **{k:np.asarray(W[k]) for k in W.keys()})
