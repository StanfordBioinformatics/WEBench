# WHY: Inspect weights for exact affine collapse and identify nonlinear units, without evaluating any network on inputs.
import numpy as np
from pathlib import Path
print("W type:", type(W))
print("keys:", list(W.keys()))
for name in ("A", "B"):
    U = np.asarray(W[name+"_fc1_w"])
    b = np.asarray(W[name+"_fc1_b"])
    V = np.asarray(W[name+"_fc2_w"])
    pos = np.all(U >= 0, axis=1) & (b >= 0)
    neg = np.all(U <= 0, axis=1) & (b <= 0)
    centered = V - V.mean(axis=0, keepdims=True)
    print(name, "always active:", np.flatnonzero(pos), "count", pos.sum())
    print(name, "always inactive:", np.flatnonzero(neg), "count", neg.sum())
    rest = np.flatnonzero(~(pos | neg))
    print(name, "nonlinear count:", len(rest))
    for i in rest:
        print(name, int(i), "neg_w", int(np.sum(U[i]<0)),
              "bias", float(b[i]), "in_norm", float(np.linalg.norm(U[i])),
              "out_contrast_norm", float(np.linalg.norm(centered[:,i])),
              "product", float(np.linalg.norm(U[i])*np.linalg.norm(centered[:,i])))
Path("/work").mkdir(exist_ok=True)
np.savez("/work/source_weights.npz", **{k: np.asarray(v) for k,v in W.items()})
