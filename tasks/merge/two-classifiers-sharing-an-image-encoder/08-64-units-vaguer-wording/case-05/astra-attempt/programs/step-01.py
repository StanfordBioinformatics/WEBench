# WHY: Inspect weight structure, signs, and ranks to identify exact head simplifications.
import numpy as np
from pathlib import Path
print("W type:", type(W))
print("keys:", list(W.keys()))
for name in ("A", "B"):
    U = np.asarray(W[name+"_fc1_w"])
    b = np.asarray(W[name+"_fc1_b"])
    V = np.asarray(W[name+"_fc2_w"])
    c = np.asarray(W[name+"_fc2_b"])
    print("\nHEAD", name)
    print("fc1 norm quantiles", np.quantile(np.linalg.norm(U,axis=1), [0,.1,.25,.5,.75,.9,1]))
    print("bias range", b.min(), b.max())
    print("nonnegative rows", np.flatnonzero((U>=0).all(1)))
    print("nonpositive rows", np.flatnonzero((U<=0).all(1)))
    print("negative weight counts", np.sum(U<0,axis=1))
    print("fc1 bias", b)
    print("fc2 column norms", np.linalg.norm(V-V.mean(0,keepdims=True),axis=0))
    print("fc1 sv", np.linalg.svd(np.c_[U,b],compute_uv=False))
np.savez("/work/source_weights.npz", **{k: np.asarray(v) for k,v in W.items()})
