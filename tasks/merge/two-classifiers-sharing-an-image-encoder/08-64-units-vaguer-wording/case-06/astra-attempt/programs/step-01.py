# WHY: Inspect source-weight structure, signs, and ranks for algebraic head compression.
import numpy as np
from pathlib import Path

print("W type:", type(W))
print("Keys:", sorted(W.keys()))
for p in ("A", "B"):
    F = np.asarray(W[p+"_fc1_w"])
    b = np.asarray(W[p+"_fc1_b"])
    C = np.asarray(W[p+"_fc2_w"])
    d = np.asarray(W[p+"_fc2_b"])
    print("\nHEAD", p)
    print("fc1 range", F.min(), F.max(), "bias range", b.min(), b.max())
    print("fc1 row positive counts:", np.sum(F >= 0, axis=1).tolist())
    print("bias:", b.tolist())
    print("row norms:", np.round(np.linalg.norm(F,axis=1),4).tolist())
    print("nonnegative rows incl bias", np.flatnonzero((F.min(1)>=0)&(b>=0)).tolist())
    print("nonpositive rows incl bias", np.flatnonzero((F.max(1)<=0)&(b<=0)).tolist())
    print("fc1 singular values:", np.round(np.linalg.svd(np.c_[F,b],compute_uv=False),6).tolist())
    print("fc2 range", C.min(), C.max(), "fc2 biases", d.tolist())
np.savez("/work/source_weights.npz", **{k:np.asarray(v) for k,v in W.items()})
