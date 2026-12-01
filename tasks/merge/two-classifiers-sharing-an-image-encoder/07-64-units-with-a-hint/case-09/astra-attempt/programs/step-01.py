# WHY: Inspect source-weight signs and ranks to identify exact affine and nonlinear components.
import numpy as np
from pathlib import Path
print("W keys:", list(W.keys()))
for p in ("A", "B"):
    F=np.asarray(W[p+"_fc1_w"]); b=np.asarray(W[p+"_fc1_b"])
    V=np.asarray(W[p+"_fc2_w"]); c=np.asarray(W[p+"_fc2_b"])
    pos=(F.min(axis=1)>=0)&(b>=0)
    neg=(F.max(axis=1)<=0)&(b<=0)
    print(p, "always linear", np.sum(pos), "always zero", np.sum(neg),
          "other", np.sum(~(pos|neg)))
    print("linear indices", np.flatnonzero(pos))
    print("other indices", np.flatnonzero(~(pos|neg)))
    print("fc1 ranges", F.min(), F.max(), b.min(), b.max())
    print("fc2 ranges", V.min(), V.max(), c.min(), c.max())
    C=V-V.mean(axis=0,keepdims=True)
    M=C[:,pos]@F[pos]
    print("centered affine singular values", np.linalg.svd(M,compute_uv=False))
np.savez("/work/source_weights.npz", **{k:np.asarray(v) for k,v in W.items()})
