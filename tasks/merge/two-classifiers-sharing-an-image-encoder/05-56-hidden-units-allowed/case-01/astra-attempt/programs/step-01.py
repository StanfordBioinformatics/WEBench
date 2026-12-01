# WHY: Inspect only the supplied weights to identify always-active or inactive
# fc1 units on g >= 0, and estimate the size of an exact algebraic merge.
import numpy as np
print("W type:", type(W))
for name in ("A", "B"):
    U = np.asarray(W[name+"_fc1_w"])
    b = np.asarray(W[name+"_fc1_b"])
    V = np.asarray(W[name+"_fc2_w"])
    pos = (U.min(axis=1) >= 0) & (b >= 0)
    neg = (U.max(axis=1) <= 0) & (b <= 0)
    zero_out = np.max(np.abs(V - V.mean(axis=0,keepdims=True)),axis=0)==0
    print(name, "always active", pos.sum(), "always inactive", neg.sum(),
          "other", (~(pos|neg)).sum(), "class-constant outputs", zero_out.sum())
    print("other indices:", np.flatnonzero(~(pos|neg)))
    print("fc1 row norms quantiles", np.quantile(np.linalg.norm(U,axis=1),[0,.1,.5,.9,1]))
    print("fc1 bias range", b.min(), b.max())
    print("centered fc2 column norms quantiles",
          np.quantile(np.linalg.norm(V-V.mean(axis=0),axis=0),[0,.1,.5,.9,1]))
    print("negative entries per fc1 row:", np.sort((U<0).sum(axis=1)))
np.savez("/work/source_weights.npz", **{k: np.asarray(W[k]) for k in W})
