# WHY: Inspect weight signs and ranks to identify exact affine reductions on g >= 0; no network is run.
import numpy as np
print(type(W))
print(list(W.keys()))
for name in ("A", "B"):
    U = W[name+"_fc1_w"]
    b = W[name+"_fc1_b"]
    V = W[name+"_fc2_w"]
    positive = np.all(U >= 0, axis=1) & (b >= 0)
    negative = np.all(U <= 0, axis=1) & (b <= 0)
    print(name, "always affine:", int(positive.sum()), "always zero:", int(negative.sum()),
          "other:", int((~(positive|negative)).sum()))
    print("other indices", np.flatnonzero(~(positive|negative)))
    print("fc1 bias range", b.min(), b.max(), "fc1 weight range", U.min(), U.max())
    print("fc2 singular values", np.linalg.svd(V, compute_uv=False))
np.savez("/work/source_weights.npz", **{k: np.array(v) for k, v in W.items()})
