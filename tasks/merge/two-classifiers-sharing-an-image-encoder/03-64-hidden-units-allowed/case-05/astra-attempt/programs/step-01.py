# WHY: Inspect weight signs, sparsity, and ranks to find an exact weight-only compression.
import numpy as np
for name in ("A", "B"):
    U = W[name+"_fc1_w"]
    b = W[name+"_fc1_b"]
    V = W[name+"_fc2_w"]
    pos = np.all(U >= 0, axis=1) & (b >= 0)
    neg = np.all(U <= 0, axis=1) & (b <= 0)
    zero_out = np.all(V == 0, axis=0)
    print(name, "always-active:", int(pos.sum()), "always-zero:", int(neg.sum()),
          "zero-output:", int(zero_out.sum()), "other:", int((~(pos|neg)).sum()))
    print("nonlinear indices:", np.flatnonzero(~(pos|neg)).tolist())
    print("fc1 bias range", b.min(), b.max(), "fc1 weight range", U.min(), U.max())
    print("fc2 rank", np.linalg.matrix_rank(V), "norm", np.linalg.norm(V))
    print("active affine rank", np.linalg.matrix_rank(V[:,pos] @ U[pos]))
print("Trunk final bias range:", W["trunk_conv6_b"].min(), W["trunk_conv6_b"].max())
print("keys", list(W.keys()))
np.savez("/work/source_weights.npz", **{k:np.asarray(v) for k,v in W.items()})
