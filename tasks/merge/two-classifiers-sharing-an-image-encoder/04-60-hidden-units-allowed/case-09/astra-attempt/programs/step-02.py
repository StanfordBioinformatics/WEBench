# WHY: Find fc1 units that are provably linear or inactive on nonnegative pooled features.
import numpy as np
print("W type", type(W))
print("keys", list(W.keys()))
for s in ("A", "B"):
    U = np.asarray(W[s+"_fc1_w"])
    b = np.asarray(W[s+"_fc1_b"])
    V = np.asarray(W[s+"_fc2_w"])
    pos = (U.min(axis=1) >= 0) & (b >= 0)
    neg = (U.max(axis=1) <= 0) & (b <= 0)
    print(s, "always active", pos.sum(), "always inactive", neg.sum(),
          "other", (~(pos | neg)).sum())
    print("nonnegative weights", (U.min(axis=1) >= 0).sum(),
          "bias range", b.min(), b.max())
    print("incoming norms", np.quantile(np.linalg.norm(U, axis=1), [0, .1, .5, .9, 1]))
    print("centered outgoing norms",
          np.quantile(np.linalg.norm(V-V.mean(axis=0), axis=0), [0, .1, .5, .9, 1]))
    lin = (V-V.mean(axis=0))[:, pos] @ U[pos]
    print("linear singular values", np.linalg.svd(lin, compute_uv=False))
np.savez("/work/source_weights.npz", **{k: np.asarray(v) for k, v in W.items()})
