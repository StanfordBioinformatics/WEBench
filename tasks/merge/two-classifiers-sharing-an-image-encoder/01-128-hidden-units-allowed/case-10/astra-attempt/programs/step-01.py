# WHY: Inspect weight signs and ranks to identify exact linear and inactive units on g >= 0.
import numpy as np
print("W type:", type(W))
for s in ("A", "B"):
    U = np.asarray(W[s+"_fc1_w"])
    b = np.asarray(W[s+"_fc1_b"])
    V = np.asarray(W[s+"_fc2_w"])
    pos = (U.min(axis=1) >= 0) & (b >= 0)
    neg = (U.max(axis=1) <= 0) & (b <= 0)
    const = np.ptp(V, axis=0) == 0
    print(s, "always linear:", int(pos.sum()), "always inactive:", int(neg.sum()),
          "class-common outgoing:", int(const.sum()),
          "other units:", int((~pos & ~neg & ~const).sum()))
    print("  weight ranges:", U.min(), U.max(), b.min(), b.max(), V.min(), V.max())
    M = V[:,pos] @ U[pos]
    print("  centered linear-map singular values:",
          np.linalg.svd(M-M.mean(axis=0, keepdims=True), compute_uv=False))
np.savez("/work/source_weights.npz", **{k: np.asarray(v) for k, v in W.items()})
