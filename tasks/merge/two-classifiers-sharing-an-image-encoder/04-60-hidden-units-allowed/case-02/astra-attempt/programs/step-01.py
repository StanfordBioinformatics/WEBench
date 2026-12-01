# WHY: Inspect weights only to identify fc1 units that are linear on the nonnegative pooled-feature domain.
import numpy as np
print(type(W))
for name in ["A_fc1_w", "A_fc1_b", "A_fc2_w", "A_fc2_b",
             "B_fc1_w", "B_fc1_b", "B_fc2_w", "B_fc2_b"]:
    a = np.asarray(W[name])
    print(name, a.shape, "range", (a.min(), a.max()))
out = {}
for head in ["A", "B"]:
    U = np.asarray(W[head+"_fc1_w"])
    b = np.asarray(W[head+"_fc1_b"])
    V = np.asarray(W[head+"_fc2_w"])
    pos = (U.min(axis=1) >= 0) & (b >= 0)
    dead = (U.max(axis=1) <= 0) & (b <= 0)
    negcounts = (U < 0).sum(axis=1)
    print(head, "nonnegative", np.flatnonzero(pos), "count", pos.sum(),
          "dead", np.flatnonzero(dead))
    print(head, "remaining negative counts", negcounts[~pos])
    print(head, "remaining bias", b[~pos])
    Vc = V - V.mean(axis=0, keepdims=True)
    L = Vc[:,pos] @ U[pos]
    print(head, "linear singular values", np.linalg.svd(L, compute_uv=False))
    out[head+"_pos"] = pos
np.savez("/work/signs.npz", **out)
np.savez("/work/source_weights.npz", **{k: np.asarray(v) for k,v in W.items()})
