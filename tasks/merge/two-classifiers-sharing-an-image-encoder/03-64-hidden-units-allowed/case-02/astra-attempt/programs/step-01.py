# WHY: Inspect weight signs to identify fc1 units that are provably linear or inactive for every nonnegative pooled feature vector; no network is run.
import numpy as np
print(type(W))
print(list(W.keys()))
for p in ("A", "B"):
    v = np.asarray(W[p+"_fc1_w"])
    b = np.asarray(W[p+"_fc1_b"])
    out = np.asarray(W[p+"_fc2_w"])
    linear = np.all(v >= 0, axis=1) & (b >= 0)
    dead = np.all(v <= 0, axis=1) & (b <= 0)
    print(p, "linear", np.flatnonzero(linear).tolist())
    print(p, "counts linear/dead/other", linear.sum(), dead.sum(), (~(linear|dead)).sum())
    print(p, "fc1 bias range", b.min(), b.max(), "outgoing norms", np.linalg.norm(out,axis=0).min(), np.linalg.norm(out,axis=0).max())
np.savez("/work/source_weights.npz", **{k: np.asarray(v) for k,v in W.items()})
