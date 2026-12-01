# WHY: Inspect weight signs and shapes to identify ReLUs that are exactly linear or zero on nonnegative pooled features.
import numpy as np
print(type(W))
print(list(W.keys()))
for name in ("A", "B"):
    w = np.asarray(W[name+"_fc1_w"])
    b = np.asarray(W[name+"_fc1_b"])
    v = np.asarray(W[name+"_fc2_w"])
    pos = (w >= 0).all(axis=1) & (b >= 0)
    neg = (w <= 0).all(axis=1) & (b <= 0)
    print(name, "always linear:", pos.sum(), "always zero:", neg.sum(), "remaining:", (~(pos|neg)).sum())
    print("positive indices:", np.where(pos)[0])
    print("negative indices:", np.where(neg)[0])
    print("w range:", w.min(), w.max(), "b range:", b.min(), b.max())
    print("fc2 norms:", np.linalg.norm(v, axis=0))
np.savez("/work/source_weights.npz", **{k: np.asarray(v) for k,v in W.items()})
