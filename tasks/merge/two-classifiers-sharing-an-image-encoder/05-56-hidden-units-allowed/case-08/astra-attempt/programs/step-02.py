# WHY: Inspect weight signs and ranks to identify exact, data-free head compression.
import numpy as np
print("Available arrays:", sorted(W.keys()))
for name in ["A", "B"]:
    w = np.asarray(W[name+"_fc1_w"])
    b = np.asarray(W[name+"_fc1_b"])
    v = np.asarray(W[name+"_fc2_w"])
    positive = (w.min(axis=1) >= 0) & (b >= 0)
    dead = (w.max(axis=1) <= 0) & (b <= 0)
    other = ~(positive | dead)
    print(name, "always linear:", int(positive.sum()),
          "always zero:", int(dead.sum()), "other:", int(other.sum()))
    print("Other indices:", np.flatnonzero(other))
    print("Other bias range:", b[other].min() if other.any() else None,
          b[other].max() if other.any() else None)
    linear = v[:, positive] @ w[positive]
    centered = linear - linear.mean(axis=0, keepdims=True)
    print("Linear singular values:", np.linalg.svd(linear, compute_uv=False))
    print("Centered linear singular values:", np.linalg.svd(centered, compute_uv=False))
    print("fc1 weight and bias ranges:", w.min(), w.max(), b.min(), b.max())
np.savez("/work/source_weights.npz", **{k:np.asarray(v) for k,v in W.items()})
