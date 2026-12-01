# WHY: Write the algebraic repair and verify unchanged rows, limits, and exact weighted-orbit closure.
import numpy as np
from collections import Counter
D = np.load("/work/source_weights.npz")
R = np.load("/work/repair_design.npz")
G = np.load("/work/group.npy")
damaged = R["damaged"]
missing = R["missing_effective"]

W1 = D["W1"].copy()
b1 = D["b1"].copy()
for u, effective in zip(damaged, missing):
    assert D["W2"][0, u] > 0
    W1[u] = effective[:-1] / D["W2"][0, u]
    b1[u] = effective[-1] / D["W2"][0, u]

changed = np.flatnonzero(np.any(W1 != D["W1"], axis=1) | (b1 != D["b1"]))
assert np.array_equal(changed, damaged)
intact = np.setdiff1d(np.arange(36), damaged)
assert np.array_equal(W1[intact], D["W1"][intact])
assert np.array_equal(b1[intact], D["b1"][intact])
assert W1.dtype == b1.dtype == np.float64
assert np.isfinite(W1).all() and np.isfinite(b1).all()
assert np.max(np.abs(W1)) <= 1e6 and np.max(np.abs(b1)) <= 1e6

A = np.column_stack((W1, b1)) * np.abs(D["W2"][0])[:, None]
s = np.sign(D["W2"][0]).astype(int)
base = Counter((int(s[i]), tuple(A[i])) for i in range(36))
for p in G:
    transformed = Counter((int(s[i]), tuple(np.r_[A[i,p], A[i,-1]]))
                          for i in range(36))
    assert transformed == base
np.savez("/work/answer.npz", W1=W1, b1=b1)
print("Saved /work/answer.npz")
print("Changed units:", changed.tolist())
print("All 32 intact units are exactly unchanged.")
print("Exact signed effective-row closure verified for all", len(G), "group elements.")
print("Maximum magnitudes:", np.max(np.abs(W1)), np.max(np.abs(b1)))
print("No network evaluations were used.")
