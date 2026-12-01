# WHY: Construct the certified orbit-completion repair and verify exact weight-level invariance.
import numpy as np
from collections import Counter

design = np.load("/work/repair_design.npz")
missing = design["missing"]
W1 = W["W1"].copy()
b1 = W["b1"].copy()
c = W["W2"][0]

# Negative orbit elements may occupy any damaged negative-output slot:
# positive homogeneity makes these assignments functionally identical.
assignment = {12: 0, 15: 1, 19: 2, 31: 3}
for u, j in assignment.items():
    W1[u] = missing[j,:18] / abs(c[u])
    b1[u] = missing[j,18] / abs(c[u])

changed = np.flatnonzero(np.any(W1 != W["W1"], axis=1) | (b1 != W["b1"]))
assert np.array_equal(changed, design["damaged"])
untouched = np.setdiff1d(np.arange(35), changed)
assert np.array_equal(W1[untouched], W["W1"][untouched])
assert np.array_equal(b1[untouched], W["b1"][untouched])
assert W1.dtype == b1.dtype == np.float64
assert np.isfinite(W1).all() and np.isfinite(b1).all()
assert max(np.abs(W1).max(), np.abs(b1).max()) <= 1e6

A = np.column_stack((W1,b1)) * np.abs(c)[:,None]
P = W["gens"][0]
before = Counter((int(np.sign(c[u])), tuple(A[u])) for u in range(35))
after = Counter((int(np.sign(c[u])), tuple(np.r_[A[u,:18] @ P, A[u,18]]))
                for u in range(35))
assert before == after

np.savez("/work/answer.npz", W1=W1, b1=b1)
print("Saved /work/answer.npz")
print("Changed units:", changed.tolist())
print("Maximum magnitude:", max(np.abs(W1).max(), np.abs(b1).max()))
print("Exact signed affine-row multiset invariance: verified")
print("All other rows and biases: unchanged")
