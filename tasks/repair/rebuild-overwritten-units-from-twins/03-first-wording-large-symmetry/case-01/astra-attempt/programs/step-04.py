# WHY: Build the canonical orbit completion and certify it using weights only.
import numpy as np
from collections import Counter
d = np.load("/work/source_weights.npz")
q = np.load("/work/orbit_completion.npz")
G = np.load("/work/group.npy")
c = d["W2"].ravel()
M = q["M"]
signs = q["signs"]

# Assign the two negative-coefficient gaps and four positive-coefficient gaps
# to damaged units with matching output signs. Positive scaling preserves ReLU.
units = np.array([12,16,1,5,25,34])
assert np.array_equal(np.sign(c[units]), signs)
A = np.column_stack([d["W1"], d["b1"]]).copy()
A[units] = M / np.abs(c[units, None])
np.savez("/work/answer.npz", W1=A[:, :12].copy(), b1=A[:, 12].copy())

original_A = np.column_stack([d["W1"], d["b1"]])
changed = np.flatnonzero(np.any(A != original_A, axis=1))
assert np.array_equal(changed, np.sort(q["damaged"]))
assert np.array_equal(A[q["intact"]], original_A[q["intact"]])
assert np.isfinite(A).all() and np.max(np.abs(A)) <= 1e6

# Exact signed affine-form multiset closure proves invariance of this completion.
T = A * np.abs(c[:, None])
def signature(T):
    return Counter((int(np.sign(c[i])), tuple(T[i])) for i in range(len(c)))
sig = signature(T)
for g in G:
    Tg = np.column_stack([T[:, g], T[:, 12]])
    assert signature(Tg) == sig
print("Completion certificate: exact signed affine-orbit closure for all", len(G), "group elements.")
print("Changed rows:", changed.tolist())
print("Unchanged rows exactly preserved:", len(q["intact"]))
print("Maximum magnitude:", np.max(np.abs(A)))

# Certify the unresolved alternative without evaluating either network.
Alt = A.copy()
Alt[units[-2:]] *= -1
np.savez("/work/alternative_orientation.npz",
         W1=Alt[:, :12].copy(), b1=Alt[:, 12].copy())
difference_affine = M[-2:].sum(axis=0)
assert all(np.array_equal(difference_affine[:12], difference_affine[g]) for g in G)
print("Canonical minus alternative, affine coefficients [12 weights, bias]:")
print(difference_affine)
print("The nonzero invariant affine difference leaves the original orientation unresolved.")
