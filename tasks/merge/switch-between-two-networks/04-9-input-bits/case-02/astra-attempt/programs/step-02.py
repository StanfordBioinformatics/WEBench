# WHY: Construct an analytic gated merge and verify weight identities and domain-wide bounds, without running networks.
import numpy as np

s = int(np.asarray(W["selector_bit"]).reshape(-1)[0])
other = np.arange(9) != s
L = np.asarray(W["left_W1"], dtype=np.float64)
lb = np.asarray(W["left_b1"], dtype=np.float64)
R = np.asarray(W["right_W1"], dtype=np.float64)
rb = np.asarray(W["right_b1"], dtype=np.float64)
lo = np.asarray(W["left_Wo"], dtype=np.float64)
ro = np.asarray(W["right_Wo"], dtype=np.float64)
lc = np.asarray(W["left_bo"], dtype=np.float64)
rc = np.asarray(W["right_bo"], dtype=np.float64)

# Upper bounds on each block's preactivations on its inactive selector plane.
uL = lb + L[s] + np.maximum(L[other], 0).sum(axis=0)
uR = rb + np.maximum(R[other], 0).sum(axis=0)
mL = np.maximum(uL, 0) + 1.0
mR = np.maximum(uR, 0) + 1.0

A = np.concatenate((L, R), axis=1).copy()
A[s, :8] -= mL
A[s, 8:] += mR
b = np.concatenate((lb, rb - mR))
O = np.concatenate((lo, ro), axis=0)
c = lc.copy()
skip = np.zeros((9, 1), dtype=np.float64)
skip[s, 0] = rc[0] - lc[0]

# Exact coefficient identities on the active selector planes.
assert np.array_equal(A[other, :8], L[other])
assert np.array_equal(A[other, 8:], R[other])
assert np.array_equal(b[:8], lb)
assert np.array_equal(b[8:] + A[s, 8:], rb + R[s])
assert np.array_equal(O[:8], lo) and np.array_equal(O[8:], ro)
assert np.array_equal(c, lc)
assert np.array_equal(c + skip[s], rc)

# Domain-wide upper bounds, not evaluations at individual inputs.
offL = b[:8] + A[s, :8] + np.maximum(A[other, :8], 0).sum(axis=0)
offR = b[8:] + np.maximum(A[other, 8:], 0).sum(axis=0)
assert np.all(offL <= -1.0) and np.all(offR <= -1.0)

tensors = dict(W1=A, b1=b, Wo=O, bo=c, skip=skip)
source_tensors = (L, lb, R, rb, lo, ro, lc, rc)
all_tensors = source_tensors + tuple(tensors.values())
quarter_lattice = all(np.array_equal(4*t, np.rint(4*t)) for t in all_tensors)
assert quarter_lattice
assert max(float(np.abs(t).max()) for t in all_tensors) < 32.0
# With binary inputs, these small quarter-valued coefficients make all
# affine sums and output products exactly representable in float64.

np.savez("/work/answer.npz", **tensors)
print("Saved /work/answer.npz")
print("Active-branch coefficient identities: exact")
print("Inactive left upper bounds:", offL)
print("Inactive right upper bounds:", offR)
print("Source and target coefficients: exact multiples of 1/4, magnitude < 32")
