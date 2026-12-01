# WHY: Write weights implementing exact Boolean matching, source suppression,
# and first-match priority using the derived domain-wide bounds; no network evaluation.
import numpy as np
import os

A = np.array(W["source_W1"], dtype=np.float64, copy=True)
b = np.array(W["source_b1"], dtype=np.float64, copy=True)
v = np.array(W["source_Wo"], dtype=np.float64, copy=True)
c = np.array(W["source_bo"], dtype=np.float64, copy=True)
mask = np.array(W["rule_mask"], dtype=np.float64, copy=True)
value = np.array(W["rule_value"], dtype=np.float64, copy=True)
out = np.array(W["rule_output"], dtype=np.float64, copy=True)

assert np.all((mask == 0) | (mask == 1))
assert np.all((value == 0) | (value == 1))
d, h = A.shape
R = mask.shape[0]
n = h + R
assert (d, h, R, n) == (10, 10, 8, 18)

U = np.maximum(b + np.maximum(A, 0).sum(axis=0), 0)
M = U + 1.0

W1 = np.zeros((d, n), dtype=np.float64)
b1 = np.zeros(n, dtype=np.float64)
W1[:, :h] = A
b1[:h] = b
# ReLU(1 - number of mismatching constrained bits) is exactly a match indicator.
W1[:, h:] = (mask * (2.0 * value - 1.0)).T
b1[h:] = 1.0 - (mask * value).sum(axis=1)

W2 = np.zeros((n, n), dtype=np.float64)
b2 = np.zeros(n, dtype=np.float64)
W2[:h, :h] = np.eye(h, dtype=np.float64)
W2[h:, :h] = -M[None, :]
for i in range(R):
    W2[h + i, h + i] = 1.0
    W2[h:h + i, h + i] = -1.0

Wo = np.zeros((n, 1), dtype=np.float64)
Wo[:h, :] = v
Wo[h:, 0] = out - c[0]
bo = c.copy()

tensors = dict(W1=W1, b1=b1, W2=W2, b2=b2, Wo=Wo, bo=bo)
assert all(a.dtype == np.float64 and np.all(np.isfinite(a))
           for a in tensors.values())
assert sum(a.size for a in tensors.values()) == 559
assert np.array_equal(W1[:, :h], A)
assert np.array_equal(b1[:h], b)
assert np.array_equal(Wo[:h], v)

os.makedirs("/work", exist_ok=True)
np.savez("/work/answer.npz", **tensors)
print("Saved /work/answer.npz with 559 float64 parameters.")
print("Suppression margins:", M - U)
print("All submitted coefficients are quarter-integer:",
      all(np.array_equal(4.0 * a, np.rint(4.0 * a))
          for a in tensors.values()))
print("Maximum absolute submitted coefficient:",
      max(float(np.max(np.abs(a))) for a in tensors.values()))
