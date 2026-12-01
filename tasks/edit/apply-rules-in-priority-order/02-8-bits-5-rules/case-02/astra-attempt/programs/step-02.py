# WHY: CONSTRUCT — implement the stated exact gating design using weight-derived bounds.
import numpy as np
from pathlib import Path

A = np.asarray(W["source_W1"], dtype=np.float64)
a = np.asarray(W["source_b1"], dtype=np.float64)
v = np.asarray(W["source_Wo"], dtype=np.float64)
c = np.asarray(W["source_bo"], dtype=np.float64)
mask = np.asarray(W["rule_mask"], dtype=np.float64)
value = np.asarray(W["rule_value"], dtype=np.float64)
out = np.asarray(W["rule_output"], dtype=np.float64)

d, h = A.shape
R = mask.shape[0]
n = h + R
assert (d, h, R, n) == (8, 8, 5, 13)
assert np.all((mask == 0) | (mask == 1))
assert np.all((value == 0) | (value == 1))

# Global upper bounds on source hidden units over the entire input box.
M = np.maximum(a + np.maximum(A, 0.0).sum(axis=0), 0.0)

W1 = np.zeros((d, n), dtype=np.float64)
b1 = np.zeros(n, dtype=np.float64)
W1[:, :h] = A
b1[:h] = a

# Rule preactivation = 1 minus the number of mismatched constrained bits.
W1[:, h:] = (mask * (2.0 * value - 1.0)).T
b1[h:] = 1.0 - (mask * value).sum(axis=1)

W2 = np.zeros((n, n), dtype=np.float64)
b2 = np.zeros(n, dtype=np.float64)

# Preserve source hidden units only if no rule matches.
W2[:h, :h] = np.eye(h, dtype=np.float64)
W2[h:, :h] = -M[None, :]

# A rule contributes only if it matches and no earlier rule matches.
for i in range(R):
    W2[h + i, h + i] = 1.0
    W2[h:h + i, h + i] = -1.0

Wo = np.zeros((n, 1), dtype=np.float64)
Wo[:h, :] = v
Wo[h:, 0] = out - c[0]
bo = c.copy()

tensors = dict(W1=W1, b1=b1, W2=W2, b2=b2, Wo=Wo, bo=bo)
assert sum(t.size for t in tensors.values()) == 313
assert all(t.dtype == np.float64 and np.isfinite(t).all()
           for t in tensors.values())

Path("/work").mkdir(parents=True, exist_ok=True)
np.savez("/work/answer.npz", **tensors)
print("Global hidden-unit bounds:", M)
print("Saved /work/answer.npz")
print("No network evaluations performed.")
