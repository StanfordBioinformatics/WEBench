# WHY: Construct the stated analytic priority-gating network using only supplied
# weights and global bounds; verify tensor structure without running a network.
import numpy as np
from pathlib import Path

A = np.array(W["source_W1"], dtype=np.float64, copy=True)
b = np.array(W["source_b1"], dtype=np.float64, copy=True)
c = np.array(W["source_Wo"], dtype=np.float64, copy=True)
beta = np.array(W["source_bo"], dtype=np.float64, copy=True)
mask = np.array(W["rule_mask"], dtype=np.float64, copy=True)
value = np.array(W["rule_value"], dtype=np.float64, copy=True)
out = np.array(W["rule_output"], dtype=np.float64, copy=True)

d, h = A.shape
R = mask.shape[0]
n = h + R
assert (d, h, R, n) == (10, 10, 8, 18)
assert np.all((mask == 0) | (mask == 1))
assert np.all((value == 0) | (value == 1))

# Strictly safe global upper bounds for each source hidden activation.
upper = np.maximum(0.0, b + np.maximum(A, 0.0).sum(axis=0))
gate = np.ceil(upper) + 1.0

W1 = np.zeros((d, n), dtype=np.float64)
b1 = np.zeros(n, dtype=np.float64)
W1[:, :h] = A
b1[:h] = b
# Rule preactivation = 1 - number of mismatched constrained bits.
W1[:, h:] = (mask * (2.0 * value - 1.0)).T
b1[h:] = 1.0 - (mask * value).sum(axis=1)

W2 = np.zeros((n, n), dtype=np.float64)
b2 = np.zeros(n, dtype=np.float64)
W2[:h, :h] = np.eye(h, dtype=np.float64)
W2[h:, :h] = -gate[None, :]
for i in range(R):
    W2[h + i, h + i] = 1.0
    W2[h:h + i, h + i] = -1.0

Wo = np.zeros((n, 1), dtype=np.float64)
Wo[:h, :] = c
Wo[h:, 0] = out - beta[0]
bo = beta.copy()

tensors = dict(W1=W1, b1=b1, W2=W2, b2=b2, Wo=Wo, bo=bo)
expected = dict(W1=(10,18), b1=(18,), W2=(18,18),
                b2=(18,), Wo=(18,1), bo=(1,))
for name, arr in tensors.items():
    assert arr.shape == expected[name]
    assert arr.dtype == np.float64
    assert np.isfinite(arr).all()
assert np.array_equal(W1[:, :h], A)
assert np.array_equal(b1[:h], b)
assert np.array_equal(Wo[:h], c)
assert np.array_equal(bo, beta)
assert np.all(gate > upper)

Path("/work").mkdir(parents=True, exist_ok=True)
np.savez("/work/answer.npz", **tensors)
print("Saved /work/answer.npz")
print("Gating constants:", gate)
print("Parameter count:", sum(a.size for a in tensors.values()))
print("All source weights lie on a quarter grid:",
      all(np.array_equal(4*a, np.rint(4*a)) for a in (A,b,c,beta)))
print("All target weights lie on a quarter grid:",
      all(np.array_equal(4*a, np.rint(4*a)) for a in tensors.values()))
print("Maximum absolute target coefficient:",
      max(float(np.max(np.abs(a))) for a in tensors.values()))
