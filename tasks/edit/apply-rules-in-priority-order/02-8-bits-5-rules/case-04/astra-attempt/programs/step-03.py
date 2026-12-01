# WHY: Construct the exact rule-priority and source-gating mechanism analytically from supplied weights.
import numpy as np

A = np.array(W["source_W1"], dtype=np.float64, copy=True)
a = np.array(W["source_b1"], dtype=np.float64, copy=True)
v = np.array(W["source_Wo"], dtype=np.float64, copy=True)
c = np.array(W["source_bo"], dtype=np.float64, copy=True)
mask = np.array(W["rule_mask"], dtype=np.float64, copy=True)
value = np.array(W["rule_value"], dtype=np.float64, copy=True)
rule_out = np.array(W["rule_output"], dtype=np.float64, copy=True)

d, h = A.shape
R = mask.shape[0]
n = h + R
assert (d, h, R, n) == (8, 8, 5, 13)
assert np.all((mask == 0) | (mask == 1))
assert np.all((value == 0) | (value == 1))

upper = np.maximum(0.0, a + np.maximum(A, 0.0).sum(axis=0))
U = upper + 1.0

W1 = np.zeros((d, n), dtype=np.float64)
W1[:, :h] = A
W1[:, h:] = (mask * (2.0 * value - 1.0)).T
b1 = np.concatenate((a, 1.0 - (mask * value).sum(axis=1)))

W2 = np.zeros((n, n), dtype=np.float64)
W2[:h, :h] = np.eye(h, dtype=np.float64)
W2[h:, :h] = -U[None, :]
W2[h:, h:] = np.eye(R) - np.triu(np.ones((R, R)), k=1)
b2 = np.zeros(n, dtype=np.float64)

Wo = np.zeros((n, 1), dtype=np.float64)
Wo[:h, :] = v
Wo[h:, 0] = rule_out - c[0]
bo = c.copy()

tensors = dict(W1=W1, b1=b1, W2=W2, b2=b2, Wo=Wo, bo=bo)
assert all(t.dtype == np.float64 and np.all(np.isfinite(t))
           for t in tensors.values())
assert sum(t.size for t in tensors.values()) == 313
np.savez("/work/answer.npz", **tensors)
print("Saved /work/answer.npz")
print("Gating constants:", U)
print("Priority block:\n", W2[h:, h:])
print("Rule output coefficients:", Wo[h:, 0])
