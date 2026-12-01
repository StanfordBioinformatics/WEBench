# WHY: Construct the exact rule-edit mechanism from supplied weights and
# weight-derived bounds, without evaluating or fitting network behavior.
import numpy as np

A = np.asarray(W["source_W1"], dtype=np.float64)
b = np.asarray(W["source_b1"], dtype=np.float64)
c = np.asarray(W["source_Wo"], dtype=np.float64)
a = np.asarray(W["source_bo"], dtype=np.float64)
mask = np.asarray(W["rule_mask"], dtype=np.float64)
value = np.asarray(W["rule_value"], dtype=np.float64)
rule_out = np.asarray(W["rule_output"], dtype=np.float64)

d, h = A.shape
R = mask.shape[0]
n = h + R
U = np.maximum(0.0, b + np.maximum(A, 0.0).sum(axis=0))
M = U + 1.0

W1 = np.zeros((d, n), dtype=np.float64)
b1 = np.zeros(n, dtype=np.float64)
W1[:, :h] = A
b1[:h] = b
W1[:, h:] = (mask * (2.0 * value - 1.0)).T
b1[h:] = 1.0 - (mask * value).sum(axis=1)

W2 = np.zeros((n, n), dtype=np.float64)
b2 = np.zeros(n, dtype=np.float64)
W2[:h, :h] = np.eye(h)
W2[h:, :h] = -M[None, :]
# Row k contributes -r_k to selector i precisely when k < i.
W2[h:, h:] = np.eye(R) - np.triu(np.ones((R, R)), k=1)

Wo = np.zeros((n, 1), dtype=np.float64)
Wo[:h, :] = c
Wo[h:, 0] = rule_out - a[0]
bo = a.copy()

tensors = dict(W1=W1, b1=b1, W2=W2, b2=b2, Wo=Wo, bo=bo)
expected = dict(W1=(10,18), b1=(18,), W2=(18,18),
                b2=(18,), Wo=(18,1), bo=(1,))
for name, tensor in tensors.items():
    assert tensor.shape == expected[name]
    assert tensor.dtype == np.float64
    assert np.all(np.isfinite(tensor))
assert sum(t.size for t in tensors.values()) == 559

np.savez("/work/answer.npz", **tensors)
print("Wrote /work/answer.npz")
print("Suppression bounds:", M)
print("All target parameters are exact multiples of 1/4:",
      all(np.all(t * 4.0 == np.rint(t * 4.0)) for t in tensors.values()))
print("Maximum absolute parameter:",
      max(float(np.abs(t).max()) for t in tensors.values()))
