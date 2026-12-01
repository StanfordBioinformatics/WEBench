# WHY: Construct the target analytically from match indicators, priority gates,
# and weight-derived global bounds; no network execution or fitting is used.
import os
import numpy as np

A = np.asarray(W["source_W1"], dtype=np.float64)
b = np.asarray(W["source_b1"], dtype=np.float64)
c = np.asarray(W["source_Wo"], dtype=np.float64)
d = np.asarray(W["source_bo"], dtype=np.float64)
mask = np.asarray(W["rule_mask"], dtype=np.float64)
value = np.asarray(W["rule_value"], dtype=np.float64)
output = np.asarray(W["rule_output"], dtype=np.float64)

assert np.all((mask == 0) | (mask == 1))
assert np.all((value == 0) | (value == 1))

h = A.shape[1]
R = mask.shape[0]
n = h + R
U = np.maximum(b + np.maximum(A, 0.0).sum(axis=0), 0.0)

W1 = np.zeros((10, n), dtype=np.float64)
b1 = np.zeros(n, dtype=np.float64)
W1[:, :h] = A
b1[:h] = b
W1[:, h:] = (mask * (2.0 * value - 1.0)).T
b1[h:] = 1.0 - (mask * value).sum(axis=1)

W2 = np.zeros((n, n), dtype=np.float64)
b2 = np.zeros(n, dtype=np.float64)
W2[:h, :h] = np.eye(h, dtype=np.float64)
W2[h:, :h] = -U[None, :]

for i in range(R):
    W2[h + i, h + i] = 1.0
    W2[h:h + i, h + i] = -1.0

Wo = np.zeros((n, 1), dtype=np.float64)
Wo[:h, :] = c
Wo[h:, 0] = output - d[0]
bo = d.copy()

tensors = dict(W1=W1, b1=b1, W2=W2, b2=b2, Wo=Wo, bo=bo)
expected = {
    "W1": (10, 18), "b1": (18,), "W2": (18, 18),
    "b2": (18,), "Wo": (18, 1), "bo": (1,)
}
for name, tensor in tensors.items():
    assert tensor.shape == expected[name]
    assert tensor.dtype == np.float64
    assert np.all(np.isfinite(tensor))

os.makedirs("/work", exist_ok=True)
np.savez("/work/answer.npz", **tensors)
print("Saved /work/answer.npz")
print("Source activation upper bounds:", U)
print("Parameter count:", sum(t.size for t in tensors.values()))
