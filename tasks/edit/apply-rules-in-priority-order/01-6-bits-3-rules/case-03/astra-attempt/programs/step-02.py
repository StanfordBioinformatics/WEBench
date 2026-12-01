# WHY: Construction/bounds block. Analytically compile rule indicators,
# priority selectors, and bounded source gates; do not evaluate a network.
import numpy as np
from pathlib import Path

A = np.asarray(W["source_W1"], dtype=np.float64)
a = np.asarray(W["source_b1"], dtype=np.float64)
v = np.asarray(W["source_Wo"], dtype=np.float64)
c = np.asarray(W["source_bo"], dtype=np.float64)
mask = np.asarray(W["rule_mask"], dtype=np.float64)
value = np.asarray(W["rule_value"], dtype=np.float64)
r = np.asarray(W["rule_output"], dtype=np.float64)

d, h = A.shape
R = mask.shape[0]
n = h + R

# Interval upper bounds valid throughout [0,1]^6.
U = np.maximum(a + np.maximum(A, 0.0).sum(axis=0), 0.0)

W1 = np.zeros((d, n), dtype=np.float64)
b1 = np.zeros(n, dtype=np.float64)
W1[:, :h] = A
b1[:h] = a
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
Wo[:h, :] = v
Wo[h:, 0] = r - c[0]
bo = c.copy()

Path("/work").mkdir(parents=True, exist_ok=True)
np.savez("/work/answer.npz", W1=W1, b1=b1, W2=W2, b2=b2, Wo=Wo, bo=bo)

print("Source hidden-unit upper bounds:", U)
print("Saved /work/answer.npz")
for name, tensor in (("W1", W1), ("b1", b1), ("W2", W2),
                     ("b2", b2), ("Wo", Wo), ("bo", bo)):
    print(name, tensor.shape, tensor.dtype)
