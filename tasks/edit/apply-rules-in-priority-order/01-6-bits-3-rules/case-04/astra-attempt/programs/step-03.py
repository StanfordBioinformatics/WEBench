# WHY: Construct the stated analytic gates using global weight-derived bounds;
# generate verification inputs without evaluating any network.
import numpy as np
from itertools import product
from pathlib import Path

Path("/work").mkdir(exist_ok=True)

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
assert (d, h, R) == (6, 6, 3)
assert np.all((mask == 0) | (mask == 1))
assert np.all((value == 0) | (value == 1))

# Global upper bounds on source hidden units over the entire input box.
upper_h = np.maximum(a + np.maximum(A, 0).sum(axis=0), 0)
caps = upper_h + 1.0

W1 = np.zeros((d, n), dtype=np.float64)
b1 = np.zeros(n, dtype=np.float64)
W1[:, :h] = A
b1[:h] = a
W1[:, h:] = (mask * (2.0 * value - 1.0)).T
b1[h:] = 1.0 - (mask * value).sum(axis=1)

W2 = np.zeros((n, n), dtype=np.float64)
b2 = np.zeros(n, dtype=np.float64)
# g_k = ReLU(h_k - caps[k] * sum_i m_i).
W2[:h, :h] = np.eye(h)
W2[h:, :h] = -caps[None, :]
# p_i = ReLU(m_i - sum_{j<i} m_j).
for i in range(R):
    W2[h + i, h + i] = 1.0
    W2[h:h + i, h + i] = -1.0

Wo = np.zeros((n, 1), dtype=np.float64)
Wo[:h] = v
Wo[h:, 0] = r - c[0]
bo = c.copy()

np.savez("/work/answer.npz", W1=W1, b1=b1, W2=W2, b2=b2,
         Wo=Wo, bo=bo)

X = np.array(list(product([0.0, 1.0], repeat=d)), dtype=np.float64)
np.save("/work/verification_inputs.npy", X)
for k in range(8):
    np.save(f"/work/verification_{k}.npy", X[8*k:8*(k+1)])

print("Global source-hidden upper bounds:", upper_h)
print("Suppression caps:", caps)
print("Saved /work/answer.npz and eight verification batches.")
