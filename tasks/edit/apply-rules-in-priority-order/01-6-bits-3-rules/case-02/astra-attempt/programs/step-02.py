# WHY: Construct the analytically specified gating network and prepare Boolean inputs for EXECUTE; no network is evaluated here.
import numpy as np
from itertools import product

A = np.array(W["source_W1"], dtype=np.float64, copy=True)
b = np.array(W["source_b1"], dtype=np.float64, copy=True)
v = np.array(W["source_Wo"], dtype=np.float64, copy=True)
c = np.array(W["source_bo"], dtype=np.float64, copy=True)
mask = np.array(W["rule_mask"], dtype=np.float64, copy=True)
value = np.array(W["rule_value"], dtype=np.float64, copy=True)
outputs = np.array(W["rule_output"], dtype=np.float64, copy=True)

d, h = A.shape
R = len(outputs)
assert (d, h, R) == (6, 6, 3)
assert np.all((mask == 0) | (mask == 1))
assert np.all((value == 0) | (value == 1))

U = np.maximum(0.0, b + np.maximum(A, 0.0).sum(axis=0))

W1 = np.zeros((d, h + R), dtype=np.float64)
b1 = np.zeros(h + R, dtype=np.float64)
W1[:, :h] = A
b1[:h] = b
W1[:, h:] = (mask * (2.0 * value - 1.0)).T
b1[h:] = 1.0 - (mask * value).sum(axis=1)

W2 = np.zeros((h + R, h + R), dtype=np.float64)
b2 = np.zeros(h + R, dtype=np.float64)
W2[:h, :h] = np.eye(h)
W2[h:, :h] = -U[None, :]
for i in range(R):
    W2[h + i, h + i] = 1.0
    W2[h:h + i, h + i] = -1.0

Wo = np.zeros((h + R, 1), dtype=np.float64)
Wo[:h] = v
Wo[h:, 0] = outputs - c[0]
bo = c.copy()

np.savez("/work/answer.npz", W1=W1, b1=b1, W2=W2, b2=b2, Wo=Wo, bo=bo)

X = np.array(list(product([0.0, 1.0], repeat=d)), dtype=np.float64)
np.save("/work/all_inputs.npy", X)
for k in range(8):
    np.save(f"/work/inputs_{k}.npy", X[8*k:8*(k+1)])
np.savez("/work/rules_for_verification.npz",
         mask=mask, value=value, outputs=outputs)

print("Saved /work/answer.npz; all tensors float64.")
print("Prepared eight batches covering all 64 Boolean inputs.")
