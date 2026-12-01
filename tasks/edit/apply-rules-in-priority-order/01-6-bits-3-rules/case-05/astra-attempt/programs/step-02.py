# WHY: Construct the analytic rule-editing network using weight-derived bounds;
# prepare Boolean inputs for verification exclusively through EXECUTE.
import numpy as np
from itertools import product

A = np.asarray(W["source_W1"], dtype=np.float64)
b = np.asarray(W["source_b1"], dtype=np.float64)
v = np.asarray(W["source_Wo"], dtype=np.float64)
c = np.asarray(W["source_bo"], dtype=np.float64)
mask = np.asarray(W["rule_mask"], dtype=np.float64)
value = np.asarray(W["rule_value"], dtype=np.float64)
out = np.asarray(W["rule_output"], dtype=np.float64)

assert np.all((mask == 0) | (mask == 1))
assert np.all((value == 0) | (value == 1))

d, h = A.shape
R = len(out)
upper = np.maximum(b + np.maximum(A, 0).sum(axis=0), 0)
M = upper + 1.0

W1 = np.zeros((d, h + R), dtype=np.float64)
b1 = np.zeros(h + R, dtype=np.float64)
W1[:, :h] = A
b1[:h] = b
W1[:, h:] = (mask * (2 * value - 1)).T
b1[h:] = 1 - (mask * value).sum(axis=1)

W2 = np.zeros((h + R, h + R), dtype=np.float64)
b2 = np.zeros(h + R, dtype=np.float64)
W2[:h, :h] = np.eye(h)
W2[h:, :h] = -M[None, :]
for i in range(R):
    W2[h + i, h + i] = 1
    W2[h:h + i, h + i] = -1

Wo = np.zeros((h + R, 1), dtype=np.float64)
Wo[:h] = v
Wo[h:, 0] = out - c[0]
bo = c.copy()

np.savez("/work/answer.npz", W1=W1, b1=b1, W2=W2, b2=b2, Wo=Wo, bo=bo)

X = np.array(list(product((0.0, 1.0), repeat=d)), dtype=np.float64)
np.save("/work/all_inputs.npy", X)
for k in range(8):
    np.save(f"/work/batch_{k}.npy", X[8*k:8*k+8])

# Evaluate only the rule specification, not either network.
matches = np.all((mask[None, :, :] == 0) |
                 (X[:, None, :] == value[None, :, :]), axis=2)
first = np.full(len(X), -1, dtype=np.int64)
for i in range(R):
    first[(first == -1) & matches[:, i]] = i
np.savez("/work/rule_spec.npz", first=first, rule_output=out)

print("Source-unit upper bounds:", upper)
print("Suppression constants:", M)
print("First-match counts:", [int(np.sum(first == i)) for i in range(R)])
print("Unmatched count:", int(np.sum(first == -1)))
print("Saved /work/answer.npz")
