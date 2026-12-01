# WHY: Construct the exact selector-gating transformation from weights and bounds;
# prepare Boolean inputs solely for subsequent EXECUTE verification.
import itertools
import os
import numpy as np

os.makedirs("/work", exist_ok=True)
selectors = np.asarray(W["selector_bits"], dtype=np.int64)
assert selectors.shape == (2,)
assert len(set(selectors.tolist())) == 2

A = np.zeros((6, 13), dtype=np.float64)
b = np.zeros(13, dtype=np.float64)
O = np.zeros((13, 1), dtype=np.float64)
skip = np.zeros((6, 1), dtype=np.float64)
biases = np.array([W[f"net{i}_bo"][0] for i in range(4)], dtype=np.float64)

for c in range(4):
    sl = slice(3*c, 3*c+3)
    source_A = np.asarray(W[f"net{c}_W1"], dtype=np.float64)
    source_b = np.asarray(W[f"net{c}_b1"], dtype=np.float64)
    U = source_b + np.maximum(source_A, 0.0).sum(axis=0)
    M = np.maximum(U, 0.0) + 1.0
    A[:, sl] = source_A
    b[sl] = source_b
    O[sl, :] = W[f"net{c}_Wo"]
    for t, s in enumerate(selectors):
        bit = (c >> t) & 1
        A[s, sl] += (2*bit - 1) * M
        b[sl] -= bit * M
    print(f"net{c}: M={M}, wrong-selector upper bound <= {U-M}")

# Boolean bias table: a0 + a1*s0 + a2*s1 + a12*AND(s0,s1).
bo = np.array([biases[0]], dtype=np.float64)
skip[selectors[0], 0] = biases[1] - biases[0]
skip[selectors[1], 0] = biases[2] - biases[0]
A[selectors, 12] = 1.0
b[12] = -1.0
O[12, 0] = biases[3] - biases[2] - biases[1] + biases[0]

tensors = dict(W1=A, b1=b, Wo=O, bo=bo, skip=skip)
assert all(v.dtype == np.float64 and np.isfinite(v).all() for v in tensors.values())
np.savez("/work/answer.npz", **tensors)
print("Bias coefficients:", bo[0], skip[selectors, 0], O[12, 0])
print("Saved /work/answer.npz")

X = np.array(list(itertools.product([0.0, 1.0], repeat=6)), dtype=np.float64)
codes = X[:, selectors] @ np.array([1, 2], dtype=np.float64)
for c in range(4):
    rows = X[codes == c]
    assert rows.shape == (16, 6)
    for k in range(2):
        np.save(f"/work/verify_{c}_{k}.npy", rows[8*k:8*(k+1)])
print("Prepared eight verification batches covering all 64 Boolean inputs.")
