# WHY: Construct the merger analytically from source weights and prepare Boolean-domain verification inputs; no network is evaluated.
import itertools
import os
import numpy as np

os.makedirs("/work", exist_ok=True)
raw_selectors = np.asarray(W["selector_bits"])
selectors = raw_selectors.astype(np.int64)
assert np.array_equal(raw_selectors, selectors)
assert len(selectors) == 2 and len(set(selectors.tolist())) == 2

W1 = np.zeros((6, 13), dtype=np.float64)
b1 = np.zeros(13, dtype=np.float64)
Wo = np.zeros((13, 1), dtype=np.float64)
skip = np.zeros((6, 1), dtype=np.float64)
biases = np.array(
    [np.asarray(W[f"net{i}_bo"]).item() for i in range(4)],
    dtype=np.float64,
)

for c in range(4):
    A = np.array(W[f"net{c}_W1"], dtype=np.float64, copy=True)
    a = np.array(W[f"net{c}_b1"], dtype=np.float64, copy=True)
    U = a + np.maximum(A, 0.0).sum(axis=0)
    M = np.maximum(1.0, U + 1.0)
    for t, coordinate in enumerate(selectors):
        bit = (c >> t) & 1
        A[coordinate, :] += (2 * bit - 1) * M
        a -= bit * M
    sl = slice(3 * c, 3 * c + 3)
    W1[:, sl] = A
    b1[sl] = a
    Wo[sl, :] = np.asarray(W[f"net{c}_Wo"], dtype=np.float64)
    print(f"net{c}: M={M.tolist()}, inactive_upper_bound={(U-M).tolist()}")

W1[selectors, 12] = 1.0
b1[12] = -1.0
Wo[12, 0] = biases[3] - biases[2] - biases[1] + biases[0]
bo = biases[:1].copy()
skip[selectors[0], 0] = biases[1] - biases[0]
skip[selectors[1], 0] = biases[2] - biases[0]

tensors = dict(W1=W1, b1=b1, Wo=Wo, bo=bo, skip=skip)
assert all(v.dtype == np.float64 and np.isfinite(v).all() for v in tensors.values())
np.savez("/work/answer.npz", **tensors)
print("Saved answer; parameters:", sum(v.size for v in tensors.values()))

inputs = np.array(list(itertools.product((0.0, 1.0), repeat=6)), dtype=np.float64)
codes = sum(inputs[:, coordinate].astype(np.int64) * (1 << t)
            for t, coordinate in enumerate(selectors))
for c in range(4):
    rows = inputs[codes == c]
    assert rows.shape == (16, 6)
    for part in range(2):
        np.save(f"/work/verify_net{c}_{part}.npy", rows[8*part:8*(part+1)])
print("Prepared eight batches covering all 64 binary inputs.")
