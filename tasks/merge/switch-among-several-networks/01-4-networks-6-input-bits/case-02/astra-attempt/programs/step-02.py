# WHY: Construct the exact gated merge from weights, and prepare inputs for EXECUTE-only verification.
import itertools
import os
import numpy as np

os.makedirs("/work", exist_ok=True)
selectors = np.asarray(W["selector_bits"], dtype=np.int64)
assert selectors.shape == (2,) and len(set(selectors.tolist())) == 2

W1 = np.zeros((6, 13), dtype=np.float64)
b1 = np.zeros(13, dtype=np.float64)
Wo = np.zeros((13, 1), dtype=np.float64)
skip = np.zeros((6, 1), dtype=np.float64)

for c in range(4):
    source_W1 = np.asarray(W[f"net{c}_W1"], dtype=np.float64)
    source_b1 = np.asarray(W[f"net{c}_b1"], dtype=np.float64)
    bits = np.array([(c >> t) & 1 for t in range(2)], dtype=np.float64)
    upper = source_b1 + np.maximum(source_W1, 0.0).sum(axis=0)
    penalty = np.maximum(upper, 0.0) + 1.0

    gated_W1 = source_W1.copy()
    gated_W1[selectors, :] -= (1.0 - 2.0 * bits)[:, None] * penalty[None, :]
    gated_b1 = source_b1 - bits.sum() * penalty

    sl = slice(3*c, 3*c + 3)
    W1[:, sl] = gated_W1
    b1[sl] = gated_b1
    Wo[sl, :] = W[f"net{c}_Wo"]
    print(f"net{c}: global upper bounds={upper}, penalties={penalty}, "
          f"off-code upper bounds <= {upper - penalty}")

biases = np.array([np.asarray(W[f"net{c}_bo"]).item() for c in range(4)],
                  dtype=np.float64)
bo = np.array([biases[0]], dtype=np.float64)
skip[selectors[0], 0] = biases[1] - biases[0]
skip[selectors[1], 0] = biases[2] - biases[0]

# The extra unit is AND of the two binary selectors.
W1[selectors, 12] = 1.0
b1[12] = -1.0
Wo[12, 0] = biases[3] - biases[1] - biases[2] + biases[0]

np.savez("/work/answer.npz", W1=W1, b1=b1, Wo=Wo, bo=bo, skip=skip)
print("Bias constant:", bo)
print("Selector skip coefficients:", skip[selectors, 0])
print("AND coefficient:", Wo[12, 0])

# Input preparation only; no network evaluation here.
inputs = np.array(list(itertools.product((0.0, 1.0), repeat=6)), dtype=np.float64)
codes = inputs[:, selectors] @ np.array([1.0, 2.0])
for c in range(4):
    group = inputs[codes == c]
    assert group.shape == (16, 6)
    for k in range(2):
        np.save(f"/work/verify_net{c}_{k}.npy", group[8*k:8*k+8])
print("Saved answer and eight verification batches covering all 64 inputs.")
