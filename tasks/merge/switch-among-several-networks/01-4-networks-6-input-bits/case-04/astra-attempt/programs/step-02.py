# WHY: Construct the merge analytically from weights and domain bounds; prepare inputs for EXECUTE without evaluating any network.
import numpy as np
import itertools

selector = np.asarray(W["selector_bits"], dtype=np.int64)
assert selector.shape == (2,) and len(set(selector.tolist())) == 2

W1 = np.zeros((6, 13), dtype=np.float64)
b1 = np.zeros(13, dtype=np.float64)
Wo = np.zeros((13, 1), dtype=np.float64)
skip = np.zeros((6, 1), dtype=np.float64)
source_biases = np.array(
    [np.asarray(W[f"net{i}_bo"]).item() for i in range(4)],
    dtype=np.float64,
)

for c in range(4):
    A = np.asarray(W[f"net{c}_W1"], dtype=np.float64)
    a = np.asarray(W[f"net{c}_b1"], dtype=np.float64)
    v = np.asarray(W[f"net{c}_Wo"], dtype=np.float64)
    bits = np.array([(c >> t) & 1 for t in range(2)], dtype=np.int64)
    upper = a + np.maximum(A, 0.0).sum(axis=0)
    M = np.maximum(upper, 0.0) + 1.0
    sl = slice(3*c, 3*c + 3)

    W1[:, sl] = A
    b1[sl] = a - M * bits.sum()
    Wo[sl, :] = v
    for t, coordinate in enumerate(selector):
        W1[coordinate, sl] += M * (2*bits[t] - 1)

    print(f"net{c}: upper bounds={upper}; penalties={M}; off-route bounds={upper-M}")

# Multilinear interpolation of the source output-bias weights.
bo = np.array([source_biases[0]], dtype=np.float64)
skip[selector[0], 0] = source_biases[1] - source_biases[0]
skip[selector[1], 0] = source_biases[2] - source_biases[0]
W1[selector, 12] = 1.0
b1[12] = -1.0
Wo[12, 0] = (
    source_biases[3] - source_biases[2]
    - source_biases[1] + source_biases[0]
)

np.savez("/work/answer.npz", W1=W1, b1=b1, Wo=Wo, bo=bo, skip=skip)
print("Bias coefficients:", bo, skip[selector, 0], Wo[12, 0])

inputs = np.array(list(itertools.product((0.0, 1.0), repeat=6)), dtype=np.float64)
codes = inputs[:, selector] @ np.array([1.0, 2.0])
for c in range(4):
    rows = inputs[codes == c]
    assert rows.shape == (16, 6)
    for part in range(2):
        np.save(f"/work/code{c}_part{part}.npy", rows[8*part:8*(part+1)])
print("Saved answer and eight exhaustive verification batches.")
