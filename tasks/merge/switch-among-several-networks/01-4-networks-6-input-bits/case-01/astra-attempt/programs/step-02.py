# WHY: Construct the exact selector-gating transformation from weights and prepare Boolean inputs for EXECUTE-only verification.
import itertools
import numpy as np

sel = np.asarray(W["selector_bits"], dtype=np.int64)
W1 = np.zeros((6, 13), dtype=np.float64)
b1 = np.zeros(13, dtype=np.float64)
Wo = np.zeros((13, 1), dtype=np.float64)
skip = np.zeros((6, 1), dtype=np.float64)
biases = np.array([W[f"net{c}_bo"][0] for c in range(4)], dtype=np.float64)

for c in range(4):
    A = np.array(W[f"net{c}_W1"], dtype=np.float64, copy=True)
    a = np.array(W[f"net{c}_b1"], dtype=np.float64, copy=True)
    upper = a + np.maximum(A, 0.0).sum(axis=0)
    M = np.maximum(upper, 0.0) + 1.0
    bits = (c >> np.arange(2)) & 1
    for t, k in enumerate(sel):
        A[k, :] += (2 * bits[t] - 1) * M
        a -= bits[t] * M
    sl = slice(3*c, 3*c+3)
    W1[:, sl] = A
    b1[sl] = a
    Wo[sl, :] = W[f"net{c}_Wo"]
    print(f"net{c}: penalties {M.tolist()}, off-code upper bounds {(upper-M).tolist()}")

W1[sel, 12] = 1.0
b1[12] = -1.0
Wo[12, 0] = biases[3] - biases[1] - biases[2] + biases[0]
bo = np.array([biases[0]], dtype=np.float64)
skip[sel[0], 0] = biases[1] - biases[0]
skip[sel[1], 0] = biases[2] - biases[0]

np.savez("/work/answer.npz", W1=W1, b1=b1, Wo=Wo, bo=bo, skip=skip)
print("Saved /work/answer.npz")
print("Bias encoding:", bo.tolist(), skip.ravel().tolist(), Wo[12].tolist())

other = [k for k in range(6) if k not in sel]
tail = np.array(list(itertools.product([0.0, 1.0], repeat=4)), dtype=np.float64)
for c in range(4):
    X = np.zeros((16, 6), dtype=np.float64)
    X[:, sel] = (c >> np.arange(2)) & 1
    X[:, other] = tail
    for part in range(2):
        np.save(f"/work/inputs_c{c}_part{part}.npy", X[8*part:8*(part+1)])
print("Prepared eight verification batches covering all 64 Boolean inputs.")
