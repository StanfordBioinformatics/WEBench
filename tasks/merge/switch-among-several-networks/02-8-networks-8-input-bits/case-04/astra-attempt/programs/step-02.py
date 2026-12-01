# WHY: Construct the exact gated merge from weights and domain bounds; prepare inputs without running networks.
import os
import numpy as np

os.makedirs("/work", exist_ok=True)
selectors = np.asarray(W["selector_bits"], dtype=np.int64)
assert len(selectors) == 3 and len(set(selectors.tolist())) == 3

W1 = np.zeros((8, 28), dtype=np.float64)
b1 = np.zeros(28, dtype=np.float64)
Wo = np.zeros((28, 1), dtype=np.float64)
skip = np.zeros((8, 1), dtype=np.float64)
bounds = []
quarter_grid = True

for c in range(8):
    A = np.array(W[f"net{c}_W1"], dtype=np.float64, copy=True)
    a = np.array(W[f"net{c}_b1"], dtype=np.float64, copy=True)
    v = np.array(W[f"net{c}_Wo"], dtype=np.float64, copy=True)
    beta = np.asarray(W[f"net{c}_bo"], dtype=np.float64)
    for arr in (A, a, v, beta):
        quarter_grid &= bool(np.all(arr * 4 == np.rint(arr * 4)))

    U = a + np.maximum(A, 0).sum(axis=0)
    M = np.maximum(U, 0) + 1.0
    q = np.array([(c >> t) & 1 for t in range(3)], dtype=np.float64)

    gated_A = A.copy()
    gated_A[selectors, :] += (2.0*q[:, None] - 1.0)*M[None, :]
    cols = slice(3*c, 3*c+3)
    W1[:, cols] = gated_A
    b1[cols] = a - q.sum()*M
    Wo[cols, :] = v
    bounds.append({"source": c, "U": U.tolist(), "M": M.tolist(),
                   "off_route_upper": (U-M).tolist()})

# Boolean-lattice Möbius transform of output-bias weights, not network outputs.
alpha = np.array([np.asarray(W[f"net{c}_bo"]).item()
                  for c in range(8)], dtype=np.float64)
for t in range(3):
    for mask in range(8):
        if mask & (1 << t):
            alpha[mask] -= alpha[mask ^ (1 << t)]

bo = np.array([alpha[0]], dtype=np.float64)
for t, coord in enumerate(selectors):
    skip[coord, 0] = alpha[1 << t]

for col, mask in enumerate((3, 5, 6, 7), start=24):
    coords = [selectors[t] for t in range(3) if mask & (1 << t)]
    W1[coords, col] = 1.0
    b1[col] = 1.0 - len(coords)
    Wo[col, 0] = alpha[mask]

np.savez("/work/answer.npz", W1=W1, b1=b1, Wo=Wo, bo=bo, skip=skip)
print("Construction bounds:", bounds)
print("Bias polynomial coefficients:", alpha.tolist())
print("All source parameters are quarter-integers:", quarter_grid)
print("Saved /work/answer.npz")

# Exhaustive-domain input preparation only: no network evaluation.
X = ((np.arange(256)[:, None] >> np.arange(8)) & 1).astype(np.float64)
codes = (X[:, selectors] @ (2 ** np.arange(3))).astype(np.int64)
for c in range(8):
    rows = X[codes == c]
    assert rows.shape == (32, 8)
    for part in range(4):
        np.save(f"/work/inputs_c{c}_part{part}.npy", rows[8*part:8*(part+1)])
print("Prepared all 256 Boolean inputs in 32 batches of 8.")
