# WHY: Construct the merge analytically from weights and Boolean-domain bounds, without evaluating or fitting network behavior.
import numpy as np

selectors_raw = np.asarray(W["selector_bits"])
selectors = selectors_raw.astype(int)
assert np.array_equal(selectors_raw, selectors)
assert len(set(selectors.tolist())) == 3

d, n, source_width = 8, 8, 3
W1 = np.zeros((d, 28), dtype=np.float64)
b1 = np.zeros(28, dtype=np.float64)
Wo = np.zeros((28, 1), dtype=np.float64)
skip = np.zeros((d, 1), dtype=np.float64)
bias_weights = np.empty(n, dtype=np.float64)
inactive_bounds = []

for c in range(n):
    A = np.asarray(W[f"net{c}_W1"], dtype=np.float64)
    a = np.asarray(W[f"net{c}_b1"], dtype=np.float64)
    v = np.asarray(W[f"net{c}_Wo"], dtype=np.float64)
    bits = np.array([(c >> t) & 1 for t in range(3)], dtype=np.float64)

    U = a + np.maximum(A, 0.0).sum(axis=0)
    M = np.maximum(U, 0.0) + 1.0
    cols = slice(c * source_width, (c + 1) * source_width)

    W1[:, cols] = A
    for t, coordinate in enumerate(selectors):
        W1[coordinate, cols] -= (1.0 - 2.0 * bits[t]) * M
    b1[cols] = a - bits.sum() * M
    Wo[cols, :] = v
    bias_weights[c] = np.asarray(W[f"net{c}_bo"]).item()
    inactive_bounds.extend((U - M).tolist())

# Boolean Möbius transform of supplied output-bias weights.
coeff = bias_weights.copy()
for t in range(3):
    for mask in range(n):
        if mask & (1 << t):
            coeff[mask] -= coeff[mask ^ (1 << t)]

bo = np.array([coeff[0]], dtype=np.float64)
for t, coordinate in enumerate(selectors):
    skip[coordinate, 0] = coeff[1 << t]

for j, mask in enumerate([3, 5, 6, 7], start=24):
    members = [t for t in range(3) if mask & (1 << t)]
    W1[selectors[members], j] = 1.0
    b1[j] = 1.0 - len(members)
    Wo[j, 0] = coeff[mask]

# Check only the algebraic weight transform, not network outputs.
reconstructed = coeff.copy()
for t in range(3):
    for mask in range(n):
        if mask & (1 << t):
            reconstructed[mask] += reconstructed[mask ^ (1 << t)]
assert np.array_equal(reconstructed, bias_weights)
assert max(inactive_bounds) <= -1.0

arrays = dict(W1=W1, b1=b1, Wo=Wo, bo=bo, skip=skip)
assert all(a.dtype == np.float64 and np.isfinite(a).all() for a in arrays.values())
np.savez("/work/answer.npz", **arrays)

print("Saved /work/answer.npz")
print("Bias coefficients by subset mask:", coeff)
print("Largest off-branch upper bound:", max(inactive_bounds))
print("Bias-weight transform reconstructs exactly:", np.array_equal(reconstructed, bias_weights))
print("Tensor shapes:", {k: v.shape for k, v in arrays.items()})
