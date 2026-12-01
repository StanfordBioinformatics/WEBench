# WHY: Build the exact analytic routing and bias transformation from weights only.
import numpy as np

selectors_raw = np.asarray(W["selector_bits"])
selectors = selectors_raw.astype(np.int64)
assert np.array_equal(selectors_raw, selectors)
assert len(selectors) == 3 and len(set(selectors.tolist())) == 3
assert np.all((selectors >= 0) & (selectors < 8))

W1 = np.zeros((8, 28), dtype=np.float64)
b1 = np.zeros(28, dtype=np.float64)
Wo = np.zeros((28, 1), dtype=np.float64)
skip = np.zeros((8, 1), dtype=np.float64)

bias_weights = np.empty(8, dtype=np.float64)
rejection_margins = []
source_arrays = []

for c in range(8):
    A = np.asarray(W[f"net{c}_W1"], dtype=np.float64)
    a = np.asarray(W[f"net{c}_b1"], dtype=np.float64)
    v = np.asarray(W[f"net{c}_Wo"], dtype=np.float64)
    o = np.asarray(W[f"net{c}_bo"], dtype=np.float64)
    source_arrays.extend([A, a, v, o])

    # Global interval upper bound over the entire Boolean domain.
    upper = a + np.maximum(A, 0.0).sum(axis=0)
    penalty = np.maximum(upper, 0.0) + 1.0
    rejection_margins.extend((penalty - upper).tolist())

    sl = slice(3*c, 3*c + 3)
    W1[:, sl] = A
    b1[sl] = a - c.bit_count() * penalty
    Wo[sl, :] = v
    for t, coordinate in enumerate(selectors):
        sign = 1.0 if (c & (1 << t)) else -1.0
        W1[coordinate, sl] += sign * penalty

    bias_weights[c] = o[0]

# Möbius transformation of the eight supplied scalar bias parameters.
coeff = bias_weights.copy()
for t in range(3):
    for mask in range(8):
        if mask & (1 << t):
            coeff[mask] -= coeff[mask ^ (1 << t)]

bo = np.array([coeff[0]], dtype=np.float64)
for t, coordinate in enumerate(selectors):
    skip[coordinate, 0] = coeff[1 << t]

# On Boolean selectors, ReLU(sum_{t in S} s_t - |S| + 1)
# is exactly the conjunction/product of the selected bits.
for j, mask in enumerate((3, 5, 6, 7), start=24):
    coordinates = [selectors[t] for t in range(3) if mask & (1 << t)]
    W1[coordinates, j] = 1.0
    b1[j] = 1.0 - len(coordinates)
    Wo[j, 0] = coeff[mask]

arrays = dict(W1=W1, b1=b1, Wo=Wo, bo=bo, skip=skip)
assert all(a.dtype == np.float64 and np.isfinite(a).all()
           for a in arrays.values())
np.savez("/work/answer.npz", **arrays)

# Parameter-only numerical checks; no network is evaluated.
quarter_grid = all(np.array_equal(4.0*a, np.rint(4.0*a))
                   for a in source_arrays + list(arrays.values()))
print("Saved /work/answer.npz")
print("Shapes:", {k: a.shape for k, a in arrays.items()})
print("Minimum nonmatching-unit rejection margin:", min(rejection_margins))
print("Bias Möbius coefficients:", coeff)
print("All source and target parameters are quarter-integers:", quarter_grid)
print("Maximum absolute target parameter:",
      max(float(np.max(np.abs(a))) for a in arrays.values()))
