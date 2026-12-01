# WHY: Construct the merge analytically and verify weight-level routing and bias identities.
import os
import numpy as np

os.makedirs("/work", exist_ok=True)
selector_raw = np.asarray(W["selector_bits"])
selector = selector_raw.astype(np.int64)
assert np.array_equal(selector_raw, selector)
assert len(selector) == 3 and len(set(selector.tolist())) == 3

d, N = 8, 8
A = np.zeros((d, 28), dtype=np.float64)
a = np.zeros(28, dtype=np.float64)
V = np.zeros((28, 1), dtype=np.float64)
skip = np.zeros((d, 1), dtype=np.float64)

biases = np.array([W[f"net{i}_bo"][0] for i in range(N)], dtype=np.float64)
coeff = biases.copy()
for t in range(3):
    for mask in range(N):
        if mask & (1 << t):
            coeff[mask] -= coeff[mask ^ (1 << t)]

# Invert the coefficient transform to certify the supplied bias table.
reconstructed = coeff.copy()
for t in range(3):
    for mask in range(N):
        if mask & (1 << t):
            reconstructed[mask] += reconstructed[mask ^ (1 << t)]
assert np.array_equal(reconstructed, biases)

offset = 0
off_route_bounds = []
source_arrays = []
for c in range(N):
    Ac = np.array(W[f"net{c}_W1"], dtype=np.float64, copy=True)
    ac = np.array(W[f"net{c}_b1"], dtype=np.float64, copy=True)
    Vc = np.array(W[f"net{c}_Wo"], dtype=np.float64, copy=True)
    source_arrays.extend([Ac, ac, Vc, np.asarray(W[f"net{c}_bo"])])

    upper = ac + np.maximum(Ac, 0).sum(axis=0)
    penalty = np.maximum(upper, 0) + 1.0
    bits = np.array([(c >> t) & 1 for t in range(3)], dtype=np.float64)

    delta_A = np.zeros_like(Ac)
    delta_A[selector, :] = (2.0 * bits[:, None] - 1.0) * penalty[None, :]
    delta_a = -bits.sum() * penalty

    # Symbolic cancellation on the selected subcube, not a forward evaluation.
    assert np.array_equal(delta_a + (bits[:, None] * delta_A[selector]).sum(axis=0),
                          np.zeros_like(ac))
    off_route_bounds.extend((upper - penalty).tolist())

    width = Ac.shape[1]
    A[:, offset:offset + width] = Ac + delta_A
    a[offset:offset + width] = ac + delta_a
    V[offset:offset + width] = Vc
    offset += width

bo = np.array([coeff[0]], dtype=np.float64)
for t, coordinate in enumerate(selector):
    skip[coordinate, 0] = coeff[1 << t]

# On Boolean inputs, ReLU(sum_{t in S} x_t - |S| + 1) is the conjunction of S.
for mask in range(N):
    if mask.bit_count() >= 2:
        coordinates = [selector[t] for t in range(3) if mask & (1 << t)]
        A[coordinates, offset] = 1.0
        a[offset] = 1.0 - len(coordinates)
        V[offset, 0] = coeff[mask]
        offset += 1

assert offset == 28
assert max(off_route_bounds) <= -1.0

tensors = {"W1": A, "b1": a, "Wo": V, "bo": bo, "skip": skip}
expected_shapes = {"W1": (8, 28), "b1": (28,), "Wo": (28, 1),
                   "bo": (1,), "skip": (8, 1)}
for name, value in tensors.items():
    assert value.shape == expected_shapes[name]
    assert value.dtype == np.float64 and np.isfinite(value).all()

np.savez("/work/answer.npz", **tensors)

all_arrays = source_arrays + list(tensors.values())
quarter_grid_residual = max(
    float(np.max(np.abs(4.0 * q - np.rint(4.0 * q)))) for q in all_arrays
)
print("Saved /work/answer.npz")
print("Largest off-route affine upper bound:", max(off_route_bounds))
print("Bias coefficients by subset mask:", coeff)
print("Bias reconstruction residual:", np.max(np.abs(reconstructed - biases)))
print("Largest quarter-grid residual:", quarter_grid_residual)
print("Largest absolute source/target weight:",
      max(float(np.max(np.abs(q))) for q in all_arrays))
