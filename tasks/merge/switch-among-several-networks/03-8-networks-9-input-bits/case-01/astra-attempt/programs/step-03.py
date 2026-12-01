# WHY: Construct the merge analytically from weights, and verify bounds and bias-transform identities without running networks.
import numpy as np
from pathlib import Path

sel = np.asarray(W["selector_bits"], dtype=np.int64)
b = len(sel)
N = 1 << b
d = W["net0_W1"].shape[0]
width = sum(W[f"net{c}_W1"].shape[1] for c in range(N)) + N - b - 1
assert (d, width) == (9, 36)
assert len(set(sel.tolist())) == b

W1 = np.zeros((d, width), dtype=np.float64)
b1 = np.zeros(width, dtype=np.float64)
Wo = np.zeros((width, 1), dtype=np.float64)
skip = np.zeros((d, 1), dtype=np.float64)

offset = 0
off_bounds = []
for c in range(N):
    A = np.asarray(W[f"net{c}_W1"], dtype=np.float64)
    a = np.asarray(W[f"net{c}_b1"], dtype=np.float64)
    v = np.asarray(W[f"net{c}_Wo"], dtype=np.float64)
    h = A.shape[1]
    sl = slice(offset, offset + h)

    U = a + np.maximum(A, 0.0).sum(axis=0)
    M = np.maximum(U, 0.0) + 1.0
    off_bounds.extend((U - M).tolist())

    W1[:, sl] = A
    b1[sl] = a
    Wo[sl, :] = v
    for t, r in enumerate(sel):
        if (c >> t) & 1:
            W1[r, sl] += M
            b1[sl] -= M
        else:
            W1[r, sl] -= M
    offset += h

# Boolean-lattice Möbius transform, applied only to supplied bias weights.
source_bias = np.array([W[f"net{c}_bo"][0] for c in range(N)],
                       dtype=np.float64)
coeff = source_bias.copy()
for t in range(b):
    for mask in range(N):
        if mask & (1 << t):
            coeff[mask] -= coeff[mask ^ (1 << t)]

# Verify the inverse weight transform.
recovered = coeff.copy()
for t in range(b):
    for mask in range(N):
        if mask & (1 << t):
            recovered[mask] += recovered[mask ^ (1 << t)]
assert np.array_equal(recovered, source_bias)

bo = np.array([coeff[0]], dtype=np.float64)
for t, r in enumerate(sel):
    skip[r, 0] = coeff[1 << t]

# On Boolean inputs, ReLU(sum of k selected bits - (k-1)) is their conjunction.
for mask in range(1, N):
    k = mask.bit_count()
    if k < 2:
        continue
    for t, r in enumerate(sel):
        if mask & (1 << t):
            W1[r, offset] = 1.0
    b1[offset] = 1.0 - k
    Wo[offset, 0] = coeff[mask]
    offset += 1

assert offset == width
assert max(off_bounds) <= -1.0
tensors = dict(W1=W1, b1=b1, Wo=Wo, bo=bo, skip=skip)
assert all(a.dtype == np.float64 and np.isfinite(a).all()
           for a in tensors.values())

# Weight-only arithmetic bounds: quarter-grid parameters imply exact dyadic
# arithmetic here, with all possible intermediate magnitudes far below 2**49.
quarter_grid = all(np.array_equal(4.0*a, np.rint(4.0*a))
                   for a in tensors.values())
source_quarter_grid = all(
    np.array_equal(4.0*W[f"net{c}_{key}"], np.rint(4.0*W[f"net{c}_{key}"]))
    for c in range(N) for key in ("W1", "b1", "Wo", "bo")
)
pre_abs_bound = np.abs(b1) + np.abs(W1).sum(axis=0)
output_abs_bound = (
    abs(bo[0]) + pre_abs_bound @ np.abs(Wo[:, 0])
    + np.abs(skip).sum()
)
assert quarter_grid and source_quarter_grid
assert max(pre_abs_bound.max(), output_abs_bound) < 2**49

Path("/work").mkdir(parents=True, exist_ok=True)
np.savez("/work/answer.npz", **tensors)
print("Saved /work/answer.npz")
print("Nonmatching preactivation upper bound:", max(off_bounds))
print("Bias Möbius coefficients:", coeff)
print("Inverse bias transform: exact")
print("All source and target parameters on quarter grid:", True)
print("Weight-only absolute arithmetic bound:", output_abs_bound)
print("Tensor shapes:", {k: a.shape for k, a in tensors.items()})
