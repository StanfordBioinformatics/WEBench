# WHY: Build the merge analytically from weights and certify its routing bounds,
# bias decomposition, and exact-arithmetic conditions without running networks.
import os
import numpy as np

os.makedirs("/work", exist_ok=True)
selectors_raw = np.asarray(W["selector_bits"])
selectors = selectors_raw.astype(np.int64)
assert np.array_equal(selectors_raw, selectors)
assert len(set(selectors.tolist())) == len(selectors)

d = 9
b = len(selectors)
N = 1 << b
widths = [W[f"net{c}_W1"].shape[1] for c in range(N)]
H = sum(widths)
width = H + N - b - 1
assert width == 36
free = np.array([j for j in range(d) if j not in selectors], dtype=int)

out = {
    "W1": np.zeros((d, width), dtype=np.float64),
    "b1": np.zeros(width, dtype=np.float64),
    "Wo": np.zeros((width, 1), dtype=np.float64),
    "bo": np.zeros(1, dtype=np.float64),
    "skip": np.zeros((d, 1), dtype=np.float64),
}

source_biases = np.array(
    [W[f"net{c}_bo"][0] for c in range(N)], dtype=np.float64
)
beta = source_biases.copy()
for t in range(b):
    for mask in range(N):
        if mask & (1 << t):
            beta[mask] -= beta[mask ^ (1 << t)]

# Verify the bias transformation using its inverse, entirely on weight arrays.
reconstructed_biases = beta.copy()
for t in range(b):
    for mask in range(N):
        if mask & (1 << t):
            reconstructed_biases[mask] += reconstructed_biases[mask ^ (1 << t)]
assert np.array_equal(reconstructed_biases, source_biases)

offset = 0
upper_bounds = []
off_branch_bounds = []
for c, h in enumerate(widths):
    A = np.asarray(W[f"net{c}_W1"], dtype=np.float64)
    a = np.asarray(W[f"net{c}_b1"], dtype=np.float64)
    v = np.asarray(W[f"net{c}_Wo"], dtype=np.float64)

    # Interval upper bounds over the whole Boolean domain.
    U = a + np.maximum(A, 0.0).sum(axis=0)
    M = np.maximum(U, 0.0) + 1.0
    q = np.array([(c >> t) & 1 for t in range(b)], dtype=np.float64)

    gated_A = A.copy()
    gated_A[selectors, :] += (2.0 * q[:, None] - 1.0) * M[None, :]
    gated_a = a - q.sum() * M

    # Weight-difference identities certify unchanged matching-branch affines.
    delta_A = gated_A - A
    delta_a = gated_a - a
    assert np.array_equal(delta_A[free, :], np.zeros((len(free), h)))
    assert np.array_equal(
        delta_a + q @ delta_A[selectors, :], np.zeros(h)
    )
    # At least one selector mismatch subtracts at least M.
    assert np.all(U - M <= -1.0)

    sl = slice(offset, offset + h)
    out["W1"][:, sl] = gated_A
    out["b1"][sl] = gated_a
    out["Wo"][sl, :] = v
    offset += h
    upper_bounds.extend(U.tolist())
    off_branch_bounds.extend((U - M).tolist())

out["bo"][0] = beta[0]
for t, coordinate in enumerate(selectors):
    out["skip"][coordinate, 0] = beta[1 << t]

# For Boolean inputs, ReLU(sum_{t in S} x[s_t] - |S| + 1)
# is exactly the conjunction for S.
for mask in range(N):
    members = [t for t in range(b) if mask & (1 << t)]
    if len(members) < 2:
        continue
    out["W1"][selectors[members], offset] = 1.0
    out["b1"][offset] = 1.0 - len(members)
    out["Wo"][offset, 0] = beta[mask]
    offset += 1
assert offset == width

# Check dyadic coefficient grids and absolute-sum bounds. Together these
# certify exact float64 arithmetic on binary inputs for these small weights.
all_arrays = list(out.values())
for c in range(N):
    all_arrays.extend(
        np.asarray(W[f"net{c}_{name}"])
        for name in ("W1", "b1", "Wo", "bo")
    )
assert all(np.all(np.isfinite(a)) for a in all_arrays)
assert all(np.array_equal(4.0 * a, np.rint(4.0 * a)) for a in all_arrays)

def arithmetic_magnitude_bound(A, a, v, bias, skip=None):
    affine_bound = np.abs(a) + np.abs(A).sum(axis=0)
    output_bound = float(np.abs(bias).sum() +
                         np.sum(affine_bound[:, None] * np.abs(v)))
    if skip is not None:
        output_bound += float(np.abs(skip).sum())
    return max(float(affine_bound.max()), output_bound)

bounds = [arithmetic_magnitude_bound(
    out["W1"], out["b1"], out["Wo"], out["bo"], out["skip"]
)]
for c in range(N):
    bounds.append(arithmetic_magnitude_bound(
        W[f"net{c}_W1"], W[f"net{c}_b1"],
        W[f"net{c}_Wo"], W[f"net{c}_bo"]
    ))
assert max(bounds) < 2.0**45

assert sum(a.size for a in out.values()) == 406
np.savez("/work/answer.npz", **out)

print("BuildGateAndBias certificate:")
print("selector coordinates:", selectors.tolist())
print("source preactivation upper-bound range:",
      min(upper_bounds), max(upper_bounds))
print("uniform off-branch upper bound:", max(off_branch_bounds))
print("bias coefficients by subset mask:", beta.tolist())
print("quarter-grid certificate: passed")
print("absolute arithmetic magnitude bound:", max(bounds))
print("matching-branch weight identities: passed")
print("bias transform inverse identity: passed")
print("saved /work/answer.npz with 36 hidden units and 406 parameters")
print("No network forward evaluations performed.")
