# WHY: Construct an analytic gated merge and certify it using weight-derived bounds, without evaluating networks.
import os
import numpy as np

d, b, N = 9, 3, 8
raw_selectors = np.asarray(W["selector_bits"]).reshape(-1)
selectors = raw_selectors.astype(int)
assert np.array_equal(raw_selectors, selectors)
assert len(selectors) == b and len(set(selectors.tolist())) == b
assert np.all((selectors >= 0) & (selectors < d))

W1 = np.zeros((d, 36), dtype=np.float64)
b1 = np.zeros(36, dtype=np.float64)
Wo = np.zeros((36, 1), dtype=np.float64)
skip = np.zeros((d, 1), dtype=np.float64)
biases = np.empty(N, dtype=np.float64)

source_arrays = []
penalties = []
inactive_upper_bounds = []
source_pre_bounds = []
source_output_bounds = []
offset = 0

for c in range(N):
    sw = np.asarray(W[f"net{c}_W1"], dtype=np.float64)
    sb = np.asarray(W[f"net{c}_b1"], dtype=np.float64)
    so = np.asarray(W[f"net{c}_Wo"], dtype=np.float64)
    ob = np.asarray(W[f"net{c}_bo"], dtype=np.float64)
    source_arrays.extend([sw, sb, so, ob])
    assert sw.shape == (9, 4) and sb.shape == (4,)
    assert so.shape == (4, 1) and ob.shape == (1,)
    bits = np.array([(c >> t) & 1 for t in range(b)], dtype=int)

    # Restrict the source affine forms to their assigned selector subcube.
    free_w = sw.copy()
    restricted_b = sb.copy()
    for t, s in enumerate(selectors):
        if bits[t]:
            restricted_b += sw[s, :]
        free_w[s, :] = 0.0

    # This is an interval bound over all remaining Boolean coordinates.
    upper = restricted_b + np.maximum(free_w, 0.0).sum(axis=0)
    M = np.maximum(upper, 0.0) + 1.0

    # Affine form: restricted_source - M * Hamming(selector, bits).
    routed_w = free_w.copy()
    for t, s in enumerate(selectors):
        routed_w[s, :] = (2 * bits[t] - 1) * M
    routed_b = restricted_b - int(bits.sum()) * M

    sl = slice(offset, offset + 4)
    W1[:, sl] = routed_w
    b1[sl] = routed_b
    Wo[sl, :] = so
    biases[c] = ob[0]
    offset += 4
    penalties.append(M)
    inactive_upper_bounds.append(upper - M)

    # Bounds only; no input rows or activations are computed.
    pbound = np.abs(sb) + np.abs(sw).sum(axis=0)
    source_pre_bounds.append(float(pbound.max()))
    source_output_bounds.append(float(pbound @ np.abs(so[:, 0]) + abs(ob[0])))

# Boolean Möbius transform of the supplied output-bias weights.
coeff = biases.copy()
for t in range(b):
    for mask in range(N):
        if mask & (1 << t):
            coeff[mask] -= coeff[mask ^ (1 << t)]

bo = np.array([coeff[0]], dtype=np.float64)
for t, s in enumerate(selectors):
    skip[s, 0] = coeff[1 << t]

# On Boolean selectors, ReLU(sum_{t in S} s_t - |S| + 1) = product_{t in S} s_t.
for mask in range(N):
    degree = mask.bit_count()
    if degree >= 2:
        for t, s in enumerate(selectors):
            if mask & (1 << t):
                W1[s, offset] = 1.0
        b1[offset] = 1.0 - degree
        Wo[offset, 0] = coeff[mask]
        offset += 1
assert offset == 36

# Verify the weight-level Möbius identity by its inverse transform.
recovered_biases = coeff.copy()
for t in range(b):
    for mask in range(N):
        if mask & (1 << t):
            recovered_biases[mask] += recovered_biases[mask ^ (1 << t)]
assert np.array_equal(recovered_biases, biases)

worst_inactive_upper = float(np.max(np.concatenate(inactive_upper_bounds)))
assert worst_inactive_upper <= -1.0

target = dict(W1=W1, b1=b1, Wo=Wo, bo=bo, skip=skip)
assert all(a.dtype == np.float64 and np.isfinite(a).all() for a in target.values())

# A quarter-grid plus small absolute accumulation bounds certifies exact
# float64 arithmetic on Boolean inputs (output products use a 1/16 grid).
all_arrays = source_arrays + list(target.values())
quarter_grid = all(np.array_equal(4.0 * a, np.rint(4.0 * a)) for a in all_arrays)
target_pre_bound = np.abs(b1) + np.abs(W1).sum(axis=0)
target_output_bound = float(
    target_pre_bound @ np.abs(Wo[:, 0]) + abs(bo[0]) + np.abs(skip).sum()
)
max_pre_bound = max(source_pre_bounds + [float(target_pre_bound.max())])
max_output_bound = max(source_output_bounds + [target_output_bound])
exact_dyadic_certificate = (
    quarter_grid
    and 4.0 * max_pre_bound < 2**50
    and 16.0 * max_output_bound < 2**50
)

os.makedirs("/work", exist_ok=True)
np.savez("/work/answer.npz", **target)
print("Saved /work/answer.npz")
print("Möbius coefficients:", coeff.tolist())
print("Penalty range:", float(np.min(penalties)), float(np.max(penalties)))
print("Worst inactive-unit upper bound:", worst_inactive_upper)
print("Absolute accumulation bounds:", max_pre_bound, max_output_bound)
print("Exact dyadic arithmetic certificate:", exact_dyadic_certificate)
