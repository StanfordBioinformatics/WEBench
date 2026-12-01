# WHY: build_and_certify — construct analytic routing gates and a Möbius
# expansion of the bias weights, then certify bounds without network evaluation.
import os
import numpy as np

s = np.asarray(W["selector_bits"], dtype=np.int64).reshape(-1)
assert len(s) == 3 and len(set(s.tolist())) == 3
assert np.all((0 <= s) & (s < 9))

Aout = np.zeros((9, 36), dtype=np.float64)
aout = np.zeros(36, dtype=np.float64)
vout = np.zeros((36, 1), dtype=np.float64)
skip = np.zeros((9, 1), dtype=np.float64)
beta = np.array([np.asarray(W[f"net{i}_bo"]).item() for i in range(8)],
                dtype=np.float64)

off_bounds = []
margins = []
source_arrays = []
for c in range(8):
    A = np.asarray(W[f"net{c}_W1"], dtype=np.float64)
    a = np.asarray(W[f"net{c}_b1"], dtype=np.float64)
    v = np.asarray(W[f"net{c}_Wo"], dtype=np.float64)
    source_arrays.extend([A, a, v])
    bits = np.array([(c >> t) & 1 for t in range(3)], dtype=np.int64)

    U = a + np.maximum(A, 0).sum(axis=0)
    M = np.maximum(U, 0) + 1.0
    gated_A = A.copy()
    for t, coordinate in enumerate(s):
        gated_A[coordinate, :] -= (1 - 2 * bits[t]) * M
    gated_a = a - int(bits.sum()) * M

    sl = slice(4*c, 4*c + 4)
    Aout[:, sl] = gated_A
    aout[sl] = gated_a
    vout[sl, :] = v
    off_bounds.extend((U - M).tolist())
    margins.extend(M.tolist())

# Möbius transform operates only on the supplied output-bias weights.
coeff = beta.copy()
for t in range(3):
    for mask in range(8):
        if mask & (1 << t):
            coeff[mask] -= coeff[mask ^ (1 << t)]

bo = np.array([coeff[0]], dtype=np.float64)
for t, coordinate in enumerate(s):
    skip[coordinate, 0] = coeff[1 << t]

j = 32
for mask in range(8):
    if mask.bit_count() >= 2:
        for t, coordinate in enumerate(s):
            if mask & (1 << t):
                Aout[coordinate, j] = 1.0
        aout[j] = 1.0 - mask.bit_count()
        vout[j, 0] = coeff[mask]
        j += 1
assert j == 36

# Inverse transform checks the bias-weight decomposition, not network behavior.
reconstructed_beta = coeff.copy()
for t in range(3):
    for mask in range(8):
        if mask & (1 << t):
            reconstructed_beta[mask] += reconstructed_beta[mask ^ (1 << t)]
assert np.array_equal(reconstructed_beta, beta)
assert max(off_bounds) <= -1.0

tensors = dict(W1=Aout, b1=aout, Wo=vout, bo=bo, skip=skip)
all_arrays = source_arrays + [beta] + list(tensors.values())
assert all(np.isfinite(a).all() for a in all_arrays)
quarter_grid = all(np.array_equal(4*a, np.rint(4*a)) for a in all_arrays)
assert quarter_grid

# Conservative arithmetic-magnitude bound for exact dyadic evaluation.
hidden_abs_bound = np.abs(aout) + np.abs(Aout).sum(axis=0)
output_abs_bound = (
    hidden_abs_bound @ np.abs(vout[:, 0])
    + np.abs(bo).sum() + np.abs(skip).sum()
)
assert 16 * max(float(hidden_abs_bound.max()), float(output_abs_bound)) < 2**53

os.makedirs("/work", exist_ok=True)
np.savez("/work/answer.npz", **tensors)
print("Saved /work/answer.npz")
print("Gate penalties range:", min(margins), max(margins))
print("Largest certified off-route preactivation bound:", max(off_bounds))
print("Bias Möbius coefficients:", coeff.tolist())
print("Bias-weight reconstruction: exact")
print("All source and target parameters lie on quarter grid:", quarter_grid)
print("Conservative target arithmetic magnitude bound:", float(output_abs_bound))
print("No network evaluations performed.")
