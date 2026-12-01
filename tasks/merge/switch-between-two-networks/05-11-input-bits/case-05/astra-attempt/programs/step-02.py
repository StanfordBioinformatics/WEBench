# WHY: construction-and-certificate: build selector gates from affine upper bounds and certify branch preservation.
import os
import numpy as np

os.makedirs("/work", exist_ok=True)
L = np.array(W["left_W1"], dtype=np.float64, copy=True)
R = np.array(W["right_W1"], dtype=np.float64, copy=True)
lb = np.array(W["left_b1"], dtype=np.float64, copy=True)
rb = np.array(W["right_b1"], dtype=np.float64, copy=True)
lo = np.array(W["left_Wo"], dtype=np.float64, copy=True)
ro = np.array(W["right_Wo"], dtype=np.float64, copy=True)
lbo = np.array(W["left_bo"], dtype=np.float64, copy=True)
rbo = np.array(W["right_bo"], dtype=np.float64, copy=True)
s_raw = float(np.asarray(W["selector_bit"]).item())
s = int(s_raw)
d, hl = L.shape
hr = R.shape[1]
assert s_raw == s and 0 <= s < d
other = np.arange(d) != s

# Universal affine upper bounds on the branches to be disabled.
upper_left_at_one = lb + L[s, :] + np.maximum(L[other, :], 0).sum(axis=0)
upper_right_at_zero = rb + np.maximum(R[other, :], 0).sum(axis=0)
ML = np.maximum(upper_left_at_one, 0) + 1.0
MR = np.maximum(upper_right_at_zero, 0) + 1.0

W1 = np.concatenate([L, R], axis=1)
W1[s, :hl] -= ML
W1[s, hl:] += MR
b1 = np.concatenate([lb, rb - MR])
Wo = np.concatenate([lo, ro], axis=0)
bo = lbo.copy()
skip = np.zeros((d, 1), dtype=np.float64)
skip[s, :] = rbo - lbo

# Certify each inactive block is strictly negative over its entire branch.
left_off_upper = (
    b1[:hl] + W1[s, :hl]
    + np.maximum(W1[other, :hl], 0).sum(axis=0)
)
right_off_upper = (
    b1[hl:] + np.maximum(W1[other, hl:], 0).sum(axis=0)
)
assert np.all(left_off_upper <= -1.0)
assert np.all(right_off_upper <= -1.0)

# Affine-coefficient identities certify the active branches.
assert np.array_equal(W1[other, :hl], L[other, :])
assert np.array_equal(b1[:hl], lb)
assert np.array_equal(W1[other, hl:], R[other, :])
assert np.array_equal(b1[hl:] + W1[s, hl:], rb + R[s, :])
assert np.array_equal(Wo[:hl], lo)
assert np.array_equal(Wo[hl:], ro)
assert np.array_equal(bo, lbo)
assert np.array_equal(bo + skip[s, :], rbo)
assert np.all(skip[other, :] == 0)

answer = dict(W1=W1, b1=b1, Wo=Wo, bo=bo, skip=skip)
source_arrays = [L, R, lb, rb, lo, ro, lbo, rbo]
all_arrays = source_arrays + list(answer.values())
assert all(np.all(np.isfinite(a)) for a in all_arrays)

# Quarter-grid coefficients and small absolute-sum bounds certify exact
# float64 arithmetic: preactivations are quarters, outputs are sixteenths.
quarter_grid = all(np.all(a * 4 == np.rint(a * 4)) for a in all_arrays)
assert quarter_grid

def arithmetic_bounds(A, b, out, bias, sk):
    affine_abs_sum = np.abs(A).sum(axis=0) + np.abs(b)
    output_abs_sum = (
        affine_abs_sum @ np.abs(out)
        + np.abs(bias) + np.abs(sk).sum(axis=0)
    )
    return float(affine_abs_sum.max()), float(output_abs_sum.max())

bounds = {
    "left": arithmetic_bounds(L, lb, lo, lbo, np.zeros((d, 1))),
    "right": arithmetic_bounds(R, rb, ro, rbo, np.zeros((d, 1))),
    "target": arithmetic_bounds(W1, b1, Wo, bo, skip),
}
assert all(h < 2**49 and y < 2**49 for h, y in bounds.values())

np.savez("/work/answer.npz", **answer)
print("Saved /work/answer.npz")
print("Inactive-left upper bounds:", left_off_upper.tolist())
print("Inactive-right upper bounds:", right_off_upper.tolist())
print("Active-branch coefficient identities: passed")
print("Quarter-grid exact-arithmetic certificate:", quarter_grid)
print("Absolute-sum bounds (affine, output):", bounds)
print("Shapes:", {k: a.shape for k, a in answer.items()})
