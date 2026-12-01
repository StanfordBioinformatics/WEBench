# WHY: Compute whole-box interval bounds and algebraic head-dominance certificates,
# without evaluating either network at specific inputs.
import numpy as np
S = np.load("/work/source_arrays.npz")
W1, b1 = S["src_W1"], S["src_b1"]
W2, b2 = S["src_W2"], S["src_b2"]
lo, hi = S["box_lo"], S["box_hi"]

def affine_bounds(M, b, low, high):
    pos, neg = np.maximum(M, 0), np.minimum(M, 0)
    return pos @ low + neg @ high + b, pos @ high + neg @ low + b

tlo, thi = affine_bounds(W1, b1, lo, hi)
hlo, hhi = np.maximum(tlo, 0), np.maximum(thi, 0)
qlo, qhi = affine_bounds(W2, b2, hlo, hhi)
print("First-layer preactivation intervals:\n", np.column_stack([tlo, thi]))
print("Second-layer preactivation intervals:\n", np.column_stack([qlo, qhi]))
assert qlo[2] > 0 and qlo[5] > 0
assert np.array_equal(W2[1], -W2[4]) and b2[1] == -b2[4]

# Let q denote the second-layer preactivation vector.
# y_j = r_j + relu(p_j), with
# r = [79-2q2, 74-2q2+q4/4, 88+2q2-q5/2],
# p = [2q0, -q4, q3].
# Head channels [0, p, -3r-p] work when the third channel is dominated.
r0_min = 79 - 2*qhi[2]
base1_min = 74 - 2*qhi[2]
r2_min = 88 + 2*qlo[2] - 0.5*qhi[5]
margins = np.array([
    3*r0_min + min(2*qlo[0], 0),
    3*base1_min - 0.25*max(qhi[4], 0),
    3*r2_min + min(qlo[3], 0),
])
print("Conservative head dominance margins:", margins)
assert np.all(margins > 0)

eps = 2.0**-44
delta = eps * np.maximum(np.abs(lo), np.abs(hi))**2
lipschitz = np.abs(S["src_V"]) @ np.abs(W2) @ np.abs(W1)
error_bound = lipschitz @ delta
print("Coordinate perturbation bounds:", delta)
print("Absolute output error bounds from softsign, in exact arithmetic:", error_bound)
print("Triangle argument absolute upper bound:", np.max(np.maximum(-tlo, thi))/128)
assert np.max(error_bound) < 1e-8
np.savez("/work/conversion_bounds.npz",
         tlo=tlo, thi=thi, qlo=qlo, qhi=qhi,
         dominance_margins=margins, softsign_error_bound=error_bound)
