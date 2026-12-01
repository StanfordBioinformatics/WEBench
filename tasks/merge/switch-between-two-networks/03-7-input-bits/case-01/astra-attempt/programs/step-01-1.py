# WHY: Construct selector-gated hidden banks and certify them using affine
# bounds over both selector subdomains; no input-specific activations are computed.
import os
import numpy as np

L = np.array(W["left_W1"], dtype=np.float64, copy=True)
lb = np.array(W["left_b1"], dtype=np.float64, copy=True)
lv = np.array(W["left_Wo"], dtype=np.float64, copy=True)
lo = np.array(W["left_bo"], dtype=np.float64, copy=True)
R = np.array(W["right_W1"], dtype=np.float64, copy=True)
rb = np.array(W["right_b1"], dtype=np.float64, copy=True)
rv = np.array(W["right_Wo"], dtype=np.float64, copy=True)
ro = np.array(W["right_bo"], dtype=np.float64, copy=True)

selector_value = np.asarray(W["selector_bit"]).reshape(-1)[0]
s = int(selector_value)
assert selector_value == s and 0 <= s < 7
assert L.shape == R.shape == (7, 6)
other = np.arange(7) != s
ld = np.longdouble

# Upper bounds on original affine terms where their banks must be OFF.
left_off_bound = (
    lb.astype(ld) + L[s].astype(ld)
    + np.maximum(L[other].astype(ld), 0).sum(axis=0)
)
right_off_bound = (
    rb.astype(ld)
    + np.maximum(R[other].astype(ld), 0).sum(axis=0)
)
ML = np.asarray(np.maximum(left_off_bound, 0) + 1, dtype=np.float64)
MR = np.asarray(np.maximum(right_off_bound, 0) + 1, dtype=np.float64)

# Left: z -> z - ML*s. Right: z -> z - MR*(1-s).
Lg = L.copy()
Rg = R.copy()
lbg = lb.copy()
rbg = rb.copy()
Lg[s] -= ML
Rg[s] += MR
rbg -= MR

W1 = np.concatenate((Lg, Rg), axis=1)
b1 = np.concatenate((lbg, rbg))
Wo = np.concatenate((lv, rv), axis=0)
bo = lo.copy()
skip = np.zeros((7, 1), dtype=np.float64)
skip[s, 0] = ro[0] - lo[0]

# Bounds below concern coefficients and entire subdomains, not evaluated inputs.
left_gated_upper = (
    lbg.astype(ld) + Lg[s].astype(ld)
    + np.maximum(Lg[other].astype(ld), 0).sum(axis=0)
)
right_gated_upper = (
    rbg.astype(ld)
    + np.maximum(Rg[other].astype(ld), 0).sum(axis=0)
)

# Conservative standard floating-point bounds for the stated operation graph.
eps = ld(np.finfo(np.float64).eps)
def gamma(n):
    return n * eps / (1 - n * eps)

def numerical_bounds(A, b, V, c, S=None):
    A, b, V, c = [np.asarray(a, dtype=ld) for a in (A, b, V, c)]
    magnitude = np.abs(A).sum(axis=0) + np.abs(b)
    pre_error = gamma(A.shape[0] + 2) * magnitude
    weighted_hidden_bound = np.sum(
        (magnitude + pre_error) * np.abs(V[:, 0])
    )
    output_magnitude = weighted_hidden_bound + abs(c[0])
    output_rounding = gamma(A.shape[1] + 2) * output_magnitude
    error = np.sum(pre_error * np.abs(V[:, 0])) + output_rounding
    if S is not None:
        skip_magnitude = np.abs(np.asarray(S, dtype=ld)).sum()
        skip_error = gamma(A.shape[0] + 2) * skip_magnitude
        error += skip_error + eps * (
            output_magnitude + output_rounding
            + skip_magnitude + skip_error
        )
    return pre_error, error

target_pre_error, target_output_error = numerical_bounds(W1, b1, Wo, bo, skip)
_, left_output_error = numerical_bounds(L, lb, lv, lo)
_, right_output_error = numerical_bounds(R, rb, rv, ro)

assert np.all(left_gated_upper + target_pre_error[:6] < 0)
assert np.all(right_gated_upper + target_pre_error[6:] < 0)

# Active left coefficients are unchanged. On selector=1, bound any
# coefficient-storage discrepancy in the active right bank using ReLU's
# 1-Lipschitz property.
assert np.array_equal(Lg[other], L[other])
assert np.array_equal(lbg, lb)
assert np.array_equal(Rg[other], R[other])
right_active_residual = (
    Rg[s].astype(ld) - R[s].astype(ld)
    + rbg.astype(ld) - rb.astype(ld)
)
right_bias_residual = (
    ld(bo[0]) + ld(skip[s, 0]) - ld(ro[0])
)
right_algebraic_error = (
    np.sum(np.abs(right_active_residual) * np.abs(rv[:, 0].astype(ld)))
    + abs(right_bias_residual)
)
left_total_bound = target_output_error + left_output_error
right_total_bound = (
    right_algebraic_error + target_output_error + right_output_error
)
assert max(left_total_bound, right_total_bound) < ld("1e-7")

tensors = dict(W1=W1, b1=b1, Wo=Wo, bo=bo, skip=skip)
assert all(a.dtype == np.float64 and np.isfinite(a).all()
           for a in tensors.values())
os.makedirs("/work", exist_ok=True)
np.savez("/work/answer.npz", **tensors)

print("selector_bit:", s)
print("Left inactive-bank upper bounds:", left_gated_upper)
print("Right inactive-bank upper bounds:", right_gated_upper)
print("All-domain left error bound:", float(left_total_bound))
print("All-domain right error bound:", float(right_total_bound))
print("Saved /work/answer.npz")
