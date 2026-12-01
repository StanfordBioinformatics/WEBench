# WHY: Merge by selector gating and certify coefficient-derived error bounds,
# without evaluating any network on inputs.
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

sv = np.asarray(W["selector_bit"]).reshape(-1)[0]
s = int(sv)
assert sv == s and 0 <= s < 7
other = np.arange(7) != s
ld = np.longdouble

# Affine upper bounds over the complete subdomains where banks must be off.
UL = (lb.astype(ld) + L[s].astype(ld)
      + np.maximum(L[other].astype(ld), 0).sum(axis=0))
UR = (rb.astype(ld)
      + np.maximum(R[other].astype(ld), 0).sum(axis=0))
ML = np.asarray(np.maximum(UL, 0) + 1, dtype=np.float64)
MR = np.asarray(np.maximum(UR, 0) + 1, dtype=np.float64)

# Left z becomes z-ML*s; right z becomes z-MR*(1-s).
Lg, Rg = L.copy(), R.copy()
lbg, rbg = lb.copy(), rb.copy()
Lg[s] -= ML
Rg[s] += MR
rbg -= MR

W1 = np.concatenate((Lg, Rg), axis=1)
b1 = np.concatenate((lbg, rbg))
Wo = np.concatenate((lv, rv), axis=0)
bo = lo.copy()
skip = np.zeros((7, 1), dtype=np.float64)
skip[s, 0] = ro[0] - lo[0]

left_off = (lbg.astype(ld) + Lg[s].astype(ld)
            + np.maximum(Lg[other].astype(ld), 0).sum(axis=0))
right_off = (rbg.astype(ld)
             + np.maximum(Rg[other].astype(ld), 0).sum(axis=0))

# Conservative roundoff bounds using only coefficient magnitudes.
eps = ld(np.finfo(np.float64).eps)
def gamma(n):
    return n * eps / (1 - n * eps)

def rounding_bounds(A, b, V, c, S=None):
    A, b, V, c = [np.asarray(a, dtype=ld) for a in (A, b, V, c)]
    magnitude = np.abs(A).sum(axis=0) + np.abs(b)
    pre_error = gamma(A.shape[0] + 2) * magnitude
    weighted_bound = np.sum((magnitude + pre_error) * np.abs(V[:, 0]))
    output_magnitude = weighted_bound + abs(c[0])
    output_rounding = gamma(A.shape[1] + 2) * output_magnitude
    error = np.sum(pre_error * np.abs(V[:, 0])) + output_rounding
    if S is not None:
        skip_magnitude = np.abs(np.asarray(S, dtype=ld)).sum()
        skip_error = gamma(A.shape[0] + 2) * skip_magnitude
        error += skip_error + eps * (
            output_magnitude + output_rounding
            + skip_magnitude + skip_error)
    return pre_error, error

target_pre, target_error = rounding_bounds(W1, b1, Wo, bo, skip)
_, left_error = rounding_bounds(L, lb, lv, lo)
_, right_error = rounding_bounds(R, rb, rv, ro)
assert np.all(left_off + target_pre[:6] < 0)
assert np.all(right_off + target_pre[6:] < 0)

assert np.array_equal(Lg[other], L[other])
assert np.array_equal(lbg, lb)
assert np.array_equal(Rg[other], R[other])

# ReLU's 1-Lipschitz property bounds active-slice coefficient roundoff.
right_residual = (
    Rg[s].astype(ld) - R[s].astype(ld)
    + rbg.astype(ld) - rb.astype(ld))
bias_residual = ld(bo[0]) + ld(skip[s, 0]) - ld(ro[0])
algebraic_error = (
    np.sum(np.abs(right_residual) * np.abs(rv[:, 0].astype(ld)))
    + abs(bias_residual))
left_total = target_error + left_error
right_total = algebraic_error + target_error + right_error
assert max(left_total, right_total) < ld("1e-7")

tensors = dict(W1=W1, b1=b1, Wo=Wo, bo=bo, skip=skip)
assert all(a.dtype == np.float64 and np.isfinite(a).all()
           for a in tensors.values())
os.makedirs("/work", exist_ok=True)
np.savez("/work/answer.npz", **tensors)

print("selector_bit:", s)
print("Left inactive-bank upper bounds:", left_off)
print("Right inactive-bank upper bounds:", right_off)
print("All-domain left error bound:", float(left_total))
print("All-domain right error bound:", float(right_total))
print("Saved /work/answer.npz")
