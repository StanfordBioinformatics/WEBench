# WHY: Construct analytic selector gates and certify their identities and bounds directly from weights.
import numpy as np
from fractions import Fraction
from pathlib import Path

Path("/work").mkdir(exist_ok=True)
s = int(W["selector_bit"][0])
L = np.array(W["left_W1"], dtype=np.float64, copy=True)
R = np.array(W["right_W1"], dtype=np.float64, copy=True)
lb = np.array(W["left_b1"], dtype=np.float64, copy=True)
rb = np.array(W["right_b1"], dtype=np.float64, copy=True)
d, hl = L.shape
hr = R.shape[1]
other = np.arange(d) != s

right_active_bias = rb + R[s]
UL = lb + np.maximum(L[other], 0).sum(axis=0)
UR = right_active_bias + np.maximum(R[other], 0).sum(axis=0)
ML = np.maximum(UL, 0) + 1.0
MR = np.maximum(UR, 0) + 1.0

A = np.concatenate((L, R), axis=1)
A[s, :hl] = -ML
A[s, hl:] = MR
b = np.concatenate((lb, right_active_bias - MR))
O = np.concatenate((W["left_Wo"], W["right_Wo"]), axis=0).astype(np.float64)
bo = np.array(W["left_bo"], dtype=np.float64, copy=True)
skip = np.zeros((d, 1), dtype=np.float64)
skip[s, 0] = W["right_bo"][0] - bo[0]

F = lambda v: Fraction.from_float(float(v))
off_bounds = {}
for side, start, width, active in (("left", 0, hl, 0), ("right", hl, hr, 1)):
    srcA, srcb = W[side + "_W1"], W[side + "_b1"]
    bounds = []
    for j in range(width):
        t = start + j
        assert all(F(A[k, t]) == F(srcA[k, j]) for k in range(d) if k != s)
        assert F(b[t]) + active * F(A[s, t]) == F(srcb[j]) + active * F(srcA[s, j])
        assert F(O[t, 0]) == F(W[side + "_Wo"][j, 0])
        off_upper = F(b[t]) + (1-active) * F(A[s, t])
        off_upper += sum(max(F(A[k, t]), Fraction(0)) for k in range(d) if k != s)
        assert off_upper <= -1
        bounds.append(str(off_upper))
    off_bounds[side] = bounds

assert F(bo[0]) == F(W["left_bo"][0])
assert F(bo[0]) + F(skip[s, 0]) == F(W["right_bo"][0])
assert np.all(skip[other] == 0)

# Certify exact floating-point arithmetic through quarter-grid coefficients
# and conservative absolute intermediate bounds over the entire Boolean domain.
nets = [
    ("left", L, lb, W["left_Wo"], W["left_bo"], np.zeros((d, 1))),
    ("right", R, rb, W["right_Wo"], W["right_bo"], np.zeros((d, 1))),
    ("target", A, b, O, bo, skip),
]
for name, wa, ba, wo, ob, sk in nets:
    arrays = (wa, ba, wo, ob, sk)
    assert all(np.all(np.isfinite(v)) and np.all(4*v == np.rint(4*v)) for v in arrays)
    a4, b4, o4, ob4, sk4 = [np.rint(4*v).astype(np.int64) for v in arrays]
    pre_bound4 = np.abs(a4).sum(axis=0) + np.abs(b4)
    out_bound16 = int((pre_bound4 * np.abs(o4[:, 0])).sum()
                      + 4*np.abs(ob4).sum() + 4*np.abs(sk4).sum())
    assert int(pre_bound4.max()) < 2**53 and out_bound16 < 2**53
    print(name, "maximum absolute preactivation bound x4:", int(pre_bound4.max()),
          "absolute output/intermediate bound x16:", out_bound16)

np.savez("/work/answer.npz", W1=A, b1=b, Wo=O, bo=bo, skip=skip)
print("Exact wrong-branch upper bounds:", off_bounds)
print("Saved /work/answer.npz; all algebraic and exact-arithmetic certificates passed.")

# Prepare a small EXECUTE-only sanity check; no network is evaluated here.
X = np.zeros((5, d), dtype=np.float64)
X[1] = 1
X[2, s] = 1
X[3] = 1
X[3, s] = 0
X[4, ::2] = 1
np.save("/work/probe_inputs.npy", X)
