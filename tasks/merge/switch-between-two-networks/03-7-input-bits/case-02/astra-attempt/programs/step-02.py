# WHY: Construct an analytic selector-gated merge and certify its affine identities and inactive-branch bounds from weights only.
import numpy as np
from fractions import Fraction

s = int(W["selector_bit"][0])
other = np.arange(7) != s
AL = np.array(W["left_W1"], dtype=np.float64, copy=True)
AR = np.array(W["right_W1"], dtype=np.float64, copy=True)
bL = np.array(W["left_b1"], dtype=np.float64, copy=True)
bR = np.array(W["right_b1"], dtype=np.float64, copy=True)

cR = bR + AR[s]
UL = bL + np.maximum(AL[other], 0.0).sum(axis=0)
UR = cR + np.maximum(AR[other], 0.0).sum(axis=0)
ML = np.maximum(UL, 0.0) + 1.0
MR = np.maximum(UR, 0.0) + 1.0

TL = AL.copy()
TR = AR.copy()
TL[s] = -ML
TR[s] = MR
tbL = bL.copy()
tbR = cR - MR

target = {
    "W1": np.concatenate([TL, TR], axis=1),
    "b1": np.concatenate([tbL, tbR]),
    "Wo": np.concatenate([W["left_Wo"], W["right_Wo"]], axis=0).astype(np.float64),
    "bo": np.array(W["left_bo"], dtype=np.float64, copy=True),
    "skip": np.zeros((7, 1), dtype=np.float64),
}
target["skip"][s, 0] = W["right_bo"][0] - W["left_bo"][0]

# Exact rational checks of coefficients and domain-wide affine upper bounds.
F = lambda value: Fraction.from_float(float(value))
left_off_bounds, right_off_bounds = [], []
for j in range(6):
    for i in np.flatnonzero(other):
        assert F(TL[i, j]) == F(AL[i, j])
        assert F(TR[i, j]) == F(AR[i, j])
    assert F(tbL[j]) == F(bL[j])
    assert F(tbR[j]) + F(TR[s, j]) == F(bR[j]) + F(AR[s, j])
    left_off = F(tbL[j]) + F(TL[s, j]) + sum(
        max(F(TL[i, j]), 0) for i in np.flatnonzero(other)
    )
    right_off = F(tbR[j]) + sum(
        max(F(TR[i, j]), 0) for i in np.flatnonzero(other)
    )
    assert left_off <= -1
    assert right_off <= -1
    left_off_bounds.append(float(left_off))
    right_off_bounds.append(float(right_off))

assert F(target["bo"][0]) == F(W["left_bo"][0])
assert F(target["bo"][0]) + F(target["skip"][s, 0]) == F(W["right_bo"][0])
assert np.array_equal(target["Wo"][:6], W["left_Wo"])
assert np.array_equal(target["Wo"][6:], W["right_Wo"])
assert all(a.dtype == np.float64 and np.isfinite(a).all() for a in target.values())

np.savez("/work/answer.npz", **target)
print("Saved /work/answer.npz")
print("Exact coefficient identities passed.")
print("Left inactive-branch upper bounds:", left_off_bounds)
print("Right inactive-branch upper bounds:", right_off_bounds)
