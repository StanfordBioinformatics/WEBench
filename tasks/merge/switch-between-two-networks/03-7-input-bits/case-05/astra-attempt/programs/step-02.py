# WHY: Construct the analytic selector-gated merge and verify its weight identities
# and domain-wide upper bounds, without evaluating any network.
import numpy as np

k = int(np.asarray(W["selector_bit"]).item())
LW = np.array(W["left_W1"], dtype=np.float64, copy=True)
Lb = np.array(W["left_b1"], dtype=np.float64, copy=True)
RW = np.array(W["right_W1"], dtype=np.float64, copy=True)
Rb = np.array(W["right_b1"], dtype=np.float64, copy=True)
d, hl = LW.shape
hr = RW.shape[1]
other = np.arange(d) != k

# Exact affine upper bounds over the respective inactive selector regions.
UL = Lb + LW[k] + np.maximum(LW[other], 0.0).sum(axis=0)
UR = Rb + np.maximum(RW[other], 0.0).sum(axis=0)
ML = np.maximum(UL, 0.0) + 1.0
MR = np.maximum(UR, 0.0) + 1.0

GL = LW.copy()
GR = RW.copy()
GL[k] -= ML
GR[k] += MR
gbL = Lb.copy()
gbR = Rb - MR

bo = np.array(W["left_bo"], dtype=np.float64, copy=True)
skip = np.zeros((d, 1), dtype=np.float64)
skip[k] = np.asarray(W["right_bo"]) - bo

answer = {
    "W1": np.concatenate((GL, GR), axis=1),
    "b1": np.concatenate((gbL, gbR)),
    "Wo": np.concatenate((W["left_Wo"], W["right_Wo"]), axis=0).astype(np.float64),
    "bo": bo,
    "skip": skip,
}

# Verify active-branch affine identities entirely from weights.
assert np.array_equal(GL[other], LW[other])
assert np.array_equal(gbL, Lb)
assert np.array_equal(GR[other], RW[other])
assert np.array_equal(gbR + GR[k], Rb + RW[k])
assert np.array_equal(bo + skip[k], W["right_bo"])

# Verify inactive-region upper bounds directly from the constructed weights.
left_off_upper = gbL + GL[k] + np.maximum(GL[other], 0.0).sum(axis=0)
right_off_upper = gbR + np.maximum(GR[other], 0.0).sum(axis=0)
assert np.all(left_off_upper <= -1.0)
assert np.all(right_off_upper <= -1.0)

# All source and target coefficients are small quarter-integers.
# Boolean affine sums and output products therefore remain exactly
# representable in float64 (output products are multiples of 1/16).
for name in ("left_W1", "left_b1", "left_Wo", "left_bo",
             "right_W1", "right_b1", "right_Wo", "right_bo"):
    a = np.asarray(W[name])
    assert np.all(4.0 * a == np.rint(4.0 * a))
    assert np.max(np.abs(a)) < 16.0
for a in answer.values():
    assert a.dtype == np.float64
    assert np.all(4.0 * a == np.rint(4.0 * a))
    assert np.max(np.abs(a)) < 16.0

np.savez("/work/answer.npz", **answer)
print("Left inactive-region upper bounds:", left_off_upper)
print("Right inactive-region upper bounds:", right_off_upper)
print("Active-branch and output-bias identities: exact")
print("Small quarter-integer coefficient checks: passed")
print("Saved /work/answer.npz")
