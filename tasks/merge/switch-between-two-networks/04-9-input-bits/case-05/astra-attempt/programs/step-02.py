# WHY: Construct selector-gated weights and certify routing using interval bounds and coefficient identities only.
import numpy as np
from pathlib import Path

s = int(np.asarray(W["selector_bit"]).reshape(-1)[0])
ld = np.longdouble
nonselector = np.arange(9) != s

AL = np.array(W["left_W1"], dtype=np.float64, copy=True)
AR = np.array(W["right_W1"], dtype=np.float64, copy=True)
bL = np.array(W["left_b1"], dtype=np.float64, copy=True)
bR = np.array(W["right_b1"], dtype=np.float64, copy=True)
oL = np.array(W["left_Wo"], dtype=np.float64, copy=True)
oR = np.array(W["right_Wo"], dtype=np.float64, copy=True)
cL = np.array(W["left_bo"], dtype=np.float64, copy=True)
cR = np.array(W["right_bo"], dtype=np.float64, copy=True)

UL = bL.astype(ld) + np.maximum(AL.astype(ld), 0).sum(axis=0)
UR = bR.astype(ld) + np.maximum(AR.astype(ld), 0).sum(axis=0)
ML = np.asarray(np.maximum(UL, 0) + 1, dtype=np.float64)
MR = np.asarray(np.maximum(UR, 0) + 1, dtype=np.float64)

W1 = np.concatenate((AL, AR), axis=1)
b1 = np.concatenate((bL, bR))
W1[s, :8] -= ML
W1[s, 8:] += MR
b1[8:] -= MR
Wo = np.concatenate((oL, oR), axis=0)
bo = cL.copy()
skip = np.zeros((9, 1), dtype=np.float64)
skip[s, 0] = cR[0] - cL[0]

# Conditional interval bounds certify that the unselected branch is zero.
T = W1.astype(ld)
B = b1.astype(ld)
left_off_upper = (
    B[:8] + T[s, :8] + np.maximum(T[nonselector, :8], 0).sum(axis=0)
)
right_off_upper = (
    B[8:] + np.maximum(T[nonselector, 8:], 0).sum(axis=0)
)
assert np.all(left_off_upper <= -1)
assert np.all(right_off_upper <= -1)

# Coefficient residuals certify equality of the selected branch.
left_delta = (
    np.abs(B[:8] - bL.astype(ld))
    + np.abs(T[nonselector, :8] - AL[nonselector].astype(ld)).sum(axis=0)
)
right_delta = (
    np.abs(B[8:] + T[s, 8:] - bR.astype(ld) - AR[s].astype(ld))
    + np.abs(T[nonselector, 8:] - AR[nonselector].astype(ld)).sum(axis=0)
)
left_error_bound = (
    np.sum(left_delta * np.abs(oL[:, 0].astype(ld)))
    + np.abs(ld(bo[0]) - ld(cL[0]))
)
right_error_bound = (
    np.sum(right_delta * np.abs(oR[:, 0].astype(ld)))
    + np.abs(ld(bo[0]) + ld(skip[s, 0]) - ld(cR[0]))
)
assert left_error_bound == 0 and right_error_bound == 0

tensors = dict(W1=W1, b1=b1, Wo=Wo, bo=bo, skip=skip)
assert all(a.dtype == np.float64 and np.all(np.isfinite(a))
           for a in tensors.values())

# Verify dyadic granularity and small magnitudes: Boolean forward arithmetic
# is exactly representable here, including hidden/output sums.
all_arrays = list(tensors.values()) + [AL, AR, bL, bR, oL, oR, cL, cR]
assert all(np.all(a * 4 == np.rint(a * 4)) for a in all_arrays)
assert all(np.max(np.abs(a)) < 32 for a in all_arrays)

Path("/work").mkdir(exist_ok=True)
np.savez("/work/answer.npz", **tensors)
print("Left gate offsets:", ML)
print("Right gate offsets:", MR)
print("Left inactive upper bounds:", left_off_upper)
print("Right inactive upper bounds:", right_off_upper)
print("Selected-branch error bounds:", left_error_bound, right_error_bound)
print("Quarter-grid and magnitude checks passed; saved /work/answer.npz")
