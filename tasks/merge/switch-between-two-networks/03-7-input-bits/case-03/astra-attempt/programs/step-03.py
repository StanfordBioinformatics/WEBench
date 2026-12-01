# WHY: Construct selector-gated weights from domain bounds and verify coefficient identities, without running networks.
import numpy as np
from pathlib import Path

L = np.array(W["left_W1"], dtype=np.float64, copy=True)
R = np.array(W["right_W1"], dtype=np.float64, copy=True)
lb = np.array(W["left_b1"], dtype=np.float64, copy=True)
rb = np.array(W["right_b1"], dtype=np.float64, copy=True)
lo = np.array(W["left_Wo"], dtype=np.float64, copy=True)
ro = np.array(W["right_Wo"], dtype=np.float64, copy=True)
lbo = np.array(W["left_bo"], dtype=np.float64, copy=True)
rbo = np.array(W["right_bo"], dtype=np.float64, copy=True)
selector = float(np.asarray(W["selector_bit"]).item())
s = int(selector)
assert selector == s and 0 <= s < 7

UL = lb + np.maximum(L, 0.0).sum(axis=0)
UR = rb + np.maximum(R, 0.0).sum(axis=0)
ML = np.maximum(UL, 0.0) + 1.0
MR = np.maximum(UR, 0.0) + 1.0

Lg = L.copy()
Rg = R.copy()
Lg[s, :] -= ML
Rg[s, :] += MR
rbg = rb - MR

other = np.arange(7) != s
# Linear bounds on whole inactive-selector slices of the domain.
left_inactive_bound = lb + Lg[s, :] + np.maximum(Lg[other, :], 0.0).sum(axis=0)
right_inactive_bound = rbg + np.maximum(Rg[other, :], 0.0).sum(axis=0)
assert np.all(left_inactive_bound <= -1.0)
assert np.all(right_inactive_bound <= -1.0)

# Active-branch affine coefficient identities.
np.testing.assert_array_equal(Lg[other, :], L[other, :])
np.testing.assert_array_equal(Rg[other, :], R[other, :])
np.testing.assert_array_equal(Rg[s, :] + rbg, R[s, :] + rb)

skip = np.zeros((7, 1), dtype=np.float64)
skip[s, :] = rbo - lbo
np.testing.assert_array_equal(lbo + skip[s, :], rbo)

target = {
    "W1": np.concatenate((Lg, Rg), axis=1),
    "b1": np.concatenate((lb, rbg)),
    "Wo": np.concatenate((lo, ro), axis=0),
    "bo": lbo,
    "skip": skip,
}
assert all(a.dtype == np.float64 for a in target.values())
assert sum(a.size for a in target.values()) == 116
Path("/work").mkdir(exist_ok=True)
np.savez("/work/answer.npz", **target)

print("Left full-domain upper bounds:", UL)
print("Right full-domain upper bounds:", UR)
print("Left inactive bounds:", left_inactive_bound)
print("Right inactive bounds:", right_inactive_bound)
print("Active-branch coefficient and output-bias identities: exact.")
print("Saved /work/answer.npz")
