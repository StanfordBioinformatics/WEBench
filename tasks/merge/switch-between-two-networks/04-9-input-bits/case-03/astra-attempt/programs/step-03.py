# WHY: Construct analytic selector gates using domain-wide preactivation bounds, and certify weight identities without evaluating networks.
import numpy as np
from pathlib import Path

k = int(np.asarray(W["selector_bit"]).item())
L = np.array(W["left_W1"], dtype=np.float64, copy=True)
R = np.array(W["right_W1"], dtype=np.float64, copy=True)
lb = np.array(W["left_b1"], dtype=np.float64, copy=True)
rb = np.array(W["right_b1"], dtype=np.float64, copy=True)
lbo = np.array(W["left_bo"], dtype=np.float64, copy=True)
rbo = np.array(W["right_bo"], dtype=np.float64, copy=True)
other = np.arange(9) != k

# Exact box maxima of affine preactivations on the inactive selector slices.
upper_left = lb + L[k, :] + np.maximum(L[other, :], 0).sum(axis=0)
upper_right = rb + np.maximum(R[other, :], 0).sum(axis=0)
ML = np.maximum(upper_left, 0) + 1.0
MR = np.maximum(upper_right, 0) + 1.0

Lg = L.copy()
Rg = R.copy()
Lg[k, :] -= ML
Rg[k, :] += MR
rbg = rb - MR

W1 = np.concatenate((Lg, Rg), axis=1)
b1 = np.concatenate((lb, rbg))
Wo = np.concatenate((W["left_Wo"], W["right_Wo"]), axis=0).astype(np.float64)
bo = lbo.copy()
skip = np.zeros((9, 1), dtype=np.float64)
skip[k, 0] = (rbo - lbo).item()

# Certificates computed entirely from weights, not from input evaluations.
inactive_left_bound = lb + Lg[k, :] + np.maximum(Lg[other, :], 0).sum(axis=0)
inactive_right_bound = rbg + np.maximum(Rg[other, :], 0).sum(axis=0)
right_active_identity_error = np.max(np.abs((Rg[k, :] + rbg) - (R[k, :] + rb)))

assert np.all(inactive_left_bound <= -1.0)
assert np.all(inactive_right_bound <= -1.0)
assert np.array_equal(Lg[other, :], L[other, :])
assert np.array_equal(Rg[other, :], R[other, :])
assert right_active_identity_error == 0.0
assert np.array_equal(bo + skip[k, :], rbo)

Path("/work").mkdir(exist_ok=True)
np.savez("/work/answer.npz", W1=W1, b1=b1, Wo=Wo, bo=bo, skip=skip)

print("Left inactive upper bounds:", inactive_left_bound)
print("Right inactive upper bounds:", inactive_right_bound)
print("Right active-slice coefficient identity error:", right_active_identity_error)
print("Output bias routing identity: exact")
print("All source weights on quarter grid:",
      all(np.array_equal(np.asarray(W[n]) * 4, np.rint(np.asarray(W[n]) * 4))
          for n in ("left_W1", "left_b1", "left_Wo", "left_bo",
                    "right_W1", "right_b1", "right_Wo", "right_bo")))
print("Saved /work/answer.npz")
