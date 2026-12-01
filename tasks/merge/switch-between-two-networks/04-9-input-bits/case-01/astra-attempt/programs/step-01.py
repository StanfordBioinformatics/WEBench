# WHY: BUILD uses Boolean-domain preactivation bounds to gate the source
# hidden units analytically, without evaluating either network on any input.
import numpy as np
import os

L = np.asarray(W["left_W1"], dtype=np.float64)
R = np.asarray(W["right_W1"], dtype=np.float64)
lb = np.asarray(W["left_b1"], dtype=np.float64)
rb = np.asarray(W["right_b1"], dtype=np.float64)
lo = np.asarray(W["left_Wo"], dtype=np.float64)
ro = np.asarray(W["right_Wo"], dtype=np.float64)
lbo = np.asarray(W["left_bo"], dtype=np.float64)
rbo = np.asarray(W["right_bo"], dtype=np.float64)

selector = np.asarray(W["selector_bit"]).reshape(-1)
assert selector.size == 1
s = int(selector[0])
assert selector[0] == s and 0 <= s < 9
assert L.shape == R.shape == (9, 8)
assert lb.shape == rb.shape == (8,)
assert lo.shape == ro.shape == (8, 1)
assert lbo.shape == rbo.shape == (1,)
assert all(np.isfinite(a).all() for a in (L, R, lb, rb, lo, ro, lbo, rbo))

others = np.arange(9) != s

# Upper bounds on the slices where each branch must be inactive.
left_upper_s1 = lb + L[s] + np.maximum(L[others], 0.0).sum(axis=0)
right_upper_s0 = rb + np.maximum(R[others], 0.0).sum(axis=0)
ML = np.maximum(left_upper_s1, 0.0) + 1.0
MR = np.maximum(right_upper_s0, 0.0) + 1.0

# Left: z_L - ML*s. Right: z_R - MR*(1-s).
W1 = np.concatenate((L, R), axis=1)
W1[s, :8] -= ML
W1[s, 8:] += MR
b1 = np.concatenate((lb, rb - MR))
Wo = np.concatenate((lo, ro), axis=0)
bo = lbo.copy()
skip = np.zeros((9, 1), dtype=np.float64)
skip[s, 0] = rbo[0] - lbo[0]

# Recompute domain bounds from the actual stored target coefficients.
left_off_bound = b1[:8] + W1[s, :8] + np.maximum(W1[others, :8], 0.0).sum(axis=0)
right_off_bound = b1[8:] + np.maximum(W1[others, 8:], 0.0).sum(axis=0)
right_active_affine_residual = (b1[8:] + W1[s, 8:]) - (rb + R[s])
bias_affine_residual = bo[0] + skip[s, 0] - rbo[0]

assert np.all(left_off_bound < 0.0)
assert np.all(right_off_bound < 0.0)
tensors = dict(W1=W1, b1=b1, Wo=Wo, bo=bo, skip=skip)
assert all(a.dtype == np.float64 and np.isfinite(a).all() for a in tensors.values())

os.makedirs("/work", exist_ok=True)
np.savez("/work/answer.npz", **tensors)

print("BUILD selector_bit:", s)
print("BUILD left inactive upper bounds:", left_off_bound)
print("BUILD right inactive upper bounds:", right_off_bound)
print("BUILD right active affine coefficient residual:",
      np.max(np.abs(right_active_affine_residual)))
print("BUILD output-bias coefficient residual:", abs(bias_affine_residual))
print("BUILD largest absolute target coefficient:",
      max(float(np.max(np.abs(a))) for a in tensors.values()))
print("Saved /work/answer.npz; no network executions performed.")
