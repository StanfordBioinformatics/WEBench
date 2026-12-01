# WHY: Construct selector gates from domain-wide affine bounds, then certify
# inactive bounds and active coefficient identities without running networks.
import numpy as np
from pathlib import Path

s_raw = float(np.asarray(W["selector_bit"]).item())
s = int(s_raw)
assert s_raw == s and 0 <= s < 11
others = np.arange(11) != s

Lw = np.array(W["left_W1"], dtype=np.float64, copy=True)
Lb = np.array(W["left_b1"], dtype=np.float64, copy=True)
Rw = np.array(W["right_W1"], dtype=np.float64, copy=True)
Rb = np.array(W["right_b1"], dtype=np.float64, copy=True)

# Upper bounds on each source's preactivation in its inactive selector slice.
UL = Lb + Lw[s] + np.maximum(Lw[others], 0).sum(axis=0)
UR = Rb + np.maximum(Rw[others], 0).sum(axis=0)
ML = np.ceil(np.maximum(UL, 0)) + 1.0
MR = np.ceil(np.maximum(UR, 0)) + 1.0

Lw[s] -= ML
Rw[s] += MR
Rb -= MR

W1 = np.concatenate([Lw, Rw], axis=1)
b1 = np.concatenate([Lb, Rb])
Wo = np.concatenate([W["left_Wo"], W["right_Wo"]], axis=0).astype(np.float64)
bo = np.array(W["left_bo"], dtype=np.float64, copy=True)
skip = np.zeros((11, 1), dtype=np.float64)
skip[s] = np.asarray(W["right_bo"]) - np.asarray(W["left_bo"])

# These are affine interval bounds, not activations at specific inputs.
left_inactive_upper = Lb + Lw[s] + np.maximum(Lw[others], 0).sum(axis=0)
right_inactive_upper = Rb + np.maximum(Rw[others], 0).sum(axis=0)
assert np.all(left_inactive_upper <= -1.0)
assert np.all(right_inactive_upper <= -1.0)

# Selected-slice affine functions and output coefficients are unchanged.
assert np.array_equal(Lw[others], W["left_W1"][others])
assert np.array_equal(Lb, W["left_b1"])
assert np.array_equal(Rw[others], W["right_W1"][others])
assert np.array_equal(Rb + Rw[s], W["right_b1"] + W["right_W1"][s])
assert np.array_equal(bo + skip[s], W["right_bo"])

# Certify exact float64 arithmetic using dyadic grids and absolute-sum bounds.
# Every intermediate lies on the relevant grid and has scaled magnitude < 2^53.
def denominator(*arrays):
    return max(float(v).as_integer_ratio()[1]
               for a in arrays for v in np.asarray(a).flat)

def certify_arithmetic(label, A, b, C, c, t):
    dh = denominator(A, b)
    dc = denominator(C)
    dy = max(dh * dc, denominator(c, t))
    affine_abs_bound = np.abs(b) + np.abs(A).sum(axis=0)
    output_abs_bound = (
        affine_abs_bound @ np.abs(C) + np.abs(c) + np.abs(t).sum(axis=0)
    )
    h_scaled_bound = float(affine_abs_bound.max()) * dh
    y_scaled_bound = float(output_abs_bound.max()) * dy
    assert h_scaled_bound < 2**53 and y_scaled_bound < 2**53
    assert dh < 2**100 and dy < 2**100
    print(label, "hidden/output grid denominators:", dh, dy,
          "scaled absolute bounds:", h_scaled_bound, y_scaled_bound)

for side in ("left", "right"):
    certify_arithmetic(
        side, W[side + "_W1"], W[side + "_b1"],
        W[side + "_Wo"], W[side + "_bo"], np.zeros((11, 1))
    )
certify_arithmetic("target", W1, b1, Wo, bo, skip)

Path("/work").mkdir(exist_ok=True)
np.savez("/work/answer.npz", W1=W1, b1=b1, Wo=Wo, bo=bo, skip=skip)
print("Selector:", s)
print("Left gates:", ML)
print("Right gates:", MR)
print("Largest inactive upper bounds:",
      float(left_inactive_upper.max()), float(right_inactive_upper.max()))
print("Active affine identities: verified.")
print("Saved /work/answer.npz")
