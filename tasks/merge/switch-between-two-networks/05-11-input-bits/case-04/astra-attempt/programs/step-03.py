# WHY: Construct selector gates analytically, certify inactive-half bounds and exact representability, and save target weights.
import os
import numpy as np

s = int(W["selector_bit"].item())
other = np.arange(11) != s
names = ("left_W1", "left_b1", "left_Wo", "left_bo",
         "right_W1", "right_b1", "right_Wo", "right_bo")
src = {name: np.array(W[name], dtype=np.float64, copy=True) for name in names}

# Verify the exact arithmetic lattice before relying on it.
assert all(np.array_equal(a * 4, np.rint(a * 4)) for a in src.values())

LA, Lb = src["left_W1"], src["left_b1"]
RA, Rb = src["right_W1"], src["right_b1"]
UL = Lb + LA[s] + np.maximum(LA[other], 0).sum(axis=0)
UR = Rb + np.maximum(RA[other], 0).sum(axis=0)
ML = np.maximum(UL, 0) + 1
MR = np.maximum(UR, 0) + 1

A = np.concatenate((LA, RA), axis=1)
b = np.concatenate((Lb, Rb))
O = np.concatenate((src["left_Wo"], src["right_Wo"]), axis=0)
A[s, :10] -= ML
A[s, 10:] += MR
b[10:] -= MR
bo = src["left_bo"].copy()
skip = np.zeros((11, 1), dtype=np.float64)
skip[s] = src["right_bo"] - src["left_bo"]

# Algebraic checks that selected affine functions and biases are preserved.
assert np.array_equal(A[other, :10], LA[other])
assert np.array_equal(b[:10], Lb)
assert np.array_equal(A[other, 10:], RA[other])
assert np.array_equal(b[10:] + A[s, 10:], Rb + RA[s])
assert np.array_equal(bo + skip[s], src["right_bo"])

# Whole-half-domain upper bounds: both inactive layers are strictly off.
inactive_left = b[:10] + A[s, :10] + np.maximum(A[other, :10], 0).sum(axis=0)
inactive_right = b[10:] + np.maximum(A[other, 10:], 0).sum(axis=0)
assert np.all(inactive_left <= -1)
assert np.all(inactive_right <= -1)

target = dict(W1=A, b1=b, Wo=O, bo=bo, skip=skip)
assert all(a.dtype == np.float64 for a in target.values())
assert all(np.array_equal(a * 4, np.rint(a * 4)) for a in target.values())

# Bounds on absolute sums certify that quarter-grid hidden arithmetic
# and sixteenth-grid output arithmetic stay exactly representable.
for label, aa, bb, oo, bias, sk in (
    ("left", LA, Lb, src["left_Wo"], src["left_bo"], np.zeros((11, 1))),
    ("right", RA, Rb, src["right_Wo"], src["right_bo"], np.zeros((11, 1))),
    ("target", A, b, O, bo, skip),
):
    pre_bound = np.abs(aa).sum(axis=0) + np.abs(bb)
    output_bound = pre_bound @ np.abs(oo) + np.abs(bias) + np.abs(sk).sum(axis=0)
    assert np.max(pre_bound) < 2**40
    assert np.max(output_bound) < 2**40
    print(label, "absolute-sum bounds:",
          float(np.max(pre_bound)), float(np.max(output_bound)))

os.makedirs("/work", exist_ok=True)
np.savez("/work/answer.npz", **target)
print("left inactive upper bounds:", inactive_left.tolist())
print("right inactive upper bounds:", inactive_right.tolist())
print("Quarter-grid exactness verified. Saved /work/answer.npz.")
