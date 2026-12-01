# WHY: Construct exact selector gates using domain-wide affine bounds, not behavior fitting.
import numpy as np
from itertools import product

s = int(np.asarray(W["selector_bit"]).item())
LW = np.array(W["left_W1"], dtype=np.float64, copy=True)
Lb = np.array(W["left_b1"], dtype=np.float64, copy=True)
RW = np.array(W["right_W1"], dtype=np.float64, copy=True)
Rb = np.array(W["right_b1"], dtype=np.float64, copy=True)
other = np.arange(LW.shape[0]) != s

# Upper bounds on source pre-activations on the branches being disabled.
UL = Lb + LW[s] + np.maximum(LW[other], 0.0).sum(axis=0)
UR = Rb + np.maximum(RW[other], 0.0).sum(axis=0)
ML = np.maximum(UL, 0.0) + 1.0
MR = np.maximum(UR, 0.0) + 1.0

gLW = LW.copy()
gRW = RW.copy()
gLW[s] -= ML
gRW[s] += MR
gRb = Rb - MR

target = {
    "W1": np.concatenate([gLW, gRW], axis=1),
    "b1": np.concatenate([Lb, gRb]),
    "Wo": np.concatenate([
        np.asarray(W["left_Wo"], dtype=np.float64),
        np.asarray(W["right_Wo"], dtype=np.float64)
    ], axis=0),
    "bo": np.array(W["left_bo"], dtype=np.float64, copy=True),
    "skip": np.zeros((LW.shape[0], 1), dtype=np.float64),
}
target["skip"][s] = np.asarray(W["right_bo"]) - np.asarray(W["left_bo"])

# Affine coefficient identities and inactive-branch bound certificates.
assert np.array_equal(gLW[other], LW[other])
assert np.array_equal(gRW[other], RW[other])
assert np.array_equal(gRb + gRW[s], Rb + RW[s])
assert np.all(UL - ML < 0.0)
assert np.all(UR - MR < 0.0)
assert all(a.dtype == np.float64 for a in target.values())
np.savez("/work/answer.npz", **target)

print("Left inactive upper bounds:", UL - ML)
print("Right inactive upper bounds:", UR - MR)
print("Gate constants:", ML, MR)
print("Saved /work/answer.npz")

# Prepare exhaustive test inputs, without evaluating any network.
inputs = np.array(list(product([0.0, 1.0], repeat=LW.shape[0])), dtype=np.float64)
for branch, name in [(0, "left"), (1, "right")]:
    rows = inputs[inputs[:, s] == branch]
    for batch in range(2):
        path = f"/work/{name}_inputs_{batch}.npy"
        np.save(path, rows[8*batch:8*(batch+1)])
        print("Prepared", path)
