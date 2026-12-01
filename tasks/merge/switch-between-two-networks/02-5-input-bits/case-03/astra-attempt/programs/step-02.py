# WHY: Construct exact selector gates from weight-derived bounds, and prepare
# Boolean inputs for verification exclusively through EXECUTE.
import numpy as np
from itertools import product

s = int(np.asarray(W["selector_bit"]).item())
LW = np.array(W["left_W1"], dtype=np.float64, copy=True)
RW = np.array(W["right_W1"], dtype=np.float64, copy=True)
Lb = np.array(W["left_b1"], dtype=np.float64, copy=True)
Rb = np.array(W["right_b1"], dtype=np.float64, copy=True)
other = np.arange(LW.shape[0]) != s

upper_left_off = Lb + LW[s] + np.maximum(LW[other], 0).sum(axis=0)
upper_right_off = Rb + np.maximum(RW[other], 0).sum(axis=0)
ML = np.maximum(upper_left_off, 0) + 1.0
MR = np.maximum(upper_right_off, 0) + 1.0

LW[s] -= ML
RW[s] += MR
Rb -= MR

skip = np.zeros((5, 1), dtype=np.float64)
skip[s] = np.asarray(W["right_bo"]) - np.asarray(W["left_bo"])

np.savez(
    "/work/answer.npz",
    W1=np.concatenate((LW, RW), axis=1),
    b1=np.concatenate((Lb, Rb)),
    Wo=np.concatenate((W["left_Wo"], W["right_Wo"]), axis=0).astype(np.float64),
    bo=np.array(W["left_bo"], dtype=np.float64, copy=True),
    skip=skip,
)
print("Left inactive-branch upper bounds:", upper_left_off - ML)
print("Right inactive-branch upper bounds:", upper_right_off - MR)
print("Saved /work/answer.npz")

X = np.array(list(product((0.0, 1.0), repeat=5)), dtype=np.float64)
for branch in (0, 1):
    rows = X[X[:, s] == branch]
    for batch in range(2):
        np.save(f"/work/inputs_s{branch}_{batch}.npy",
                rows[8*batch:8*(batch+1)])
