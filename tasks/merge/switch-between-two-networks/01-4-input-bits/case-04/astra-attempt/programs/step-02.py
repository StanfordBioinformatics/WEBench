# WHY: Construct the merge analytically from weight-derived bounds, and prepare
# Boolean inputs for EXECUTE verification. No network is evaluated here.
import numpy as np
from itertools import product

s = int(np.asarray(W["selector_bit"]).item())
L = np.array(W["left_W1"], dtype=np.float64, copy=True)
R = np.array(W["right_W1"], dtype=np.float64, copy=True)
lb = np.array(W["left_b1"], dtype=np.float64, copy=True)
rb = np.array(W["right_b1"], dtype=np.float64, copy=True)
d = L.shape[0]
other = np.arange(d) != s

# Upper bounds on precisely the branches that must be disabled.
upper_left_off = lb + L[s, :] + np.maximum(L[other, :], 0.0).sum(axis=0)
upper_right_off = rb + np.maximum(R[other, :], 0.0).sum(axis=0)
ML = np.maximum(upper_left_off, 0.0) + 1.0
MR = np.maximum(upper_right_off, 0.0) + 1.0

# Left: z -> z - ML*s. Right: z -> z - MR*(1-s).
L[s, :] -= ML
R[s, :] += MR
rb -= MR

skip = np.zeros((d, 1), dtype=np.float64)
skip[s, 0] = (np.asarray(W["right_bo"]) - np.asarray(W["left_bo"])).item()

np.savez(
    "/work/answer.npz",
    W1=np.concatenate((L, R), axis=1),
    b1=np.concatenate((lb, rb)),
    Wo=np.concatenate((np.asarray(W["left_Wo"]), np.asarray(W["right_Wo"])), axis=0).astype(np.float64),
    bo=np.array(W["left_bo"], dtype=np.float64, copy=True),
    skip=skip,
)

inputs = np.array(list(product((0.0, 1.0), repeat=d)), dtype=np.float64)
np.save("/work/selector0.npy", inputs[inputs[:, s] == 0.0])
np.save("/work/selector1.npy", inputs[inputs[:, s] == 1.0])

print("Left off-branch upper bounds:", upper_left_off)
print("Right off-branch upper bounds:", upper_right_off)
print("Left penalties:", ML)
print("Right penalties:", MR)
print("Gated off-branch upper bounds:", upper_left_off - ML, upper_right_off - MR)
print("Wrote /work/answer.npz and both verification input files.")
