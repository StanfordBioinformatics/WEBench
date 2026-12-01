# WHY: Construct selector gates analytically from preactivation bounds, and prepare exhaustive test inputs without evaluating any network.
import numpy as np
from itertools import product

k = int(np.asarray(W["selector_bit"]).item())
LW = np.array(W["left_W1"], dtype=np.float64, copy=True)
Lb = np.array(W["left_b1"], dtype=np.float64, copy=True)
RW = np.array(W["right_W1"], dtype=np.float64, copy=True)
Rb = np.array(W["right_b1"], dtype=np.float64, copy=True)
d = LW.shape[0]
other = np.arange(d) != k

# Upper bounds on the branches where each source must be disabled.
upper_left_off = Lb + LW[k] + np.maximum(LW[other], 0).sum(axis=0)
upper_right_off = Rb + np.maximum(RW[other], 0).sum(axis=0)
ML = np.maximum(upper_left_off, 0)
MR = np.maximum(upper_right_off, 0)

LW[k] -= ML
RW[k] += MR
Rb -= MR

skip = np.zeros((d, 1), dtype=np.float64)
skip[k, 0] = float(np.asarray(W["right_bo"]).item() -
                   np.asarray(W["left_bo"]).item())

np.savez(
    "/work/answer.npz",
    W1=np.concatenate((LW, RW), axis=1),
    b1=np.concatenate((Lb, Rb)),
    Wo=np.concatenate((W["left_Wo"], W["right_Wo"]), axis=0).astype(np.float64),
    bo=np.array(W["left_bo"], dtype=np.float64, copy=True),
    skip=skip,
)

inputs = np.array(list(product((0.0, 1.0), repeat=d)), dtype=np.float64)
np.save("/work/inputs0.npy", inputs[inputs[:, k] == 0])
np.save("/work/inputs1.npy", inputs[inputs[:, k] == 1])

print("Left off-branch upper bounds:", upper_left_off)
print("Right off-branch upper bounds:", upper_right_off)
print("Gate shifts ML:", ML, "MR:", MR)
print("Saved /work/answer.npz and both exhaustive branch input sets.")
