# WHY: Construct the analytic gated merge from weight bounds, and prepare inputs
# for subsequent EXECUTE-only verification. No network is evaluated here.
import numpy as np
from itertools import product

L = np.array(W["left_W1"], dtype=np.float64, copy=True)
R = np.array(W["right_W1"], dtype=np.float64, copy=True)
lb = np.array(W["left_b1"], dtype=np.float64, copy=True)
rb = np.array(W["right_b1"], dtype=np.float64, copy=True)
lbo = np.array(W["left_bo"], dtype=np.float64, copy=True)
rbo = np.array(W["right_bo"], dtype=np.float64, copy=True)

raw_s = float(np.asarray(W["selector_bit"]).reshape(-1)[0])
s = int(raw_s)
d, hl = L.shape
hr = R.shape[1]
assert raw_s == s and 0 <= s < d

other = np.arange(d) != s
# Interval upper bounds on each source's inactive selector face.
UL = lb + L[s, :] + np.maximum(L[other, :], 0.0).sum(axis=0)
UR = rb + np.maximum(R[other, :], 0.0).sum(axis=0)
ML = np.maximum(UL, 0.0) + 1.0
MR = np.maximum(UR, 0.0) + 1.0

W1 = np.concatenate((L, R), axis=1)
W1[s, :hl] -= ML
W1[s, hl:] += MR
b1 = np.concatenate((lb, rb - MR))
Wo = np.concatenate((
    np.array(W["left_Wo"], dtype=np.float64, copy=True),
    np.array(W["right_Wo"], dtype=np.float64, copy=True)
), axis=0)
skip = np.zeros((d, 1), dtype=np.float64)
skip[s, :] = rbo - lbo

np.savez("/work/answer.npz", W1=W1, b1=b1, Wo=Wo, bo=lbo, skip=skip)

inputs = np.array(list(product((0.0, 1.0), repeat=d)), dtype=np.float64)
np.save("/work/selector0.npy", inputs[inputs[:, s] == 0.0])
np.save("/work/selector1.npy", inputs[inputs[:, s] == 1.0])

print("Selector index:", s)
print("Left inactive-face upper bounds:", UL)
print("Right inactive-face upper bounds:", UR)
print("Left shifts:", ML)
print("Right shifts:", MR)
print("Disabled left bounds:", UL - ML)
print("Disabled right bounds:", UR - MR)
print("Saved /work/answer.npz and two 8-input verification sets.")
