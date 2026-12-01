# WHY: Construct an exact selector-gated merge from weight-derived interval bounds, without running either network.
import itertools
import numpy as np

s = int(np.asarray(W["selector_bit"]).item())
LW = np.array(W["left_W1"], dtype=np.float64, copy=True)
RW = np.array(W["right_W1"], dtype=np.float64, copy=True)
lb = np.array(W["left_b1"], dtype=np.float64, copy=True)
rb = np.array(W["right_b1"], dtype=np.float64, copy=True)
d, hl = LW.shape
hr = RW.shape[1]
other = np.arange(d) != s

# Upper bounds over the entire inactive Boolean slice for each source.
left_off_upper = lb + LW[s] + np.maximum(LW[other], 0.0).sum(axis=0)
right_off_upper = rb + np.maximum(RW[other], 0.0).sum(axis=0)
ML = np.maximum(left_off_upper, 0.0)
MR = np.maximum(right_off_upper, 0.0)

# Left preactivations become z_L - ML*s.
# Right preactivations become z_R - MR*(1-s).
W1 = np.concatenate([LW, RW], axis=1)
W1[s, :hl] -= ML
W1[s, hl:] += MR
b1 = np.concatenate([lb, rb - MR])
Wo = np.concatenate([
    np.asarray(W["left_Wo"], dtype=np.float64),
    np.asarray(W["right_Wo"], dtype=np.float64),
], axis=0)
bo = np.array(W["left_bo"], dtype=np.float64, copy=True)
skip = np.zeros((d, 1), dtype=np.float64)
skip[s] = np.asarray(W["right_bo"]) - bo

np.savez("/work/answer.npz", W1=W1, b1=b1, Wo=Wo, bo=bo, skip=skip)

# Prepare the complete domain for verification exclusively through EXECUTE.
inputs = np.array(list(itertools.product([0.0, 1.0], repeat=d)), dtype=np.float64)
for value in (0, 1):
    np.save(f"/work/selector{value}_inputs.npy", inputs[inputs[:, s] == value])

print("Left inactive-slice upper bounds:", left_off_upper)
print("Right inactive-slice upper bounds:", right_off_upper)
print("Left suppression penalties:", ML)
print("Right suppression penalties:", MR)
print("Saved /work/answer.npz and both 8-input selector slices.")
