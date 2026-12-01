# WHY: Construct exact selector gates from interval bounds on weights, not network evaluations.
import itertools
import os
import numpy as np

os.makedirs("/work", exist_ok=True)
s = int(np.asarray(W["selector_bit"]).item())
assert s in range(4)

WL = np.array(W["left_W1"], dtype=np.float64, copy=True)
WR = np.array(W["right_W1"], dtype=np.float64, copy=True)
bL = np.array(W["left_b1"], dtype=np.float64, copy=True)
bR = np.array(W["right_b1"], dtype=np.float64, copy=True)
others = [i for i in range(4) if i != s]

# Upper bounds over entire inactive slices: left at s=1, right at s=0.
upper_left = bL + WL[s] + np.maximum(WL[others], 0.0).sum(axis=0)
upper_right = bR + np.maximum(WR[others], 0.0).sum(axis=0)
ML = np.maximum(upper_left, 0.0)
MR = np.maximum(upper_right, 0.0)

WL[s] -= ML
WR[s] += MR
bR -= MR

skip = np.zeros((4, 1), dtype=np.float64)
skip[s, 0] = float(W["right_bo"][0] - W["left_bo"][0])
answer = {
    "W1": np.concatenate([WL, WR], axis=1),
    "b1": np.concatenate([bL, bR]),
    "Wo": np.concatenate([W["left_Wo"], W["right_Wo"]], axis=0).astype(np.float64),
    "bo": np.array(W["left_bo"], dtype=np.float64, copy=True),
    "skip": skip,
}
np.savez("/work/answer.npz", **answer)

# Prepare the complete Boolean domain for evaluation only through EXECUTE.
X = np.array(list(itertools.product([0.0, 1.0], repeat=4)), dtype=np.float64)
np.save("/work/inputs_left.npy", X[X[:, s] == 0])
np.save("/work/inputs_right.npy", X[X[:, s] == 1])

print("Inactive-slice upper bounds:", upper_left, upper_right)
print("Gate strengths:", ML, MR)
print("Saved /work/answer.npz")
for name, array in answer.items():
    print(name, array.shape, array.dtype)
