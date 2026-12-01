# WHY: Build an exact algebraic merge from shared weights and global affine bounds;
# also prepare Boolean inputs for verification, without evaluating any network.
import numpy as np
from itertools import product

s = int(np.asarray(W["selector_bit"]).item())
LW = np.asarray(W["left_W1"])
Lb = np.asarray(W["left_b1"])
Lo = np.asarray(W["left_Wo"])
RW = np.asarray(W["right_W1"])
Rb = np.asarray(W["right_b1"])
Ro = np.asarray(W["right_Wo"])

shared = [(0, 1), (1, 0), (3, 4)]
for i, j in shared:
    a = np.r_[LW[:, i], Lb[i]]
    b = np.r_[RW[:, j], Rb[j]]
    pivot = np.flatnonzero(a)[0]
    scale = b[pivot] / a[pivot]
    assert scale > 0
    assert np.array_equal(b, scale * a)
    assert np.array_equal(scale * Ro[j], Lo[i])
    print("shared:", i, j, "right/left scale:", scale)

columns, biases, outputs = [], [], []
for i, j in shared:
    columns.append(LW[:, i].copy())
    biases.append(float(Lb[i]))
    outputs.append(float(Lo[i, 0]))

for side, A, b, o, used in [
    ("left", LW, Lb, Lo, {i for i, j in shared}),
    ("right", RW, Rb, Ro, {j for i, j in shared}),
]:
    for i in range(A.shape[1]):
        if i in used:
            continue
        upper = float(b[i] + np.maximum(A[:, i], 0).sum())
        M = max(0.0, upper) + 1.0
        column = A[:, i].copy()
        bias = float(b[i])
        if side == "left":
            # ReLU(z - M*s): unchanged at s=0, zero at s=1.
            column[s] -= M
        else:
            # ReLU(z - M*(1-s)): zero at s=0, unchanged at s=1.
            column[s] += M
            bias -= M
        columns.append(column)
        biases.append(bias)
        outputs.append(float(o[i, 0]))
        print("gated:", side, i, "global upper:", upper, "M:", M)

skip = np.zeros((6, 1), dtype=np.float64)
skip[s, 0] = float(np.asarray(W["right_bo"]).item()
                   - np.asarray(W["left_bo"]).item())
target = {
    "W1": np.column_stack(columns).astype(np.float64),
    "b1": np.array(biases, dtype=np.float64),
    "Wo": np.array(outputs, dtype=np.float64).reshape(-1, 1),
    "bo": np.array(W["left_bo"], dtype=np.float64, copy=True),
    "skip": skip,
}
assert target["W1"].shape == (6, 9)
np.savez("/work/answer.npz", **target)
print("Saved /work/answer.npz")

inputs = np.array(list(product([0.0, 1.0], repeat=6)), dtype=np.float64)
for value in [0, 1]:
    selected = inputs[inputs[:, s] == value]
    for chunk in range(4):
        path = f"/work/verify_{value}_{chunk}.npy"
        np.save(path, selected[8*chunk:8*(chunk+1)])
        print("Verification inputs:", path)
