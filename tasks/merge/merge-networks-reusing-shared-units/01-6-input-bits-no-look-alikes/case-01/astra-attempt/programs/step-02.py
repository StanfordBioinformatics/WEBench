# WHY: Construct the merge from weight identities and domain bounds, without running a network.
import numpy as np
import itertools
import os

os.makedirs("/work", exist_ok=True)
s = int(np.asarray(W["selector_bit"]).item())
Lw = np.array(W["left_W1"], dtype=np.float64)
Lb = np.array(W["left_b1"], dtype=np.float64)
Lo = np.array(W["left_Wo"], dtype=np.float64)
Rw = np.array(W["right_W1"], dtype=np.float64)
Rb = np.array(W["right_b1"], dtype=np.float64)
Ro = np.array(W["right_Wo"], dtype=np.float64)

LA = np.vstack([Lw, Lb])
RA = np.vstack([Rw, Rb])
pairs = []
used_right = set()
for i in range(6):
    pivot = int(np.argmax(np.abs(LA[:, i])))
    for j in range(6):
        if j in used_right:
            continue
        c = RA[pivot, j] / LA[pivot, i]
        if (c > 0
            and np.array_equal(RA[:, j], c * LA[:, i])
            and np.array_equal(c * Ro[j], Lo[i])):
            pairs.append((i, j, float(c)))
            used_right.add(j)
            break

assert len(pairs) == 3
shared_left = {i for i, _, _ in pairs}
print("Shared (left index, right index, right/left scale):", pairs)

cols, biases, outs = [], [], []
for i, j, c in pairs:
    cols.append(Lw[:, i].copy())
    biases.append(Lb[i])
    outs.append(Lo[i, 0])

other = np.arange(6) != s
gate_log = []
for i in range(6):
    if i in shared_left:
        continue
    # Upper bound over the whole inactive selector=1 face.
    upper = Lb[i] + Lw[s, i] + np.maximum(Lw[other, i], 0).sum()
    M = max(0.0, float(upper))
    w = Lw[:, i].copy()
    w[s] -= M
    b = Lb[i]
    inactive_upper = b + w[s] + np.maximum(w[other], 0).sum()
    assert inactive_upper <= 0
    assert np.array_equal(w[other], Lw[other, i]) and b == Lb[i]
    cols.append(w)
    biases.append(b)
    outs.append(Lo[i, 0])
    gate_log.append(("left", i, M, float(inactive_upper)))

for j in range(6):
    if j in used_right:
        continue
    # Upper bound over the whole inactive selector=0 face.
    upper = Rb[j] + np.maximum(Rw[other, j], 0).sum()
    M = max(0.0, float(upper))
    w = Rw[:, j].copy()
    w[s] += M
    b = Rb[j] - M
    inactive_upper = b + np.maximum(w[other], 0).sum()
    assert inactive_upper <= 0
    assert np.array_equal(w[other], Rw[other, j])
    assert b + w[s] == Rb[j] + Rw[s, j]
    cols.append(w)
    biases.append(b)
    outs.append(Ro[j, 0])
    gate_log.append(("right", j, M, float(inactive_upper)))

skip = np.zeros((6, 1), dtype=np.float64)
bo = np.array(W["left_bo"], dtype=np.float64)
skip[s, 0] = float(np.asarray(W["right_bo"]).item() - bo.item())
target = {
    "W1": np.column_stack(cols).astype(np.float64),
    "b1": np.array(biases, dtype=np.float64),
    "Wo": np.array(outs, dtype=np.float64).reshape(9, 1),
    "bo": bo,
    "skip": skip,
}
assert target["W1"].shape == (6, 9)
np.savez("/work/answer.npz", **target)
print("Gate certificates (source, unit, M, inactive-face upper bound):", gate_log)
print("Output bias:", bo, "selector skip:", skip[s, 0])

# Prepare the complete Boolean domain for later EXECUTE verification only.
X = np.array(list(itertools.product((0.0, 1.0), repeat=6)), dtype=np.float64)
for name, value in (("left", 0), ("right", 1)):
    rows = X[X[:, s] == value]
    for k in range(4):
        np.save(f"/work/verify_{name}_{k}.npy", rows[8*k:8*(k+1)])
print("Saved answer and eight verification batches covering all 64 inputs.")
