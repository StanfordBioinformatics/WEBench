# WHY: Build an exact merge using weight matching, positive ReLU homogeneity,
# and global affine bounds—not network outputs or fitted behavior.
import os
import numpy as np

s = int(np.asarray(W["selector_bit"]).item())
LW = np.asarray(W["left_W1"])
Lb = np.asarray(W["left_b1"])
Lo = np.asarray(W["left_Wo"]).reshape(-1)
RW = np.asarray(W["right_W1"])
Rb = np.asarray(W["right_b1"])
Ro = np.asarray(W["right_Wo"]).reshape(-1)

shared = []
feature_conflicts = []
for i in range(8):
    ql = np.r_[LW[:, i], Lb[i]]
    pivot = int(np.argmax(np.abs(ql)))
    for j in range(8):
        qr = np.r_[RW[:, j], Rb[j]]
        alpha = qr[pivot] / ql[pivot]
        if alpha > 0 and np.array_equal(qr, alpha * ql):
            if Ro[j] * alpha == Lo[i]:
                shared.append((i, j, float(alpha)))
            else:
                feature_conflicts.append((i, j, float(alpha)))

assert len(shared) == 4
assert len({i for i, j, a in shared}) == 4
assert len({j for i, j, a in shared}) == 4
left_only = sorted(set(range(8)) - {i for i, j, a in shared})
right_only = sorted(set(range(8)) - {j for i, j, a in shared})

cols, biases, outs = [], [], []
certificate = []
other = np.arange(8) != s

# Shared contributions need no selector gate.
for i, j, alpha in shared:
    cols.append(LW[:, i].copy())
    biases.append(float(Lb[i]))
    outs.append(float(Lo[i]))

# Left-only units: relu(a(x) - M*s).
for i in left_only:
    w = LW[:, i].copy()
    b = float(Lb[i])
    inactive_upper = float(b + w[s] + np.maximum(w[other], 0).sum())
    M = max(0.0, inactive_upper) + 1.0
    w[s] -= M
    cols.append(w)
    biases.append(b)
    outs.append(float(Lo[i]))
    certificate.append(("left", i, inactive_upper, M, inactive_upper - M))

# Right-only units: relu(a(x) - M*(1-s)).
for j in right_only:
    w = RW[:, j].copy()
    b = float(Rb[j])
    inactive_upper = float(b + np.maximum(w[other], 0).sum())
    M = max(0.0, inactive_upper) + 1.0
    w[s] += M
    b -= M
    cols.append(w)
    biases.append(b)
    outs.append(float(Ro[j]))
    certificate.append(("right", j, inactive_upper, M, inactive_upper - M))

skip = np.zeros((8, 1), dtype=np.float64)
skip[s, 0] = float(np.asarray(W["right_bo"]).item()
                   - np.asarray(W["left_bo"]).item())
answer = {
    "W1": np.column_stack(cols).astype(np.float64),
    "b1": np.asarray(biases, dtype=np.float64),
    "Wo": np.asarray(outs, dtype=np.float64).reshape(-1, 1),
    "bo": np.asarray(W["left_bo"], dtype=np.float64).copy(),
    "skip": skip,
}
assert answer["W1"].shape == (8, 12)
assert all(row[-1] <= -1.0 for row in certificate)
os.makedirs("/work", exist_ok=True)
np.savez("/work/answer.npz", **answer)

print("BUILD: shared pairs (left, right, positive scale):", shared)
print("BUILD: nonshared feature matches:", feature_conflicts)
print("BUILD: bounds (source, unit, original inactive upper, M, gated upper):")
for row in certificate:
    print(row)
print("BUILD: output bias:", answer["bo"], "selector skip:", skip[s, 0])
print("Saved /work/answer.npz")
