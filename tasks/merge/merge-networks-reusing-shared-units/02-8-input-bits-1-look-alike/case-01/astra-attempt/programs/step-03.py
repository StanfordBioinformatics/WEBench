# WHY: Construct the merge by exact weight matching and analytic preactivation bounds;
# certify routing algebraically without evaluating any network on an input.
import numpy as np

s = int(np.asarray(W["selector_bit"]).item())
LW = np.array(W["left_W1"], dtype=np.float64)
Lb = np.array(W["left_b1"], dtype=np.float64)
Lc = np.array(W["left_Wo"], dtype=np.float64)
RW = np.array(W["right_W1"], dtype=np.float64)
Rb = np.array(W["right_b1"], dtype=np.float64)
Rc = np.array(W["right_Wo"], dtype=np.float64)
LA = np.vstack([LW, Lb])
RA = np.vstack([RW, Rb])
other = np.arange(8) != s

shared = []
conflicts = []
used_right = set()
for i in range(8):
    pivot = np.flatnonzero(LA[:, i])[0]
    for j in range(8):
        scale = RA[pivot, j] / LA[pivot, i]
        if scale > 0 and np.array_equal(RA[:, j], scale * LA[:, i]):
            if Rc[j, 0] * scale == Lc[i, 0]:
                assert j not in used_right
                shared.append((i, j, scale))
                used_right.add(j)
            else:
                conflicts.append((i, j, scale))
assert len(shared) == 4
assert len({i for i, _, _ in shared}) == 4

left_only = sorted(set(range(8)) - {i for i, _, _ in shared})
right_only = sorted(set(range(8)) - used_right)
columns, biases, outputs = [], [], []
certificates = []

for i, j, scale in shared:
    columns.append(LW[:, i].copy())
    biases.append(Lb[i])
    outputs.append(Lc[i, 0])
    assert np.array_equal(RA[:, j], scale * LA[:, i])
    assert scale * Rc[j, 0] == Lc[i, 0]

for i in left_only:
    # On the inactive selector=1 face, this is the exact affine maximum.
    U = Lb[i] + LW[s, i] + np.maximum(LW[other, i], 0).sum()
    M = max(0.0, float(U)) + 1.0
    w = LW[:, i].copy()
    w[s] -= M
    b = Lb[i]
    # On selector=0, the restricted affine expression is unchanged.
    assert np.array_equal(w[other], LW[other, i])
    assert b == Lb[i]
    inactive_upper = b + w[s] + np.maximum(w[other], 0).sum()
    assert inactive_upper <= -1.0
    columns.append(w)
    biases.append(b)
    outputs.append(Lc[i, 0])
    certificates.append(("left", i, float(U), M, float(inactive_upper)))

for j in right_only:
    # On the inactive selector=0 face, this is the exact affine maximum.
    U = Rb[j] + np.maximum(RW[other, j], 0).sum()
    M = max(0.0, float(U)) + 1.0
    w = RW[:, j].copy()
    w[s] += M
    b = Rb[j] - M
    # On selector=1, the restricted affine expression is unchanged.
    assert np.array_equal(w[other], RW[other, j])
    assert b + w[s] == Rb[j] + RW[s, j]
    inactive_upper = b + np.maximum(w[other], 0).sum()
    assert inactive_upper <= -1.0
    columns.append(w)
    biases.append(b)
    outputs.append(Rc[j, 0])
    certificates.append(("right", j, float(U), M, float(inactive_upper)))

target_W1 = np.column_stack(columns).astype(np.float64)
target_b1 = np.asarray(biases, dtype=np.float64)
target_Wo = np.asarray(outputs, dtype=np.float64).reshape(-1, 1)
target_bo = np.array(W["left_bo"], dtype=np.float64)
target_skip = np.zeros((8, 1), dtype=np.float64)
target_skip[s, 0] = np.asarray(W["right_bo"]).item() - target_bo.item()

assert target_W1.shape == (8, 12)
assert target_bo.item() == np.asarray(W["left_bo"]).item()
assert target_bo.item() + target_skip[s, 0] == np.asarray(W["right_bo"]).item()
assert np.count_nonzero(target_skip[other]) == 0

np.savez("/work/answer.npz",
         W1=target_W1, b1=target_b1, Wo=target_Wo,
         bo=target_bo, skip=target_skip)

# Prepare inputs only for subsequent authorized EXECUTE spot checks.
codes = np.array([0, 1, 2, 15, 42, 85, 126, 127])
probes = np.zeros((8, 8), dtype=np.float64)
probes[:, other] = ((codes[:, None] >> np.arange(7)) & 1)
np.save("/work/left_probe.npy", probes)
probes[:, s] = 1.0
np.save("/work/right_probe.npy", probes)

print("Selector:", s)
print("Shared (left index, right index, positive scale):", shared)
print("Same-feature output conflicts, kept separately:", conflicts)
print("Unshared left/right:", left_only, right_only)
print("Gate certificates (source, unit, original off-face maximum, shift, gated maximum):")
for item in certificates:
    print(item)
print("Bias:", target_bo, "Selector skip:", target_skip[s, 0])
print("All weight-only certificates passed; saved /work/answer.npz")
