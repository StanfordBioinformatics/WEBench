# WHY: Construct an exact algebraic merge from weight comparisons and
# conditional interval bounds; no network evaluations or behavior fitting.
import numpy as np

D = np.load("/work/source_weights.npz")
s = int(D["selector_bit"][0])
L, lb, lo = D["left_W1"], D["left_b1"], D["left_Wo"][:, 0]
R, rb, ro = D["right_W1"], D["right_b1"], D["right_Wo"][:, 0]
LA = np.vstack([L, lb])
RA = np.vstack([R, rb])

shared = []
conflicts = []
for i in range(10):
    pivot = np.argmax(np.abs(LA[:, i]))
    assert LA[pivot, i] != 0
    for j in range(10):
        scale = RA[pivot, j] / LA[pivot, i]
        if scale > 0 and np.array_equal(RA[:, j], scale * LA[:, i]):
            if lo[i] == scale * ro[j]:
                shared.append((i, j, float(scale)))
            else:
                conflicts.append((i, j, float(scale), float(lo[i]),
                                  float(scale * ro[j])))

assert len({i for i, j, a in shared}) == len(shared)
assert len({j for i, j, a in shared}) == len(shared)
left_private = sorted(set(range(10)) - {i for i, j, a in shared})
right_private = sorted(set(range(10)) - {j for i, j, a in shared})
assert len(shared) + len(left_private) + len(right_private) == 15

cols, biases, outs, mapping = [], [], [], []
other = np.arange(10) != s

for i, j, scale in shared:
    cols.append(L[:, i].copy())
    biases.append(float(lb[i]))
    outs.append(float(lo[i]))
    mapping.append(("shared", i, j, scale))

for i in left_private:
    # On the unwanted slice s=1, z <= U.
    U = float(lb[i] + L[s, i] + np.maximum(L[other, i], 0).sum())
    M = max(0.0, U)
    w = L[:, i].copy()
    w[s] -= M
    b = float(lb[i])
    inactive_upper = b + w[s] + np.maximum(w[other], 0).sum()
    assert inactive_upper <= 0
    assert np.array_equal(w[other], L[other, i]) and b == lb[i]
    cols.append(w)
    biases.append(b)
    outs.append(float(lo[i]))
    mapping.append(("left", i, M, float(inactive_upper)))

for j in right_private:
    # On the unwanted slice s=0, z <= U.
    U = float(rb[j] + np.maximum(R[other, j], 0).sum())
    M = max(0.0, U)
    w = R[:, j].copy()
    w[s] += M
    b = float(rb[j] - M)
    inactive_upper = b + np.maximum(w[other], 0).sum()
    assert inactive_upper <= 0
    assert np.array_equal(w[other], R[other, j])
    assert b + w[s] == rb[j] + R[s, j]
    cols.append(w)
    biases.append(b)
    outs.append(float(ro[j]))
    mapping.append(("right", j, M, float(inactive_upper)))

W1 = np.column_stack(cols).astype(np.float64)
b1 = np.asarray(biases, dtype=np.float64)
Wo = np.asarray(outs, dtype=np.float64)[:, None]
bo = np.array(D["left_bo"], dtype=np.float64)
skip = np.zeros((10, 1), dtype=np.float64)
skip[s, 0] = D["right_bo"][0] - D["left_bo"][0]
assert bo[0] + skip[s, 0] == D["right_bo"][0]

np.savez("/work/answer.npz", W1=W1, b1=b1, Wo=Wo, bo=bo, skip=skip)
print("Selector:", s)
print("Shared (left, right, positive scale):", shared)
print("Same-feature conflicts, kept separate:", conflicts)
print("Target-column mapping:")
for k, entry in enumerate(mapping):
    print(k, entry)
print("All private-unit inactive upper bounds are nonpositive.")
print("Active-slice affine coefficients and shared contributions match exactly.")
print("Output bias:", bo, "selector skip:", skip[s, 0])
print("Saved /work/answer.npz")
