# WHY: Construct the merge algebraically and certify routing using bounds over each selector half-domain, without running a network.
import numpy as np

S = np.load("/work/source_weights.npz")
s = int(S["selector_bit"].ravel()[0])
Lw, Lb, Lo, Lbo = (S["left_" + k] for k in ("W1", "b1", "Wo", "bo"))
Rw, Rb, Ro, Rbo = (S["right_" + k] for k in ("W1", "b1", "Wo", "bo"))
A = np.vstack((Lw, Lb[None, :]))
B = np.vstack((Rw, Rb[None, :]))

shared = []
for i in range(10):
    pivot = int(np.argmax(np.abs(A[:, i])))
    assert A[pivot, i] != 0
    for j in range(10):
        alpha = B[pivot, j] / A[pivot, i]
        if (alpha > 0
            and np.array_equal(B[:, j], alpha * A[:, i])
            and Lo[i, 0] == alpha * Ro[j, 0]):
            shared.append((i, j, float(alpha)))

assert len(shared) == 5
assert len({i for i, j, a in shared}) == 5
assert len({j for i, j, a in shared}) == 5
left_only = sorted(set(range(10)) - {i for i, j, a in shared})
right_only = sorted(set(range(10)) - {j for i, j, a in shared})
print("Exact shared pairs (left, right, right/left feature scale):", shared)
print("Separately routed left units:", left_only)
print("Separately routed right units:", right_only)

Tw = np.zeros((10, 15), dtype=np.float64)
Tb = np.zeros(15, dtype=np.float64)
To = np.zeros((15, 1), dtype=np.float64)
Tbo = Lbo.copy().astype(np.float64)
skip = np.zeros((10, 1), dtype=np.float64)
skip[s, 0] = Rbo[0] - Lbo[0]
other = np.arange(10) != s
records = []
k = 0

for i, j, alpha in shared:
    Tw[:, k], Tb[k], To[k, 0] = Lw[:, i], Lb[i], Lo[i, 0]
    assert np.array_equal(Rw[:, j], alpha * Tw[:, k])
    assert Rb[j] == alpha * Tb[k]
    assert To[k, 0] == alpha * Ro[j, 0]
    records.append(("shared", i, j, k, alpha))
    k += 1

for i in left_only:
    # On the inactive half-domain s=1, this is an upper bound
    # on the original affine form, not a pointwise network evaluation.
    upper_off = Lb[i] + Lw[s, i] + np.maximum(Lw[other, i], 0).sum()
    M = max(0.0, float(upper_off)) + 1.0
    Tw[:, k], Tb[k], To[k, 0] = Lw[:, i], Lb[i], Lo[i, 0]
    Tw[s, k] -= M

    # Active-half affine coefficients are unchanged.
    assert np.array_equal(Tw[other, k], Lw[other, i])
    assert Tb[k] == Lb[i]
    assert To[k, 0] == Lo[i, 0]
    gated_upper_off = Tb[k] + Tw[s, k] + np.maximum(Tw[other, k], 0).sum()
    assert gated_upper_off <= -1.0
    print("Left unit", i, "gate shift", M, "inactive upper bound", gated_upper_off)
    records.append(("left", i, k, M))
    k += 1

for j in right_only:
    # On the inactive half-domain s=0, bound the original affine form.
    upper_off = Rb[j] + np.maximum(Rw[other, j], 0).sum()
    M = max(0.0, float(upper_off)) + 1.0
    Tw[:, k], Tb[k], To[k, 0] = Rw[:, j], Rb[j], Ro[j, 0]
    Tw[s, k] += M
    Tb[k] -= M

    # For s=1, the added selector coefficient cancels the bias shift.
    assert np.array_equal(Tw[other, k], Rw[other, j])
    assert Tb[k] + Tw[s, k] == Rb[j] + Rw[s, j]
    assert To[k, 0] == Ro[j, 0]
    gated_upper_off = Tb[k] + np.maximum(Tw[other, k], 0).sum()
    assert gated_upper_off <= -1.0
    print("Right unit", j, "gate shift", M, "inactive upper bound", gated_upper_off)
    records.append(("right", j, k, M))
    k += 1

assert k == 15
assert Tbo[0] == Lbo[0]
assert Tbo[0] + skip[s, 0] == Rbo[0]
assert np.all(skip[other, 0] == 0)

target = dict(W1=Tw, b1=Tb, Wo=To, bo=Tbo, skip=skip)
for name, a in target.items():
    assert a.dtype == np.float64 and np.all(np.isfinite(a))
np.savez("/work/answer.npz", **target)

# Parameter-only numerical audit: report the exact binary grids and sizes.
all_arrays = [Lw, Lb, Lo, Lbo, Rw, Rb, Ro, Rbo] + list(target.values())
denominators = [float(v).as_integer_ratio()[1] for a in all_arrays for v in a.ravel()]
print("Largest exact parameter denominator:", max(denominators))
print("Largest absolute parameter:", max(float(np.max(np.abs(a))) for a in all_arrays))
print("Algebraic routing certificate passed; saved /work/answer.npz")
