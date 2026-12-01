# WHY: Restore the missing effective affine-weight orbit members and certify exact parameter-level symmetry and preservation of all other units.
import numpy as np
from collections import Counter
D = np.load("/work/source_weights.npz")
O = np.load("/work/orbit_analysis.npz")
G, A = O["G"], O["A"]
c = D["W2"][0]
W1, b1 = D["W1"].copy(), D["b1"].copy()

def orbit(a):
    return {tuple(np.r_[a[p], a[-1]]) for p in G}

repairs = [
    ([6, 28], [3, 26]),
    ([15, 17], [20, 33]),
]
for intact, targets in repairs:
    missing = sorted(orbit(A[intact[0]]) - {tuple(A[u]) for u in intact})
    assert len(missing) == len(targets) == 2
    for u, a in zip(targets, missing):
        assert np.sign(c[u]) == np.sign(c[intact[0]])
        restored = np.asarray(a, dtype=np.float64) / abs(c[u])
        W1[u], b1[u] = restored[:-1], restored[-1]
        print("Repaired unit", u, "bias", b1[u], "row", W1[u])

changed = np.flatnonzero(np.any(W1 != D["W1"], axis=1) | (b1 != D["b1"]))
assert np.array_equal(changed, [3, 20, 26, 33])
keep = np.setdiff1d(np.arange(34), changed)
assert np.array_equal(W1[keep].view(np.uint64), D["W1"][keep].view(np.uint64))
assert np.array_equal(b1[keep].view(np.uint64), D["b1"][keep].view(np.uint64))

B = np.column_stack((W1, b1)) * np.abs(c)[:, None]
original_multiset = Counter((int(np.sign(c[u])), tuple(B[u])) for u in range(34))
for p in G:
    transformed = Counter(
        (int(np.sign(c[u])), tuple(np.r_[B[u, p], B[u, -1]]))
        for u in range(34)
    )
    assert transformed == original_multiset

assert W1.dtype == b1.dtype == np.dtype("float64")
assert np.isfinite(W1).all() and np.isfinite(b1).all()
assert max(np.abs(W1).max(), np.abs(b1).max()) <= 1e6
np.savez("/work/answer.npz", W1=W1, b1=b1)
print("Changed units:", changed.tolist())
print("All other units bitwise unchanged.")
print("Effective signed weight multiset invariant under all", len(G), "group elements.")
print("Saved /work/answer.npz; no network evaluations performed.")
