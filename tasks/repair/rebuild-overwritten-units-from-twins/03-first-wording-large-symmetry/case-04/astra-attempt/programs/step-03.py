# WHY: Repair six outlier units by exact weight-orbit completion, then verify unchanged rows and algebraic permutation invariance.
import numpy as np
from collections import Counter

z = np.load("/work/given.npz")
G = np.load("/work/orbits.npz")["group"]
W1 = z["W1"].copy()
b1 = z["b1"].copy()
c = z["W2"].ravel()
E = np.column_stack((W1, b1)) * np.abs(c[:, None])
damaged = [7, 10, 21, 23, 25, 32]

def orbit(v):
    return sorted(set(tuple(np.r_[v[:14] @ p, v[14]]) for p in G))

# Each entry specifies an intact representative, its surviving family, and replacement slots.
repairs = [
    (3,  [3, 4, 9, 12, 13, 20, 26, 31, 33, 35], [10, 23]),
    (15, [15, 36],                              [7, 21]),
    (18, [18, 19],                              [25, 32]),
]
for representative, intact, slots in repairs:
    present = {tuple(E[u]) for u in intact}
    missing = [np.array(v) for v in orbit(E[representative]) if v not in present]
    assert len(missing) == len(slots)
    for u, v in zip(slots, missing):
        assert np.sign(c[u]) == np.sign(c[representative])
        incoming = v / abs(c[u])
        W1[u] = incoming[:14]
        b1[u] = incoming[14]
        assert np.array_equal(np.r_[W1[u], b1[u]] * abs(c[u]), v)
        print(f"unit {u}: missing orbit member from representative {representative}")

changed = np.flatnonzero(np.any(W1 != z["W1"], axis=1) | (b1 != z["b1"]))
assert changed.tolist() == damaged
assert len(changed) == int(z["num_damaged"][0])
assert W1.dtype == b1.dtype == np.dtype("float64")
assert np.isfinite(W1).all() and np.isfinite(b1).all()
assert max(np.abs(W1).max(), np.abs(b1).max()) <= 1e6

# Positive homogeneity gives each summand as sign(c[u])*ReLU(Enew[u]).
# Equality of these signed multisets under every group element proves invariance.
Enew = np.column_stack((W1, b1)) * np.abs(c[:, None])
def signature(e):
    return Counter((int(np.sign(c[u])), *map(float, e[u])) for u in range(len(c)))
base = signature(Enew)
for p in G:
    transformed = np.column_stack((Enew[:, :14] @ p, Enew[:, 14]))
    assert signature(transformed) == base

np.savez("/work/answer.npz", W1=W1, b1=b1)
print("Changed units:", changed.tolist())
print("All other rows and biases are exactly unchanged.")
print("Exact signed-weight multiset invariance verified for", len(G), "group elements.")
print("Saved /work/answer.npz; maximum magnitude:", max(np.abs(W1).max(), np.abs(b1).max()))
