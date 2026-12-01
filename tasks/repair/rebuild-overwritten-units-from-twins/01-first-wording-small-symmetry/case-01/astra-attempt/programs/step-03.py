# WHY: Reconstruct the four missing weight-orbit members and verify exact parameter symmetry and orientation uniqueness, without evaluating the network.
import numpy as np
import sympy as sp
from collections import defaultdict, Counter

D = np.load("/work/source_weights.npz")
group = np.load("/work/group.npy")
A = np.column_stack([D["W1"], D["b1"]])
c = D["W2"].ravel()
V = np.abs(c[:, None]) * A
perms = [list(map(int, p)) + [12] for p in group]

def oriented_orbit(v):
    return {tuple(v[p]) for p in perms}

def hkey(v):
    return min(tuple(v), tuple(-v))

def hyperplane_orbit(v):
    return {hkey(v[p]) for p in perms}

classes = defaultdict(list)
for u, v in enumerate(V):
    classes[min(hyperplane_orbit(v))].append(u)

orphans, triplets = [], []
print("Units | hyperplane orbit size | occupied positions")
for ids in sorted(classes.values(), key=lambda z: z[0]):
    n = len(hyperplane_orbit(V[ids[0]]))
    occupied = len({hkey(V[i]) for i in ids})
    assert occupied == len(ids)
    print(ids, n, occupied)
    if n == 4 and occupied == 1:
        orphans.extend(ids)
    elif n == 4 and occupied == 3:
        triplets.append(ids)
    else:
        assert n == occupied

assert sorted(orphans) == [3, 22, 25, 30]
assert len(triplets) == 4
assert int(D["num_damaged"][0]) == 4

# If q orphans were intact, at most q changes could remove triplet rows.
# At least 4-floor(q/3) triplet classes and q orphan classes would still
# each need a replacement row. This exceeds the four available rows.
for q in range(1, 5):
    lower_bound = 4 - q//3 + q
    assert lower_bound > 4
    print("Intact-orphan count", q, "requires at least", lower_bound, "replacement rows")

missing = []
for ids in sorted(triplets, key=lambda z: z[0]):
    signs = {int(np.sign(c[i])) for i in ids}
    assert len(signs) == 1
    orbit = oriented_orbit(V[ids[0]])
    assert all(tuple(V[i]) in orbit for i in ids)
    gap = orbit - {tuple(V[i]) for i in ids}
    assert len(gap) == 1
    v = np.array(next(iter(gap)), dtype=np.float64)
    missing.append((ids, signs.pop(), v))

# Reversing one completed unit adds an affine term proportional to its
# weighted affine row. Its non-invariant input-weight component must vanish
# in any invariant alternative. Exact rank four excludes every nonempty
# combination of orientation reversals.
M = np.stack([s*v[:12] for ids,s,v in missing])
R = 4*M - sum(M[:, p] for p in group)
Rint = np.rint(16*R).astype(np.int64)
assert np.array_equal(Rint / 16, R)
rank = sp.Matrix(Rint.tolist()).rank()
print("Exact rank of non-invariant orientation differences:", rank)
assert rank == 4

B = A.copy()
available = set(orphans)
for ids, s, v in missing:
    u = min(i for i in available if int(np.sign(c[i])) == s)
    available.remove(u)
    B[u] = v / abs(c[u])
    print("Reconstructed unit", u, "completes", ids)
    print("  weighted affine row:", v)
assert not available

# Check exact multiset symmetry of the repaired weighted affine rows.
Vnew = np.abs(c[:, None]) * B
signature = Counter((int(np.sign(c[i])), tuple(Vnew[i])) for i in range(len(c)))
for p in perms:
    transformed = Counter((int(np.sign(c[i])), tuple(Vnew[i, p])) for i in range(len(c)))
    assert transformed == signature

changed = np.flatnonzero(np.any(B != A, axis=1))
assert list(changed) == sorted(orphans)
assert np.array_equal(B[np.setdiff1d(np.arange(38), changed)],
                      A[np.setdiff1d(np.arange(38), changed)])
assert np.isfinite(B).all() and np.max(np.abs(B)) <= 1e6
np.savez("/work/answer.npz", W1=B[:, :12].copy(), b1=B[:, 12].copy())
print("Changed units:", changed.tolist())
print("Maximum submitted magnitude:", float(np.max(np.abs(B))))
print("Exact weighted-row symmetry verified for all", len(group), "group elements.")
print("Saved /work/answer.npz")
