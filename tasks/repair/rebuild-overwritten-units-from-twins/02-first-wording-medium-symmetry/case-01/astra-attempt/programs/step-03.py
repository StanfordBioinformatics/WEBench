# WHY: Restore missing permutation-orbit members and certify symmetry using weight identities, without network evaluation.
import numpy as np
import sympy as sp
from collections import Counter

d = np.load("/work/source_weights.npz")
A, b = d["W1"].copy(), d["b1"].copy()
a, P = d["W2"][0], d["gens"][0]
z = np.load("/work/orbit_analysis.npz")
V, G = z["V"], z["G"]

# Each listed intact class has exactly one missing, distinct orbit member.
specs = [
    (18, [0, 7, 10, 17, 22, 33, 38]),
    (21, [1, 5, 12, 14, 25, 27, 35]),
    (34, [2, 3, 13, 19, 20, 31, 37]),
    (30, [15, 24, 28]),
]
missing = []
for target, ids in specs:
    base = V[ids[0]]
    orbit = {tuple(np.r_[base[:16] @ g, base[16]]) for g in G}
    present = {tuple(V[i]) for i in ids}
    absent = orbit - present
    assert len(absent) == 1
    assert all(np.sign(a[i]) == np.sign(a[target]) for i in ids)
    v = np.array(next(iter(absent)), dtype=np.float64)
    missing.append(v)
    A[target] = v[:16] / abs(a[target])
    b[target] = v[16] / abs(a[target])
    print("Repaired unit", target, "from orbit represented by", ids[0],
          "; effective parameters:", v)

changed = np.flatnonzero(np.any(A != d["W1"], axis=1) | (b != d["b1"]))
assert np.array_equal(changed, [18, 21, 30, 34])
good = np.setdiff1d(np.arange(39), changed)
assert np.array_equal(A[good], d["W1"][good])
assert np.array_equal(b[good], d["b1"][good])

# Equality of signed effective-ridge multisets is an exact invariance certificate.
Vnew = np.column_stack([A,b]) * np.abs(a[:,None])
def signed_multiset(v):
    return Counter((int(np.sign(a[i])), *tuple(v[i])) for i in range(39))
transformed = Vnew.copy()
transformed[:,:16] = Vnew[:,:16] @ P
assert signed_multiset(Vnew) == signed_multiset(transformed)
print("Exact signed-ridge permutation certificate: PASS")
print("Unmodified rows bit-identical:", all(
    A[i].tobytes() == d["W1"][i].tobytes()
    and b[i].tobytes() == d["b1"][i].tobytes() for i in good))

# Opposite orientations have the same kink but introduce linear terms.
# Full rank rules out a nonzero combination of these four terms being invariant.
M = np.array(missing)[:,:16] @ (np.eye(16) - P)
assert np.array_equal(M*16, np.rint(M*16))
rank = sp.Matrix(np.rint(M*16).astype(np.int64).tolist()).rank()
assert rank == 4
print("Exact rank of non-invariant missing-normal components:", rank)
print("Changed units:", changed.tolist())

assert A.dtype == b.dtype == np.float64
assert np.isfinite(A).all() and np.isfinite(b).all()
assert max(np.max(np.abs(A)), np.max(np.abs(b))) <= 1e6
np.savez("/work/answer.npz", W1=A, b1=b)
print("Saved /work/answer.npz")
