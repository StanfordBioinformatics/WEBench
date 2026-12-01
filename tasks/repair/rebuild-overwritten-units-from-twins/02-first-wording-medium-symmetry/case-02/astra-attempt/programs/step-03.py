# WHY: Certify the damaged indices using exact hyperplane-orbit constraints, and rule out orientation ambiguity.
import numpy as np
import sympy as sp
from collections import defaultdict
from itertools import combinations
from functools import reduce
from math import gcd

data = np.load("/work/orbit_analysis.npz")
A, powers = data["A"], data["powers"]
assert np.array_equal(A * 16, np.rint(A * 16))
Z = np.rint(A * 16).astype(np.int64)

def primitive(z):
    g = reduce(gcd, map(abs, map(int, z)))
    v = z // g
    if v[np.flatnonzero(v)[0]] < 0:
        v = -v
    return tuple(map(int, v)), g

def orbit(z):
    return sorted({
        primitive(np.r_[z[:18] @ q.astype(np.int64), z[18]])[0]
        for q in powers
    })

groups = defaultdict(list)
for u, z in enumerate(Z):
    groups[tuple(orbit(z))].append(u)

labels = np.empty(35, dtype=int)
sizes, counts = [], []
for j, (orb, units) in enumerate(groups.items()):
    labels[units] = j
    sizes.append(len(orb))
    counts.append(len(units))
    keys = [primitive(Z[u])[0] for u in units]
    coeffs = [int(np.sign(W["W2"][0,u])) * primitive(Z[u])[1] for u in units]
    assert len(set(keys)) == len(keys)
    assert len(set(coeffs)) == 1
    print("Hyperplane orbit:", units, "size:", len(orb), "coefficient /16:", coeffs[0])

sizes, counts = np.array(sizes), np.array(counts)
feasible_sets = []
for damaged in combinations(range(35), 4):
    removed = np.bincount(labels[list(damaged)], minlength=len(groups))
    remaining = counts - removed
    # Each surviving orbit needs either its absent phases filled, or every
    # surviving kink canceled. One new unit can change only one hyperplane.
    lower_bound = int(np.minimum(remaining, sizes - remaining).sum())
    if lower_bound <= 4:
        feasible_sets.append((damaged, lower_bound))
print("Four-row sets allowing completion within four replacement units:", feasible_sets)
assert feasible_sets == [((12, 15, 19, 31), 4)]

missing = []
for rep in [0, 1, 4, 13]:
    absent = []
    for k,q in enumerate(powers):
        a = np.r_[A[rep,:18] @ q, A[rep,18]]
        if not any(np.array_equal(a, row) for row in A):
            absent.append((k,a))
    assert len(absent) == 1
    k,a = absent[0]
    missing.append(a)
    print("Missing row from representative", rep, "at generator power", k,
          "output sign", int(np.sign(W["W2"][0,rep])))
missing = np.array(missing)

# Flipping an affine form changes its ReLU contribution by an affine term.
# Such a term is invariant only if its input-weight row is fixed by P.
P = powers[1].astype(np.int64)
M = np.rint(missing[:,:18] * 16).astype(np.int64)
residual = M @ P - M
rank = sp.Matrix(residual.tolist()).rank()
print("Exact rank of missing-row noninvariant components:", rank)
assert rank == 4
np.savez("/work/repair_design.npz", missing=missing,
         damaged=np.array([12,15,19,31], dtype=np.int64))
