# WHY: Verify exact hyperplane-orbit defects and whether invariance uniquely fixes missing-row orientations.
import numpy as np
import sympy as sp
from collections import defaultdict
from functools import reduce
from math import gcd
D = np.load("/work/source_weights.npz")
A = np.load("/work/effective.npy")
G = np.load("/work/group.npy")
assert np.array_equal(A*16, np.rint(A*16))
Z = np.rint(A*16).astype(np.int64)
signs = np.sign(D["W2"][0]).astype(int)

def primitive(z):
    d = reduce(gcd, (abs(int(v)) for v in z))
    v = z // d
    orientation = 1 if v[-1] > 0 else -1
    if v[-1] == 0:
        orientation = 1 if v[np.flatnonzero(v)[0]] > 0 else -1
    return tuple(orientation*v), d, orientation

def orbit(v):
    v = np.array(v, dtype=np.int64)
    return sorted(set(tuple(np.r_[v[p], v[-1]]) for p in G))

classes = defaultdict(list)
metadata = []
for i, z in enumerate(Z):
    v, d, o = primitive(z)
    key = tuple(orbit(v))
    classes[key].append(i)
    metadata.append((v, d, o))

singletons = []
incomplete = []
required_coefficient_changes = 0
print("Exact projective-hyperplane orbit audit:")
for orb, ids in classes.items():
    coeffs = {v: 0 for v in orb}
    for i in ids:
        v, d, o = metadata[i]
        coeffs[v] += signs[i]*d  # exact coefficient in units of 1/16
    counts = defaultdict(int)
    for c in coeffs.values():
        counts[c] += 1
    min_changes = len(orb)-max(counts.values())
    required_coefficient_changes += min_changes
    print("units", ids, "orbit size", len(orb), "kink coefficients /16",
          list(coeffs.values()), "minimum changed cells", min_changes)
    if len(orb) == 4 and len(ids) == 1:
        singletons += ids
    if len(orb) == 4 and len(ids) == 3:
        incomplete.append(ids)
print("Minimum changed hyperplane coefficients:", required_coefficient_changes)
print("Available row edits:", int(D["num_damaged"][0]), "(at most two coefficient cells per edit)")
print("Forced damaged units:", singletons)

missing = []
for ids in incomplete:
    rep = ids[0]
    variants = np.column_stack((A[rep][G], np.full(len(G), A[rep,-1])))
    absent = [v for v in variants
              if not any(np.array_equal(v, A[j]) for j in ids)]
    assert len(absent) == 1
    missing.append(absent[0])
    print("Missing effective row from orbit", ids, ":", absent[0])
M = np.array(missing)

# The all-positive-orientation completion has exact orbit closure.
# Flipping a missing row's orientation subtracts its affine form.
# Its linear part must be group-invariant for such a flip to be allowed.
anti = []
for row in M:
    mean = np.mean(row[:-1][G], axis=0)
    anti.append(row[:-1]-mean)
anti = np.array(anti).T
assert np.array_equal(anti*64, np.rint(anti*64))
rank = sp.Matrix(np.rint(anti*64).astype(np.int64)).rank()
print("Exact rank of missing rows' non-invariant linear components:", rank)
valid = []
for mask in range(1 << len(M)):
    flipped = [i for i in range(len(M)) if mask & (1 << i)]
    affine = M[flipped].sum(axis=0) if flipped else np.zeros(16)
    if all(np.array_equal(affine[:-1], affine[:-1][p]) for p in G):
        valid.append(mask)
print("Orientation-flip subsets consistent with invariance:", valid, "(0 means no flips)")
assert rank == 4 and valid == [0]
assert sorted(singletons) == [11, 13, 28, 33]
assert required_coefficient_changes == 8
np.savez("/work/repair_design.npz",
         damaged=np.array(sorted(singletons), dtype=int),
         missing_effective=M)
