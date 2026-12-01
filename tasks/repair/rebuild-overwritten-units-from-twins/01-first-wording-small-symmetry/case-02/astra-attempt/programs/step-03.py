# WHY: Certify the damaged-unit set using exact hyperplane-orbit counts, then test uniqueness of the missing orientations by exact linear algebra.
import numpy as np
import sympy as sp
from collections import defaultdict
from math import gcd, comb
from functools import reduce

S = np.load("/work/structure.npz")
A, signs, group = S["A"], S["signs"], S["group"]
Q = np.rint(16*A).astype(np.int64)
assert np.array_equal(Q/16.0, A)

def transform(q, p):
    return tuple(int(v) for v in q[np.r_[p, 14]])

def primitive(q):
    q = np.asarray(q, dtype=np.int64).copy()
    q //= reduce(gcd, (abs(int(v)) for v in q))
    first = next(int(v) for v in q if v)
    if first < 0:
        q = -q
    return tuple(int(v) for v in q)

def plane_key(q):
    return min(primitive(np.array(transform(q, p))) for p in group)

classes = defaultdict(list)
for u, q in enumerate(Q):
    classes[plane_key(q)].append(u)

info = []
print("Hyperplane classes and lower bounds on units needed after d changes:")
for key, us in classes.items():
    orbit = {primitive(np.array(transform(np.array(key), p))) for p in group}
    retained_planes = {primitive(Q[u]) for u in us}
    assert len(retained_planes) == len(us)
    m, n = len(orbit), len(us)
    costs = [min(m, 2*(n-d)) for d in range(n+1)]
    info.append((us, m, costs))
    print(" units", us, "orbit size", m, "costs[d] =", costs)

# A nonzero invariant kink orbit needs >=m units. If its kinks cancel
# instead, each retained distinct hyperplane needs another unit: >=2r.
# Sum these lower bounds over disjoint hyperplane orbits.
dp = {(0, 0): (1, [])}
for us, m, costs in info:
    nxt = {}
    for (used, cost), (count, path) in dp.items():
        for d, extra in enumerate(costs):
            if used+d > 5:
                continue
            state = (used+d, cost+extra)
            ways = count*comb(len(us), d)
            if state in nxt:
                old_count, old_path = nxt[state]
                nxt[state] = (old_count+ways, old_path)
            else:
                nxt[state] = (ways, path+[d])
    dp = nxt
feasible = [(state, count, path) for state, (count, path) in dp.items()
            if state[0] == 5 and state[1] <= 40]
print("\nFeasible damage allocations under the unit-count lower bound:", feasible)
assert len(feasible) == 1 and feasible[0][1] == 1
allocation = feasible[0][2]
damaged = sorted(u for (us, _, _), d in zip(info, allocation) for u in (us if d else []))
assert all(d in (0, len(us)) for (us, _, _), d in zip(info, allocation))
print("Uniquely forced damaged units:", damaged)

# Work with the actual signed, output-rescaled rows after excluding damage.
intact = [u for u in range(40) if u not in damaged]
exact_classes = defaultdict(list)
for u in intact:
    key = (int(signs[u]), min(transform(Q[u], p) for p in group))
    exact_classes[key].append(u)

missing, missing_signs = [], []
for (sgn, key), us in exact_classes.items():
    expected = {transform(np.array(key), p) for p in group}
    present = {tuple(int(v) for v in Q[u]) for u in us}
    absent = sorted(expected-present)
    for q in absent:
        missing.append(q)
        missing_signs.append(sgn)
        print("Missing from units", us, "sign", sgn, "rescaled affine row", np.array(q)/16)

M = np.array(missing, dtype=np.int64)
assert M.shape == (5, 15)
D = 4*M[:, :14] - sum(M[:, p] for p in group)
rank = sp.Matrix(D.tolist()).rank()
print("Exact rank of the five non-invariant missing-row components:", rank)
assert rank == 5
print("Full rank rules out every nonempty set of orientation flips preserving invariance.")
np.savez("/work/repair_plan.npz", damaged=np.array(damaged), missing=M/16.0,
         missing_signs=np.array(missing_signs), exact_orientation_rank=np.array(rank))
