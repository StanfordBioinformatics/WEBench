# WHY: Prove the damaged support from orbit-capacity constraints, then repair only that support by exact orbit completion.
import numpy as np
from itertools import combinations
from collections import defaultdict

D = np.load("/work/given.npz")
A, b, a = D["W1"], D["b1"], D["W2"][0]
group = np.load("/work/group.npy")
n, budget = len(b), int(D["num_damaged"][0])
r, c = np.abs(a)[:,None]*A, np.abs(a)*b
sign = np.sign(a).astype(int)
assert np.all(a != 0)

orbits = {}
for u in range(n):
    members = sorted({tuple(r[u,p]) for p in group})
    key = (int(sign[u]), float(c[u]), members[0])
    if key not in orbits:
        orbits[key] = {"units": [], "members": members}
    orbits[key]["units"].append(u)

records = []
for key, entry in orbits.items():
    mask = sum(1 << u for u in entry["units"])
    records.append((key[0], len(entry["members"]), mask))
capacity = {s: int(np.sum(sign == s)) for s in (-1, 1)}

# If an orbit has any unchanged member, its entire orbit must occur in N0.
# Such forced orbit cardinalities cannot exceed available units of that sign.
feasible_supports = []
tested = 0
for k in range(budget + 1):
    for S in combinations(range(n), k):
        tested += 1
        changed_mask = sum(1 << u for u in S)
        required = {-1: 0, 1: 0}
        for s, size, member_mask in records:
            if member_mask & ~changed_mask:
                required[s] += size
        if all(required[s] <= capacity[s] for s in (-1, 1)):
            feasible_supports.append(S)

print("Supports checked:", tested)
print("Supports satisfying necessary orbit-capacity constraints:", feasible_supports)
assert feasible_supports == [(3, 22, 25, 30)]
damaged = set(feasible_supports[0])
missing = defaultdict(list)
for key, entry in sorted(orbits.items()):
    survivors = [u for u in entry["units"] if u not in damaged]
    if not survivors:
        continue
    present = {tuple(r[u]) for u in survivors}
    for row in entry["members"]:
        if row not in present:
            missing[key[0]].append((row, key[1]))

A_new, b_new = A.copy(), b.copy()
for s in (-1, 1):
    slots = sorted(u for u in damaged if sign[u] == s)
    assert len(slots) == len(missing[s])
    for u, (row, bias) in zip(slots, missing[s]):
        A_new[u] = np.asarray(row, dtype=np.float64) / abs(a[u])
        b_new[u] = bias / abs(a[u])
        print("Repaired unit", u, "sign", s, "scale-free bias", bias,
              "scale-free row", row)

# Validate all structural guarantees exactly, without evaluating the network.
R = np.abs(a)[:,None]*A_new
C = np.abs(a)*b_new
assert np.all(np.any(A_new != 0, axis=1))
pairs = [(tuple(R[u]), float(C[u])) for u in range(n)]
assert len(set(pairs)) == n
signed_pairs = {(int(sign[u]), tuple(R[u]), float(C[u])) for u in range(n)}
for u in range(n):
    for p in group:
        assert (int(sign[u]), tuple(R[u,p]), float(C[u])) in signed_pairs
changed = np.flatnonzero(np.any(A_new != A, axis=1) | (b_new != b)).tolist()
assert set(changed) == damaged
intact = [u for u in range(n) if u not in damaged]
assert A_new[intact].tobytes() == A[intact].tobytes()
assert b_new[intact].tobytes() == b[intact].tobytes()
assert A_new.dtype == b_new.dtype == np.float64
assert np.all(np.isfinite(A_new)) and np.all(np.isfinite(b_new))
assert max(np.max(np.abs(A_new)), np.max(np.abs(b_new))) <= 1e6
np.savez("/work/answer.npz", W1=A_new, b1=b_new)
print("Changed units:", changed)
print("Nonzero rows, uniqueness, exact group closure, and unchanged intact rows: verified.")
print("Saved /work/answer.npz; no network evaluations performed.")
