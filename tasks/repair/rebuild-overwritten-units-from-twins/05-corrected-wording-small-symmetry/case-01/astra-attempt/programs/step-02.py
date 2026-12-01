# WHY: Enumerate exact permutation orbits of scale-free weight/bias pairs and locate structural inconsistencies.
import numpy as np
from collections import defaultdict
D = np.load("/work/given.npz")
A, b, a = D["W1"], D["b1"], D["W2"][0]
gens = [tuple(np.argmax(P, axis=0)) for P in D["gens"]]
identity = tuple(range(A.shape[1]))
group = {identity}
pending = [identity]
while pending:
    p = pending.pop()
    for q in gens:
        t = tuple(p[q[j]] for j in range(len(p)))
        if t not in group:
            group.add(t)
            pending.append(t)
group = sorted(group)
print("Group order:", len(group))
print("Group permutations:", group)
r, c = np.abs(a)[:,None]*A, np.abs(a)*b
orbits = defaultdict(list)
members = {}
for u in range(len(b)):
    orb = sorted({tuple(r[u,list(p)]) for p in group})
    key = (int(np.sign(a[u])), float(c[u]), orb[0])
    orbits[key].append(u)
    members[key] = orb
for i, (key, units) in enumerate(sorted(orbits.items())):
    present = {tuple(r[u]) for u in units}
    missing = [row for row in members[key] if row not in present]
    print("Orbit", i, "sign", key[0], "bias", key[1],
          "size", len(members[key]), "present units", units,
          "distinct present", len(present), "missing", len(missing))
    if missing:
        print("  Missing scale-free rows:", missing)
np.save("/work/group.npy", np.array(group, dtype=np.int64))
