# WHY: Enumerate exact permutation orbits and detect rows whose required orbit completion exceeds the four-unit repair budget.
import numpy as np
from collections import defaultdict

perms = [tuple(np.argmax(g, axis=0)) for g in W["gens"]]
identity = tuple(range(13))
group = {identity}
queue = [identity]
for p in queue:
    for q in perms:
        pq = tuple(p[q[j]] for j in range(13))
        if pq not in group:
            group.add(pq)
            queue.append(pq)
group = sorted(group)
print("Group order:", len(group))
print("Generators (row-vector indexing):", perms)
assert all(np.array_equal(W["gens"][k], np.eye(13)[:,perms[k]]) for k in range(2))

a = np.abs(W["W2"][0])
s = np.sign(W["W2"][0]).astype(int)
r = a[:,None] * W["W1"]
c = a * W["b1"]
assert np.all(a > 0)
keys = [(int(s[u]), float(c[u]), tuple(r[u])) for u in range(40)]
families = defaultdict(list)
orbits = {}
for u in range(40):
    orbit = {(int(s[u]), float(c[u]), tuple(r[u,list(p)])) for p in group}
    canon = min(orbit)
    families[canon].append(u)
    orbits[canon] = orbit
current = set(keys)
forced = []
for number, (canon, units) in enumerate(sorted(families.items(), key=lambda x:min(x[1]))):
    orbit = orbits[canon]
    missing = sorted(orbit-current)
    print("Family", number, "units", units,
          "sign", canon[0], "scaled bias", canon[1],
          "orbit size", len(orbit), "missing", len(missing))
    if len(missing) > int(W["num_damaged"][0]):
        forced.extend(units)
print("Forced damaged units:", sorted(forced))
np.savez("/work/orbit_analysis.npz",
         group=np.array(group, dtype=np.int64),
         damaged=np.array(sorted(forced), dtype=np.int64))
