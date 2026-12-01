# WHY: Enumerate exact permutation orbits of scale-free weights and locate structural inconsistencies.
import numpy as np
from collections import defaultdict, deque
d = np.load("/work/source_weights.npz")
w1, b1, w2, gens = d["W1"], d["b1"], d["W2"][0], d["gens"]
perms = [tuple(np.argmax(g, axis=0)) for g in gens]
identity = tuple(range(w1.shape[1]))
group = {identity}
queue = deque([identity])
while queue:
    p = queue.popleft()
    for g in perms:
        q = tuple(p[j] for j in g)
        if q not in group:
            group.add(q)
            queue.append(q)
group = sorted(group)
print("Group order:", len(group))
print("Group permutations:", group)
a = np.abs(w2)
r, c = a[:,None]*w1, a*b1
orbit_units = defaultdict(list)
orbits = {}
for u in range(len(b1)):
    rows = sorted({tuple(r[u, list(p)]) for p in group})
    key = (int(np.sign(w2[u])), float(c[u]), rows[0])
    orbit_units[key].append(u)
    orbits[key] = rows
records = []
for k, (key, units) in enumerate(sorted(orbit_units.items())):
    rows = orbits[key]
    present = {tuple(r[u]) for u in units}
    missing = [row for row in rows if row not in present]
    records.append(dict(sign=key[0], bias=key[1], rows=rows, units=units, missing=missing))
    print("Orbit", k, "sign", key[0], "bias", key[1],
          "size", len(rows), "present", units, "missing", len(missing))
print("Distinct scaled row/bias pairs:",
      len({(tuple(r[u]), float(c[u])) for u in range(len(b1))}))
import pickle
with open("/work/orbits.pkl", "wb") as f:
    pickle.dump(dict(group=group, records=records), f)
