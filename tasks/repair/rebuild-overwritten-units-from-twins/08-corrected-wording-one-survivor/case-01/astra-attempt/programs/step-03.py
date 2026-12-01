# WHY: Enumerate group and scale-free hidden-unit orbits to identify exact symmetry gaps using only weights.
import numpy as np
from collections import deque
z = np.load("/work/given.npz")
A, b, out, gens = z["W1"], z["b1"], z["W2"][0], z["gens"]
perms = [tuple(np.argmax(g, axis=0).tolist()) for g in gens]
ident = tuple(range(A.shape[1]))
group = {ident}
queue = deque([ident])
while queue:
    p = queue.popleft()
    for q in perms:
        pq = tuple(p[j] for j in q)
        if pq not in group:
            group.add(pq)
            queue.append(pq)
    if len(group) > 100000:
        raise RuntimeError("Group enumeration safety limit")
print("Generator index permutations:", perms)
print("Group size:", len(group))
R = np.abs(out[:,None]) * A
C = np.abs(out) * b
orbits = {}
for u in range(len(b)):
    rows = {tuple(R[u, list(p)]) for p in group}
    key = (int(np.sign(out[u])), float(C[u]), min(rows))
    if key not in orbits:
        orbits[key] = {"rows": rows, "units": []}
    orbits[key]["units"].append(u)
for k, (key, entry) in enumerate(orbits.items()):
    sign, bias, rep = key
    units = entry["units"]
    distinct = {tuple(R[u]) for u in units}
    print("Orbit", k, "sign", sign, "bias", bias, "size", len(entry["rows"]),
          "observed", len(units), "distinct", len(distinct), "missing", len(entry["rows"]-distinct),
          "units", units)
    print(" canonical row:", rep)
np.savez("/work/group.npz", perms=np.array(sorted(group), dtype=np.int64))
