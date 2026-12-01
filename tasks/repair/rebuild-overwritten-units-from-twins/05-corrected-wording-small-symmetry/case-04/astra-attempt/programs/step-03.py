# WHY: Classify exact weight orbits under the supplied generators; no network evaluations.
import numpy as np
from collections import defaultdict, deque
D = np.load("/work/given.npz")
A, b, v, G = D["W1"], D["b1"], D["W2"][0], D["gens"]
R, C = np.abs(v)[:, None]*A, np.abs(v)*b
perms = [tuple(np.argmax(P, axis=0)) for P in G]
ident = tuple(range(A.shape[1]))
group, queue = {ident}, deque([ident])
while queue:
    p = queue.popleft()
    for q in perms:
        pq = tuple(p[j] for j in q)
        if pq not in group:
            group.add(pq)
            queue.append(pq)
    if len(group) > 100000:
        raise RuntimeError("Group enumeration limit exceeded")
group = sorted(group)
print("Group order:", len(group))
print("Group permutations:", group)

orbits = {}
for u in range(len(b)):
    rows = sorted({tuple(R[u, list(p)]) for p in group})
    key = (int(np.sign(v[u])), float(C[u]), rows[0])
    if key not in orbits:
        orbits[key] = {"rows": rows, "units": []}
    orbits[key]["units"].append(u)

records = []
for i, ((sign, bias, canonical), o) in enumerate(sorted(orbits.items())):
    present = {tuple(R[u]) for u in o["units"]}
    missing = [r for r in o["rows"] if r not in present]
    print(f"Orbit {i}: sign={sign:+d}, c={bias}, size={len(o['rows'])}, "
          f"present={o['units']}, missing={len(missing)}")
    records.append(dict(sign=sign, bias=bias, rows=o["rows"],
                        units=o["units"], missing=missing))
np.savez("/work/group.npz", permutations=np.array(group, dtype=np.int64))
import json
with open("/work/orbits.json", "w") as f:
    json.dump(records, f)
print("Sign counts:", {s: int(np.sum(np.sign(v)==s)) for s in [-1,1]})
print("All scale-free numbers are multiples of 1/16:",
      bool(np.all(R*16 == np.rint(R*16)) and np.all(C*16 == np.rint(C*16))))
