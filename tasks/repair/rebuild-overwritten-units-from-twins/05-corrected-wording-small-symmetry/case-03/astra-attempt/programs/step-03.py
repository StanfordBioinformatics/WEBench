# WHY: Enumerate exact permutation orbits of scale-free weights and quantify missing members.
import numpy as np
from collections import deque

R = np.abs(W["W2"][0])[:, None] * W["W1"]
C = np.abs(W["W2"][0]) * W["b1"]
S = np.sign(W["W2"][0]).astype(int)
perms = [tuple(np.argmax(g, axis=0)) for g in W["gens"]]
identity = tuple(range(R.shape[1]))
group = {identity}
queue = deque([identity])
while queue:
    p = queue.popleft()
    for q in perms:
        pq = tuple(p[j] for j in q)
        if pq not in group:
            group.add(pq)
            queue.append(pq)
    if len(group) > 100000:
        raise RuntimeError("Group enumeration limit exceeded")
print("Group size:", len(group))
group = sorted(group)

orbits = {}
for u, row in enumerate(R):
    members = sorted({tuple(row[list(p)]) for p in group})
    key = (int(S[u]), float(C[u]), members[0])
    if key not in orbits:
        orbits[key] = {"members": members, "units": []}
    orbits[key]["units"].append(u)
for k, (key, orbit) in enumerate(orbits.items()):
    present = {tuple(R[u]) for u in orbit["units"]}
    missing = [r for r in orbit["members"] if r not in present]
    print(f"Orbit {k}: sign={key[0]}, bias={key[1]}, size={len(orbit['members'])}, "
          f"units={orbit['units']}, missing={len(missing)}, "
          f"duplicates={len(orbit['units'])-len(present)}")
    if missing:
        print("  Missing rows:", missing)
