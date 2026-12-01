# WHY: Find exact permutation orbits of effective affine weight vectors; this uses weights only, not network evaluations.
import numpy as np
from collections import defaultdict, deque
z = np.load("/work/given.npz")
A = np.column_stack((z["W1"], z["b1"]))
c = z["W2"].ravel()
E = A * np.abs(c[:, None])
gens = z["gens"].astype(np.int64)
identity = np.eye(14, dtype=np.int64)
seen = {tuple(identity.ravel()): identity}
todo = deque([identity])
while todo:
    p = todo.popleft()
    for g in gens:
        q = p @ g
        key = tuple(q.ravel())
        if key not in seen:
            seen[key] = q
            todo.append(q)
G = np.stack(list(seen.values()))
print("Group order:", len(G))
def orbit(v):
    return sorted(set(tuple(np.r_[v[:14] @ p, v[14]]) for p in G))
families = defaultdict(list)
for u, v in enumerate(E):
    families[orbit(v)[0]].append(u)
metadata = []
for j, (key, units) in enumerate(families.items()):
    orb = orbit(np.array(key))
    existing = set(tuple(E[u]) for u in units)
    missing = [v for v in orb if v not in existing]
    signs = [int(np.sign(c[u])) for u in units]
    print(f"Family {j}: units={units}, signs={signs}, orbit_size={len(orb)}, distinct_present={len(existing)}, missing={len(missing)}")
    print("  representative:", np.array(key))
    if len(missing) <= 4:
        print("  missing:", np.array(missing))
    metadata.append((units, orb, missing))
np.savez("/work/orbits.npz", group=G, effective=E)
