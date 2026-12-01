# WHY: Compute exact permutation orbits of weight rows, not network outputs.
import numpy as np
from collections import defaultdict

perms = [tuple(np.argmax(g, axis=0)) for g in W["gens"]]
identity = tuple(range(16))
group = {identity}
queue = [identity]
for p in queue:
    for q in perms:
        pq = tuple(p[j] for j in q)
        if pq not in group:
            group.add(pq)
            queue.append(pq)
            assert len(group) <= 100000, "Unexpectedly large group"
group = sorted(group)
print("Group order:", len(group))
a = np.abs(W["W2"][0])
r = a[:,None] * W["W1"]
c = a * W["b1"]
s = np.sign(W["W2"][0]).astype(int)
classes = defaultdict(list)
orbit_rows = {}
for u in range(34):
    orbit = sorted({tuple(r[u, list(p)]) for p in group})
    key = (int(s[u]), float(c[u]), orbit[0])
    classes[key].append(u)
    orbit_rows[key] = orbit

for k, (key, units) in enumerate(classes.items()):
    rows = orbit_rows[key]
    counts = [sum(tuple(r[u]) == row for u in units) for row in rows]
    print(f"Class {k}: sign={key[0]}, bias={key[1]}, orbit_size={len(rows)}, "
          f"units={units}, present_unique={sum(n>0 for n in counts)}, "
          f"missing={sum(n==0 for n in counts)}, duplicates={sum(max(n-1,0) for n in counts)}")
    print("  positions:", [(u, rows.index(tuple(r[u]))) for u in units])

np.savez("/work/orbit_analysis.npz", group=np.array(group), r=r, c=c, signs=s)
