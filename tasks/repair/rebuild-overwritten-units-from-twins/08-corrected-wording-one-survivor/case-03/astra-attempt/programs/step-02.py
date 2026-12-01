# WHY: Identify damaged units using exact orbit closure and the eight-unit repair budget.
import numpy as np
from collections import deque, defaultdict

D = np.load("/work/source_weights.npz")
A, b, v = D["W1"], D["b1"], D["W2"][0]
R, c = np.abs(v)[:, None] * A, np.abs(v) * b
generators = [tuple(np.argmax(g, axis=0)) for g in D["gens"]]
identity = tuple(range(A.shape[1]))
seen, queue = {identity}, deque([identity])
while queue:
    p = queue.popleft()
    for g in generators:
        q = tuple(p[j] for j in g)
        if q not in seen:
            seen.add(q)
            queue.append(q)
perms = np.array(sorted(seen), dtype=np.int64)
print("Exact group order:", len(perms))
np.save("/work/group_perms.npy", perms)

orbits = {}
members = defaultdict(list)
for u in range(len(b)):
    rows = {tuple(R[u, p]) for p in perms}
    key = (int(np.sign(v[u])), float(c[u]), min(rows))
    orbits[key] = rows
    members[key].append(u)

forced = []
for k, units in sorted(members.items(), key=lambda item: min(item[1])):
    present = {tuple(R[u]) for u in units}
    missing = len(orbits[k] - present)
    print("units", units, "sign", k[0], "bias", k[1],
          "orbit size", len(orbits[k]), "present", len(present),
          "missing", missing)
    if missing > int(D["num_damaged"][0]):
        forced.extend(units)
print("Provably damaged units:", sorted(forced))
print("Count:", len(forced))
np.save("/work/forced_damaged.npy", np.array(sorted(forced), dtype=np.int64))
