# WHY: Enumerate exact permutation orbits of weights and certify damage using missing-member counts.
import numpy as np
from collections import defaultdict
A = np.load("/work/source_weights.npz")
r = np.abs(A["W2"][0])[:, None] * A["W1"]
c = np.abs(A["W2"][0]) * A["b1"]
s = np.sign(A["W2"][0]).astype(int)
generators = [tuple(np.argmax(g, axis=0)) for g in A["gens"]]

identity = tuple(range(14))
group = {identity}
queue = [identity]
for p in queue:
    for g in generators:
        q = tuple(p[j] for j in g)
        if q not in group:
            group.add(q)
            queue.append(q)
perms = sorted(group)
print("Group order:", len(perms))

clusters = defaultdict(list)
orbits = {}
for u in range(37):
    orb = {tuple(r[u, list(p)]) for p in perms}
    key = (int(s[u]), float(c[u]), min(orb))
    clusters[key].append(u)
    orbits[key] = orb

forced = []
missing_counts = defaultdict(int)
for k, units in sorted(clusters.items(), key=lambda kv: min(kv[1])):
    orb = orbits[k]
    observed = {tuple(r[u]) for u in units}
    missing = orb - observed
    impossible_to_keep = len(missing) > 6
    print("units", units, "sign", k[0], "bias", k[1],
          "orbit_size", len(orb), "missing", len(missing),
          "FORCED DAMAGED" if impossible_to_keep else "")
    if impossible_to_keep:
        forced.extend(units)
    else:
        missing_counts[k[0]] += len(missing)
        for row in sorted(missing):
            print("  required row:", list(row))
print("Forced damaged units:", sorted(forced))
print("Missing intact-orbit slots by sign:", dict(missing_counts))
print("Forced damaged slots by sign:",
      {sign: sum(s[u] == sign for u in forced) for sign in [-1, 1]})
np.save("/work/group_permutations.npy", np.array(perms, dtype=np.int64))
np.save("/work/forced_damaged.npy", np.array(sorted(forced), dtype=np.int64))
