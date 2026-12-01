# WHY: Determine exact scale-free row orbits using only weight permutations, without evaluating the network.
import numpy as np
from collections import defaultdict
gens = np.asarray(W["gens"])
perms = [tuple(np.argmax(g, axis=0)) for g in gens]
for g, p in zip(gens, perms):
    assert np.array_equal(g, np.eye(15)[np.array(p), :].T)
identity = tuple(range(15))
group = {identity}
queue = [identity]
while queue:
    p = queue.pop()
    for q in perms:
        t = tuple(p[j] for j in q)
        if t not in group:
            group.add(t)
            queue.append(t)
    assert len(group) < 100000, "Unexpectedly large group"
group = sorted(group)
print("Group size:", len(group))
a = np.abs(np.asarray(W["W2"])[0])
s = np.sign(W["W2"][0]).astype(int)
assert np.all(a > 0)
r = a[:, None] * W["W1"]
c = a * W["b1"]
buckets = defaultdict(list)
members = {}
for u in range(36):
    orbit = {tuple(r[u, list(p)]) for p in group}
    key = (int(s[u]), float(c[u]), min(orbit))
    buckets[key].append(u)
    members[key] = orbit
missing_all = []
for i, (key, units) in enumerate(sorted(buckets.items())):
    observed = {tuple(r[u]) for u in units}
    missing = sorted(members[key] - observed)
    print("Orbit", i, "sign/bias", key[:2], "size", len(members[key]),
          "units", units, "missing", len(missing),
          "duplicates", len(units)-len(observed))
    if len(units) >= 2 and missing:
        for row in missing:
            print("  Missing row:", row)
            missing_all.append((key[0], key[1], row))
np.savez("/work/orbit_analysis.npz",
         group=np.array(group, dtype=np.int64), r=r, c=c, signs=s)
