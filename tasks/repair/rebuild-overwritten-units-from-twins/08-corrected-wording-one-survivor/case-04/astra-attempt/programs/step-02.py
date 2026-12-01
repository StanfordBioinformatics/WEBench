# WHY: Enumerate exact weight-permutation orbits and their deficits; this tests structural consistency without running the network.
import numpy as np
from collections import defaultdict, deque
d = np.load("/work/source_weights.npz")
A, b, v = d["W1"], d["b1"], d["W2"][0]
gp = [tuple(np.argmax(g, axis=0)) for g in d["gens"]]
ident = tuple(range(A.shape[1]))
group = {ident}
queue = deque([ident])
while queue:
    p = queue.popleft()
    for q in gp:
        pq = tuple(p[j] for j in q)
        if pq not in group:
            group.add(pq)
            queue.append(pq)
    assert len(group) < 100000, "Group unexpectedly large"
group = sorted(group)
R = A * np.abs(v)[:, None]
c = b * np.abs(v)
orbits = defaultdict(list)
orbit_rows = {}
for i in range(len(b)):
    rows = sorted({tuple(R[i, list(p)]) for p in group})
    key = (int(np.sign(v[i])), float(c[i]), rows[0])
    orbits[key].append(i)
    orbit_rows[key] = rows
print("Group order:", len(group))
print("Sign counts:", {s: int(np.sum(np.sign(v) == s)) for s in (-1, 1)})
for j, (key, units) in enumerate(orbits.items()):
    rows = orbit_rows[key]
    observed = {tuple(R[i]) for i in units}
    print("Orbit", j, "sign", key[0], "bias", key[1], "size", len(rows),
          "units", units, "distinct present", len(observed),
          "missing", len(rows)-len(observed))
    if len(rows) <= 4:
        print(" canonical row", rows[0])
print("Scale-free row/bias duplicates:")
seen = defaultdict(list)
for i in range(len(b)):
    seen[(float(c[i]), tuple(R[i]))].append(i)
print([ids for ids in seen.values() if len(ids) > 1])
np.save("/work/group_permutations.npy", np.array(group, dtype=np.int64))
