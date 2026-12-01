# WHY: Enumerate the permutation group and compare exact weight-orbit membership, without evaluating the network.
import numpy as np
from collections import defaultdict
gens = [tuple(np.argmax(g, axis=0)) for g in W["gens"]]
identity = tuple(range(12))
group = {identity}
todo = [identity]
while todo:
    p = todo.pop()
    for g in gens:
        q = tuple(p[j] for j in g)
        if q not in group:
            group.add(q)
            todo.append(q)
group = sorted(group)
print("Group order:", len(group))
print("Coordinate orbits:", sorted(set(tuple(sorted({p[j] for p in group})) for j in range(12))))
r = np.abs(W["W2"][0])[:,None] * W["W1"]
c = np.abs(W["W2"][0]) * W["b1"]
classes = defaultdict(list)
orbit_map = {}
for u in range(34):
    orbit = sorted(set(tuple(r[u, list(p)]) for p in group))
    key = (int(np.sign(W["W2"][0,u])), float(c[u]), orbit[0])
    classes[key].append(u)
    orbit_map[key] = orbit
for i, (key, ids) in enumerate(sorted(classes.items(), key=lambda kv: min(kv[1]))):
    orbit = orbit_map[key]
    observed = set(tuple(r[u]) for u in ids)
    print("Class", i, "sign", key[0], "bias", key[1],
          "orbit size", len(orbit), "observed units", ids,
          "distinct present", len(observed), "missing", len(orbit)-len(observed))
    print("canonical row:", key[2])
np.savez("/work/orbit_analysis.npz", group=np.array(group,dtype=np.int64))
