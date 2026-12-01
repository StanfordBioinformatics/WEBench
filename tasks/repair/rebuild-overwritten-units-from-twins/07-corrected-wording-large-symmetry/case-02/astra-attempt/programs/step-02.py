# WHY: Enumerate permutation orbits of weights, without evaluating network outputs or activations.
import numpy as np
from collections import deque, defaultdict
z = np.load("/work/source_weights.npz")
A, b, w = z["W1"], z["b1"], z["W2"][0]
gens = [tuple(np.argmax(g, axis=0)) for g in z["gens"]]
identity = tuple(range(A.shape[1]))
group = {identity}
queue = deque([identity])
while queue:
    p = queue.popleft()
    for g in gens:
        q = tuple(p[g[j]] for j in range(len(p)))
        if q not in group:
            group.add(q)
            queue.append(q)
group = sorted(group)
print("Generator index maps:", gens)
print("Group order:", len(group))
R = np.abs(w)[:, None] * A
C = np.abs(w) * b

def orbit(r):
    return sorted({tuple(r[list(p)]) for p in group})

classes = defaultdict(list)
orbits = {}
for u in range(len(b)):
    o = orbit(R[u])
    key = (int(np.sign(w[u])), float(C[u]), o[0])
    classes[key].append(u)
    orbits[key] = o
for k, units in sorted(classes.items(), key=lambda kv:min(kv[1])):
    o = orbits[k]
    present = {tuple(R[u]) for u in units}
    print("Units", units, "sign", k[0], "bias", k[1],
          "orbit size", len(o), "distinct present", len(present),
          "missing", len(set(o)-present))
    if len(o) <= 12:
        for row in o:
            us = [u for u in units if tuple(R[u]) == row]
            print(" ", us or "MISSING", row)

unsigned = defaultdict(list)
for u in range(len(b)):
    unsigned[(float(C[u]), orbit(R[u])[0])].append(u)
print("Unsigned orbit classes:", list(unsigned.values()))
np.save("/work/group.npy", np.array(group, dtype=np.int64))
