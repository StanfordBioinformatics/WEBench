# WHY: Enumerate exact group orbits of the supplied weights, without evaluating any network.
import numpy as np
from collections import deque

R = np.abs(W["W2"][0])[:,None] * W["W1"]
C = np.abs(W["W2"][0]) * W["b1"]
S = np.sign(W["W2"][0]).astype(int)
gens = [tuple(np.argmax(g, axis=0)) for g in W["gens"]]
identity = tuple(range(R.shape[1]))
group = {identity}
queue = deque([identity])
while queue:
    p = queue.popleft()
    for q in gens:
        pq = tuple(p[j] for j in q)
        if pq not in group:
            group.add(pq)
            queue.append(pq)
    if len(group) > 100000:
        raise RuntimeError("Group exceeds enumeration cap")
group = sorted(group)
print("Group order:", len(group))
print("Generator permutations:", gens)

orbits = {}
for i, row in enumerate(R):
    orbit = frozenset(tuple(row[list(p)]) for p in group)
    key = (int(S[i]), float(C[i]), min(orbit))
    if key not in orbits:
        orbits[key] = {"rows": orbit, "indices": []}
    orbits[key]["indices"].append(i)

records = []
for j, (key, data) in enumerate(orbits.items()):
    sign, bias, canonical = key
    inds = data["indices"]
    observed = set(tuple(R[i]) for i in inds)
    missing = data["rows"] - observed
    print(f"Orbit {j}: sign={sign}, bias={bias}, size={len(data['rows'])}, observed={inds}, distinct={len(observed)}, missing={len(missing)}")
    records.append({
        "sign": sign, "bias": bias,
        "rows": sorted(data["rows"]), "indices": inds,
        "missing": sorted(missing)
    })
import pickle
with open("/work/orbits.pkl", "wb") as f:
    pickle.dump({"group": group, "records": records}, f)
