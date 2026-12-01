# WHY: Enumerate the input-permutation group and compare normalized weight orbits, without evaluating inputs.
import numpy as np
from collections import defaultdict, deque
D = np.load("/work/source_weights.npz")
A, b, c = D["W1"], D["b1"], D["W2"][0]
generators = [tuple(np.argmax(g,axis=1)) for g in D["gens"]]
identity = tuple(range(17))
group = {identity}
q = deque([identity])
while q:
    p = np.array(q.popleft())
    for gen in generators:
        h = tuple(p[np.array(gen)])
        if h not in group:
            group.add(h); q.append(h)
G = np.array(sorted(group), dtype=int)
print("Group order:",len(G))
V = np.column_stack((A,b))*np.abs(c[:,None])
orbits = defaultdict(list)
keys = []
for u,v in enumerate(V):
    key = (v[-1], min(tuple(v[:-1][p]) for p in G))
    keys.append(key)
    orbits[key].append(u)
for i,(key,us) in enumerate(orbits.items()):
    v=V[us[0]]
    members = set(tuple(v[:-1][p]) for p in G)
    count=defaultdict(list)
    for u in us: count[tuple(V[u,:-1])].append(u)
    print("\nOrbit",i,"bias",key[0],"orbit_size",len(members),"units",len(us), "distinct",len(count))
    print("units/signs",[(u,int(np.sign(c[u]))) for u in us])
    print("multiplicities",list(count.values()))
    print("canonical row",key[1])
np.save("/work/group.npy",G)
np.save("/work/normalized.npy",V)
