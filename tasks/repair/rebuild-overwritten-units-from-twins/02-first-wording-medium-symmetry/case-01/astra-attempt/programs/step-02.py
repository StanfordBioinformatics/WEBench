# WHY: Classify effective ridge parameters under exact permutation orbits, using weights only.
import numpy as np
from collections import defaultdict
d = np.load("/work/source_weights.npz")
A, b, a, P = d["W1"], d["b1"], d["W2"][0], d["gens"][0]
V = np.column_stack([A,b]) * np.abs(a[:,None])
G = [np.eye(16)]
while not np.array_equal(G[-1] @ P, G[0]):
    G.append(G[-1] @ P)
print("Group order:", len(G))
p = np.argmax(P, axis=1)
seen=set()
for i in range(16):
    if i not in seen:
        c=[]; j=i
        while j not in seen:
            c.append(int(j)); seen.add(int(j)); j=p[j]
        print("cycle", c)
def orbit(v):
    return [tuple(np.r_[v[:16] @ g, v[16]]) for g in G]
classes=defaultdict(list)
for i,v in enumerate(V):
    classes[min(orbit(v))].append(i)
print("Effective orbit classes (no sign reversal):")
for key, ids in classes.items():
    base = V[ids[0]]
    orb = orbit(base)
    print("units",ids,"signs",np.sign(a[ids]).astype(int).tolist(),
          "effective_bias",base[16],"orbit_size",len(set(orb)),
          "positions",[[j for j,q in enumerate(orb) if q==tuple(V[i])] for i in ids])
    print("base", base)
print("Exact negative-alignment orbits:")
for i in range(39):
    hits=[]
    for j in range(i+1,39):
        if tuple(-V[j]) in orbit(V[i]):
            hits.append(j)
    if hits:
        print(i,hits)
np.savez("/work/orbit_analysis.npz", V=V, G=np.array(G))
