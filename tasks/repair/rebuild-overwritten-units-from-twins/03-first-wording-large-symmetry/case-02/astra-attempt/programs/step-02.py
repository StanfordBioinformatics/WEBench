# WHY: Enumerate the generated permutation group and compare effective affine-weight orbits; no network inputs or activations are evaluated.
import numpy as np
from collections import deque, defaultdict
D = np.load("/work/source_weights.npz")
W1, b1, c = D["W1"], D["b1"], D["W2"][0]
perms = [tuple(np.argmax(g, axis=0)) for g in D["gens"]]
ident = tuple(range(W1.shape[1]))
group, seen, queue = [], {ident}, deque([ident])
while queue:
    p = queue.popleft()
    group.append(p)
    for q in perms:
        r = tuple(p[q[j]] for j in range(len(p)))
        if r not in seen:
            seen.add(r)
            queue.append(r)
G = np.asarray(group, dtype=int)
A = np.column_stack((W1, b1)) * np.abs(c)[:, None]
def orbit(a):
    return {tuple(np.r_[a[p], a[-1]]) for p in G}
by_orbit = defaultdict(list)
for u, a in enumerate(A):
    by_orbit[(int(np.sign(c[u])), min(orbit(a)))].append(u)
print("Group order:", len(G))
for k, units in by_orbit.items():
    allrows = orbit(A[units[0]])
    present = {tuple(A[u]) for u in units}
    print("\nUnits:", units, "sign:", k[0], "orbit size:", len(allrows),
          "distinct present:", len(present), "missing:", len(allrows-present))
    print("Effective bias:", A[units[0],-1])
    if len(units) < 5:
        print("Effective representative:", A[units[0]])
        print("Missing affine weights:")
        for a in sorted(allrows-present):
            print(a)
np.savez("/work/orbit_analysis.npz", G=G, A=A)
