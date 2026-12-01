# WHY: Use positive homogeneity and input-permutation orbits to compare parameters, without evaluating the network.
import numpy as np
from collections import defaultdict
D = np.load("/work/given.npz")
A = np.column_stack([D["W1"], D["b1"]]) * np.abs(D["W2"][0, :, None])
gens = D["gens"]
I = np.eye(13)
group = [I]
seen = {tuple(I.ravel())}
for P in group:
    for Q in gens:
        R = P @ Q
        key = tuple(R.ravel())
        if key not in seen:
            seen.add(key)
            group.append(R)
G = np.array(group)
print("Group order:", len(G))
print("Coordinate orbits:")
unused = set(range(13))
while unused:
    j = min(unused)
    orb = sorted({int(np.argmax(P[:, j])) for P in G})
    print(orb)
    unused -= set(orb)
buckets = defaultdict(list)
def orbit(a):
    return np.column_stack([np.einsum("j,gjk->gk", a[:13], G), np.full(len(G), a[13])])
for i, a in enumerate(A):
    key = min(map(tuple, orbit(a)))
    buckets[(int(np.sign(D["W2"][0,i])), key)].append(i)
np.set_printoptions(linewidth=220, precision=7, suppress=True)
for (sgn,key), ids in buckets.items():
    size = len(set(map(tuple, orbit(np.array(key)))))
    print("Units", ids, "sign",sgn,"orbit size",size,"canonical",np.array(key))
print("Effective rows:")
for i,a in enumerate(A):
    print(i, int(np.sign(D["W2"][0,i])), a)
np.savez("/work/structure.npz", A=A, G=G)
