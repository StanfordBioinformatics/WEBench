# WHY: Enumerate the input-permutation group and compare normalized affine weight orbits.
import numpy as np
from collections import defaultdict
d = np.load("/work/source_weights.npz")
A = np.column_stack([d["W1"], d["b1"]])
c = d["W2"].ravel()
T = A * np.abs(c[:, None])
gp = [tuple(np.argmax(g, axis=0)) for g in d["gens"]]
ident = tuple(range(12))
seen = {ident}
todo = [ident]
while todo:
    p = np.array(todo.pop())
    for g in gp:
        q = tuple(p[list(g)])
        if q not in seen:
            seen.add(q)
            todo.append(q)
    if len(seen) > 200000:
        raise RuntimeError("Group too large")
G = np.array(sorted(seen))
np.save("/work/group.npy", G)
print("Group order", len(G), "generators", gp)
print("Coordinate orbits", sorted({tuple(sorted(set(G[:, j]))) for j in range(12)}))
def orbitkey(t):
    return min(tuple(np.r_[t[g], t[12]]) for g in G)
groups = defaultdict(list)
for i, t in enumerate(T):
    groups[orbitkey(t)].append(i)
for j, (key, inds) in enumerate(groups.items()):
    print("\nORBIT", j, "members", inds)
    print("norm b", key[-1], "out signs", np.sign(c[inds]))
    print("canonical normalized affine", key)
    print("orbit size", len({tuple(np.r_[np.array(key)[g], key[12]]) for g in G}))
print("\nNormalized rows:")
for i in range(36):
    print(i, "sign", int(np.sign(c[i])), T[i].tolist())
