# WHY: Analyze permutation orbits of effective affine weights; no inputs or activations are evaluated.
import numpy as np
from collections import defaultdict
d = np.load("/work/given.npz")
A = np.column_stack([d["W1"], d["b1"]])
c = d["W2"][0]
E = np.abs(c)[:,None] * A
P = d["gens"][0]
perms = [np.eye(16)]
while not np.array_equal(perms[-1] @ P, perms[0]):
    perms.append(perms[-1] @ P)
assert len(perms) < 100
print("Group order:", len(perms))
print("Permutation cycles:")
p = np.argmax(P, axis=1)
seen = set()
for i in range(16):
    if i not in seen:
        cyc = []
        j = i
        while j not in seen:
            seen.add(j); cyc.append(j); j = int(p[j])
        print(cyc)
def orbit(e):
    return [tuple(np.r_[e[:-1] @ Q, e[-1]]) for Q in perms]
groups = defaultdict(list)
for u,e in enumerate(E):
    groups[(np.sign(c[u]), min(orbit(e)))].append(u)
for k, us in groups.items():
    base = E[us[0]]
    orb = orbit(base)
    distinct = list(dict.fromkeys(orb))
    print("\nunits", us, "sign",k[0], "orbit size",len(distinct), "effective bias",base[-1])
    print("orbit exponents:", {u: orb.index(tuple(E[u])) for u in us})
    print("missing exponents:", [orb.index(t) for t in distinct if not any(tuple(E[u])==t for u in us)])
    print("effective first row:",base)
print("\nEqual effective rows:")
for i in range(29):
    for j in range(i):
        if np.array_equal(E[i], E[j]) or np.array_equal(E[i],-E[j]):
            print(j, i, "sign", np.sign(E[i] @ E[j]))
np.save("/work/effective.npy",E)
