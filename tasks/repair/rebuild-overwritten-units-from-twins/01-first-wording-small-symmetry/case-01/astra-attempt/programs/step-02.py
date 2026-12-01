# WHY: Group and normalize affine weight vectors to expose exact permutation orbits and opposite-orientation twins.
import numpy as np
from functools import reduce
from math import gcd
from collections import defaultdict
D = np.load("/work/source_weights.npz")
A = np.column_stack([D["W1"], D["b1"]])
c = D["W2"].ravel()
gs = [tuple(np.argmax(g, axis=0)) for g in D["gens"]]
ident = tuple(range(12))
group = {ident}
while True:
    new = group | {tuple(np.array(p)[list(q)]) for p in group for q in gs}
    if new == group:
        break
    group = new
group = sorted(group)
print("Group order:", len(group))
for j,p in enumerate(group):
    print(j, p)
np.save("/work/group.npy", np.array(group, dtype=int))
V = np.abs(c[:,None])*A
print("\nWeighted affine rows (|W2|*[W1,b1]):")
for i in range(38):
    print(i, "sign", int(np.sign(c[i])), V[i])

def primitive(v):
    ints = np.rint(v*128).astype(np.int64)
    assert np.array_equal(ints / 128, v)
    g = reduce(gcd, map(abs, ints))
    prim = ints // g
    orient = 1 if prim[np.flatnonzero(prim)[0]] > 0 else -1
    return tuple(orient*prim), orient*g/128

bins = defaultdict(list)
for i,v in enumerate(A):
    forms = []
    for p in group:
        pr, scale = primitive(v[list(p)+[12]])
        forms.append(pr)
    canonical = min(forms)
    bins[canonical].append(i)
print("\nProjective group-orbit classes:")
for k,ids in bins.items():
    print("units", ids)
    for i in ids:
        pr, scale = primitive(A[i])
        print(" ", i, "signed_scale", scale, "output", c[i], "c*abs(scale)", c[i]*abs(scale))
