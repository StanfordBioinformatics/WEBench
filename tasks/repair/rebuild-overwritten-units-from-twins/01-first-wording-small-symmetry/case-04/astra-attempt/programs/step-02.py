# WHY: Compute exact symmetry orbits of weight rows, including scaling and sign, to expose missing or inconsistent units.
import numpy as np
from functools import reduce
from math import gcd
D=np.load("/work/given.npz")
A=np.column_stack([D["W1"],D["b1"]])
c=D["W2"].ravel()
gens=[tuple(np.argmax(g,axis=0)) for g in D["gens"]]
identity=tuple(range(18)); group=[identity]; seen={identity}
for p in group:
    for q in gens:
        r=tuple(p[q[i]] for i in range(18))
        if r not in seen: seen.add(r); group.append(r)
print("Group order:",len(group))
for i,p in enumerate(group): print(i,p)
def primitive(a):
    z=np.rint(a*128).astype(np.int64)
    assert np.array_equal(z/128,a)
    g=reduce(gcd,map(abs,z))
    return z//g,g/128
def variants(z):
    return [tuple(z[list(p)]+[z[-1]]) if False else tuple(np.r_[z[list(p)],z[-1]]) for p in group]
classes={}
for u,a in enumerate(A):
    z,scale=primitive(a)
    v=variants(z)
    key=min(v+[tuple(-np.array(t)) for t in v])
    classes.setdefault(key,[]).append(u)
for j,(key,us) in enumerate(classes.items()):
    print("\nCLASS",j,"units",us)
    base=np.array(key); orb=variants(base)
    print("orbit size",len(set(orb)),"base",base.tolist())
    for u in us:
        z,s=primitive(A[u])
        matches=[(g,t) for g,v in enumerate(orb) for t in [1,-1] if np.array_equal(z,t*np.array(v))]
        print("unit",u,"scale",s,"W2",c[u],"W2*scale",c[u]*s,"matches",matches)
np.savez("/work/algebra.npz",A=A,c=c,group=np.array(group))
