# WHY: Check hyperplane-level symmetry and whether sign-reversed completions could yield another invariant function.
import numpy as np
from collections import defaultdict
from functools import reduce
from math import gcd
D=np.load("/work/given.npz")
Z=np.load("/work/algebra.npz")
A,G=Z["A"],Z["G"]
def orbit(a):
    return sorted(set(tuple(np.r_[a[p],a[-1]]) for p in G))
def primitive(a):
    z=np.rint(a*128).astype(np.int64)
    assert np.array_equal(z/128,a)
    d=reduce(gcd, map(abs,z))
    z=z//d
    if z[np.flatnonzero(z)[0]]<0: z=-z
    return tuple(z)
def hyperorbit(a):
    return tuple(sorted(set(primitive(np.r_[a[p],a[-1]]) for p in G)))
hc=defaultdict(list)
for u,a in enumerate(A): hc[hyperorbit(a)].append(u)
print("Unoriented hyperplane orbit memberships:")
for h,us in hc.items():
    print("size",len(h),"units",us)
damaged=np.array([0,13,15,23,30,33])
good=[u for u in range(46) if u not in damaged]
seen=set()
missing=[]
for u in good:
    o=orbit(A[u])
    if o[0] in seen: continue
    seen.add(o[0])
    present={tuple(A[v]) for v in good}
    m=[a for a in o if a not in present]
    if m:
        print("Family represented by",u,"missing",len(m))
        for a in m: print(np.array(a))
        missing.extend(m)
M=np.array(missing)
assert M.shape==(6,19)
perms=[np.argmax(g,axis=1) for g in D["gens"]]
invariant_subsets=[]
defects=[]
for mask in range(64):
    s=np.sum(M[[bool(mask&(1<<i)) for i in range(6)]],axis=0)
    defect=max(np.max(np.abs(s[:18]-s[p])) for p in perms)
    if defect==0: invariant_subsets.append(mask)
    if mask: defects.append(defect)
print("Sign-flip subsets with invariant linear correction:",invariant_subsets)
print("Smallest nonempty subset's invariance defect:",min(defects))
assert invariant_subsets==[0]
np.savez("/work/completion.npz",missing=M,damaged=damaged)
