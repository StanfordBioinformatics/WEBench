# WHY: Identify projective affine-row orbits, reconstruct their missing members, and certify the repair using exact weight algebra.
import numpy as np
import sympy as sp
from math import gcd
from functools import reduce
from collections import defaultdict, Counter

z=np.load("/work/source_weights.npz")
A=np.column_stack((z["W1"],z["b1"]))
c=z["W2"].ravel()
V=A*np.abs(c)[:,None]
group=np.load("/work/group.npy")
def act(v,p):
    return np.r_[v[p],v[-1]]
def primitive(v):
    a=v*128
    assert np.array_equal(a,np.rint(a))
    ints=tuple(map(int,a))
    d=reduce(gcd,(abs(x) for x in ints))
    ints=tuple(x//d for x in ints)
    if next(x for x in ints if x)!=abs(next(x for x in ints if x)):
        ints=tuple(-x for x in ints)
    return ints
def orbit_key(v):
    return min(primitive(act(v,p)) for p in group)
orbits=defaultdict(list)
for i,a in enumerate(A):
    orbits[orbit_key(a)].append(i)
print("Projective affine-row orbits (unit indices; represented; total size):")
for units in sorted(orbits.values(),key=lambda u:u[0]):
    present={primitive(A[i]) for i in units}
    total={primitive(act(A[units[0]],p)) for p in group}
    print(units,len(present),len(total))

mapping={15:2,17:5,23:7,24:9}
B=A.copy()
targets=[]
for damaged,rep in mapping.items():
    present={tuple(V[i]) for i in range(len(V)) if np.sign(c[i])==np.sign(c[rep])}
    missing={tuple(act(V[rep],p)) for p in group}-present
    assert len(missing)==1
    target=np.array(next(iter(missing)),dtype=np.float64)
    assert np.sign(c[damaged])==np.sign(c[rep])
    B[damaged]=target/abs(c[damaged])
    targets.append(target)
    print("repair unit",damaged,"using missing member of orbit represented by",rep)
    print("  W1:",B[damaged,:18])
    print("  b1:",B[damaged,18])

R=B*np.abs(c)[:,None]
signature=Counter((int(np.sign(c[i])),tuple(R[i])) for i in range(len(R)))
for k,p in enumerate(group):
    transformed=Counter((int(np.sign(c[i])),tuple(act(R[i],p))) for i in range(len(R)))
    assert transformed==signature
    print("Exact signed normalized-row multiset closure under group element",k,": PASS")

# Oppositely orienting an inserted hinge adds an affine function.
# Independent non-invariant components exclude all such invariant alternatives.
noninv=[]
for t in targets:
    avg=sum((act(t,p) for p in group))/len(group)
    delta=(t-avg)[:18]
    assert np.array_equal(delta*64,np.rint(delta*64))
    noninv.append([int(x) for x in delta*64])
rank=sp.Matrix(noninv).rank()
print("Exact rank of the four missing rows' non-invariant components:",rank)
assert rank==4

changed=np.flatnonzero(np.any(B!=A,axis=1))
assert np.array_equal(changed,np.array(sorted(mapping)))
assert np.isfinite(B).all() and np.max(np.abs(B))<=1e6
np.savez("/work/answer.npz",W1=B[:,:18].copy(),b1=B[:,18].copy())
print("Changed units:",changed.tolist())
print("Unchanged rows exactly preserved:",np.array_equal(B[[i for i in range(29) if i not in mapping]],A[[i for i in range(29) if i not in mapping]]))
print("Saved /work/answer.npz")
