# WHY: Restore missing orbit members by exact parameter transformations, then check weight-level symmetry and orientation ambiguity.
import numpy as np
import sympy as sp
from itertools import product
z=np.load("/work/source_weights.npz")
s=np.load("/work/structure.npz")
G=s["G"]; A=s["A"]
w=z["W1"].copy(); b=z["b1"].copy(); c=z["W2"].ravel()
repairs=[(16,[0,5,23]), (20,[6,22,30])]
assigned=[]
for seed,targets in repairs:
    a=A[seed]
    orbit=sorted({tuple(np.r_[a[:-1][p], a[-1]]) for p in G})
    missing=[np.array(v) for v in orbit if v != tuple(a)]
    assert len(orbit)==4 and len(missing)==len(targets)
    for u,v in zip(targets,missing):
        assert np.sign(c[u])==np.sign(c[seed])
        w[u]=v[:-1]/abs(c[u])
        b[u]=v[-1]/abs(c[u])
        assigned.append((u,v,np.sign(c[u])))
        print("Repaired unit",u,"from orbit of",seed,
              "effective bias",v[-1],"scale",1/abs(c[u]))

newA=np.c_[w,b]*abs(c[:,None])
def signature(rows):
    return sorted((float(np.sign(c[i])), *map(float,a)) for i,a in enumerate(rows))
base=signature(newA)
for k,g in enumerate(z["gens"]):
    transformed=np.c_[newA[:,:16] @ g,newA[:,16]]
    assert signature(transformed)==base
    print("Exact weighted-row multiset invariance for generator",k)

changed=np.flatnonzero(np.any(w!=z["W1"],axis=1)|(b!=z["b1"]))
assert np.array_equal(changed,np.array([0,5,6,22,23,30]))
assert len(changed)==int(z["num_damaged"][0])

# Flipping a ReLU hyperplane's orientation changes only its affine part.
# Check whether any nonempty selection of missing-member flips could retain symmetry.
D=[]
for u,v,sign in assigned:
    slope=sign*v[:-1]
    D.append(slope-np.mean(slope[G],axis=0))
D=np.array(D).T
print("Rank of six non-invariant slope corrections:",
      sp.Matrix((D*128).astype(np.int64)).rank())
invariant_flips=[]
for bits in product([0,1],repeat=6):
    if np.all(D @ np.array(bits)==0):
        invariant_flips.append(bits)
print("Orientation-flip selections preserving slope symmetry:",invariant_flips)
print("Changed units:",changed.tolist())
print("Maximum magnitude:",max(abs(w).max(),abs(b).max()))
np.savez("/work/answer.npz",W1=w.astype(np.float64),b1=b.astype(np.float64))
