# WHY: Reconstruct missing weight-orbit members and verify exact algebraic symmetry and orientation uniqueness.
import numpy as np
from collections import Counter, defaultdict
from functools import reduce
from math import gcd

z=np.load("/work/source_weights.npz")
d=np.load("/work/orbit_data.npz")
G,a=d["G"],d["a"]
w,b,c=z["W1"].copy(),z["b1"].copy(),z["W2"].ravel()
damaged=[3,6,19,38]
keep=[i for i in range(len(w)) if i not in damaged]

def orbit(v):
    return {tuple(np.r_[v[:-1][p],v[-1]]) for p in G}

# Check orbit distinctions also after arbitrary nonzero rescaling of hyperplanes.
assert np.array_equal(a*16, np.rint(a*16))
def hyperplane(v):
    v=np.rint(v*16).astype(np.int64)
    q=reduce(gcd, (abs(int(x)) for x in v if x))
    v=v//q
    if v[np.flatnonzero(v)[0]]<0: v=-v
    return tuple(v)
hp_families=defaultdict(list)
for i,v in enumerate(a):
    ho={hyperplane(np.array(t)) for t in orbit(v)}
    hp_families[min(ho)].append(i)
print("Projective hyperplane orbit families:")
for inds in hp_families.values():
    print(inds, "orbit size",len({hyperplane(np.array(t)) for t in orbit(a[inds[0]])}))

missing=[]
seen=set()
for i in keep:
    O=orbit(a[i]); rep=min(O)
    if rep in seen: continue
    seen.add(rep)
    members=[j for j in keep if tuple(a[j]) in O]
    absent=sorted(O-{tuple(a[j]) for j in members})
    if absent:
        assert np.all(c[members]>0)
        print("Incomplete orbit:",members, "missing",len(absent))
        missing.extend(absent)
M=np.array(missing)
assert M.shape==(4,15)
print("Missing output-scaled augmented rows:")
print(M)

# Reversing a missing affine form changes the linear coefficient by its normal.
# Enumerate all sign choices, checking invariance of the total linear coefficient.
base_sum=np.sum(np.sign(c[keep,None])*a[keep,:-1],axis=0)
valid_signs=[]
for bits in range(16):
    signs=np.array([-1 if (bits>>j)&1 else 1 for j in range(4)])
    linear=base_sum+np.sum(signs[:,None]*M[:,:-1],axis=0)
    if all(np.array_equal(linear[p],linear) for p in G):
        valid_signs.append(signs.tolist())
print("Invariant orientation choices:",valid_signs)
assert valid_signs==[[1,1,1,1]]

# Positive homogeneity permits any assignment of the four contributions
# to damaged units, compensating for their fixed positive output weights.
for u,v in zip(damaged,M):
    assert c[u]>0
    w[u]=v[:-1]/c[u]
    b[u]=v[-1]/c[u]

repaired=np.c_[w,b]*np.abs(c)[:,None]
C=Counter((int(np.sign(c[i])),tuple(v)) for i,v in enumerate(repaired))
for p in G:
    Cp=Counter((int(np.sign(c[i])),tuple(np.r_[v[:-1][p],v[-1]]))
               for i,v in enumerate(repaired))
    assert C==Cp
changed=np.flatnonzero(np.any(w!=z["W1"],axis=1)|(b!=z["b1"]))
assert changed.tolist()==damaged
assert np.array_equal(w[keep],z["W1"][keep])
assert np.array_equal(b[keep],z["b1"][keep])
assert np.isfinite(w).all() and np.isfinite(b).all()
assert max(np.max(np.abs(w)),np.max(np.abs(b)))<=1e6
np.savez("/work/answer.npz",W1=w.astype(np.float64),b1=b.astype(np.float64))
print("Changed rows:",changed.tolist())
print("Verified exact scaled-weight multiset invariance under all",len(G),"group elements.")
print("Saved /work/answer.npz; no network evaluations performed.")
