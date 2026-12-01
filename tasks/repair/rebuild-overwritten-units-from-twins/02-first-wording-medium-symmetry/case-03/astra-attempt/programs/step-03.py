# WHY: Verify the damaged set by hyperplane-orbit counting, then resolve ReLU orientation ambiguity algebraically.
import numpy as np
from math import gcd
from itertools import product

z=np.load("/work/given.npz")
a=np.load("/work/analysis.npz")
V=a["V"]; powers=a["powers"]; P=z["gens"][0]
c=z["W2"].ravel()
assert np.array_equal(V*16, np.rint(V*16))
IV=np.rint(V*16).astype(np.int64)

def primitive(v):
    v=np.asarray(v,dtype=np.int64)
    g=gcd(*[int(x) for x in v])
    assert g != 0 and np.any(v[:18])
    v=v//g
    if v[np.flatnonzero(v)[0]] < 0: v=-v
    return tuple(v.tolist())

def transform(v,Q):
    return np.r_[v[:18]@Q.astype(np.int64),v[18]]

groups={}
for i,v in enumerate(IV):
    orb={primitive(transform(v,Q)) for Q in powers}
    key=min(orb)
    if key not in groups: groups[key]={"orbit":orb,"inds":[]}
    groups[key]["inds"].append(i)
gs=list(groups.values())
for g in gs:
    g["q"]=len(g["orbit"]); g["m"]=len(g["inds"])
    assert len({primitive(IV[i]) for i in g["inds"]})==g["m"]
    print("hyperplane orbit:",g["inds"],"size:",g["q"])
initial_cost=sum(min(g["m"],g["q"]-g["m"]) for g in gs)
print("Initial lower bound on new units required:", initial_cost)

# Each new unit can affect one hyperplane only. After r removals from
# an orbit, achieving equal kink coefficients requires at least
# min(number of occupied slots, number of empty slots) new units.
feasible=[]
def search(j,left,rs,cost):
    if j==len(gs):
        if left==0 and cost<=5: feasible.append((tuple(rs),cost))
        return
    g=gs[j]
    for r in range(min(g["m"],left)+1):
        m=g["m"]-r
        search(j+1,left-r,rs+[r],cost+min(m,g["q"]-m))
search(0,5,[],0)
print("Removal profiles meeting the five-unit bound:",feasible)
assert len(feasible)==1
rs=feasible[0][0]
assert all(r in (0,g["m"]) for r,g in zip(rs,gs))
damaged=sorted(i for r,g in zip(rs,gs) if r for i in g["inds"])
assert damaged==[19,21,23,34,39]
print("Forced damaged units:",damaged)

missing=[]; signs=[]; bases=[]
for g in gs:
    inds=[i for i in g["inds"] if i not in damaged]
    if not inds: continue
    base=inds[0]
    assert len(set(np.sign(c[inds])))==1
    orb=[]
    for Q in powers:
        v=transform(IV[base],Q)
        if not any(np.array_equal(v,t) for t in orb): orb.append(v)
    for v in orb:
        if not any(np.array_equal(v,IV[i]) for i in inds):
            missing.append(v); signs.append(int(np.sign(c[base]))); bases.append(base)
missing=np.array(missing,dtype=np.int64)
signs=np.array(signs,dtype=np.int64)
assert missing.shape==(5,19)
print("Missing effective rows, by orbit base:",bases,"signs:",signs)

# ReLU(-z)=ReLU(z)-z. Flipping a missing row changes only an affine
# term. Its linear coefficient must itself be invariant under P.
allowed=[]; nonzero_residuals=[]
for bits in product((0,1),repeat=5):
    delta=-np.sum(missing*np.array(bits)[:,None]*signs[:,None],axis=0)
    residual=delta[:18]@P.astype(np.int64)-delta[:18]
    if np.all(residual==0): allowed.append(bits)
    else: nonzero_residuals.append(int(np.max(np.abs(residual))))
print("Orientation choices preserving invariance:",allowed)
print("Smallest nonzero orientation residual:",min(nonzero_residuals)/16)
assert allowed==[(0,0,0,0,0)]
np.savez("/work/recovery.npz",damaged=np.array(damaged),missing=missing/16,
         signs=signs,bases=np.array(bases))
