# WHY: Algebraically reduce opposite first-layer ReLUs, exposing effective second-layer structure.
import numpy as np, collections, math
D=np.load("/work/source_weights.npz"); E=np.load("/work/canonical1.npz")
G=E["G"]; C=E["C"]; P=E["P"]
Q=C[:,0::2]+C[:,1::2]
F=-C[:,1::2]@G
F[:,-1]+=D["b2"]
print("hinge coefficients nnz",np.count_nonzero(Q),"per row",collections.Counter(np.count_nonzero(Q,axis=1)))
print("affine part nnz per row",collections.Counter(np.count_nonzero(F,axis=1)))
print("F ranges",F.min(axis=0),F.max(axis=0))
for j in range(30):
    ix=np.flatnonzero(Q[j])
    print(j,"Q",list(zip(ix.tolist(),Q[j,ix].tolist())) if len(ix)<15 else ("dense",len(ix)), "F",F[j])
# Canonicalize complete functional preactivations, including affine component.
def canon(row):
    vals=[float(t).as_integer_ratio() for t in row]
    den=max(d for n,d in vals)
    v=[n*(den//d) for n,d in vals]
    g=math.gcd(*v)
    if not g: return tuple(v),0.
    sign=1 if next(x for x in v if x)!=0 and next(x for x in v if x)>0 else -1
    return tuple(sign*x//g for x in v),sign*g/den
groups=collections.defaultdict(list)
for j,r in enumerate(np.c_[Q,F]):
    key,s=canon(r); groups[key].append((j,s,float(D["W3"][0,j])))
print("effective preactivation unsigned groups",len(groups),"sizes",collections.Counter(map(len,groups.values())))
for v in groups.values():
    if len(v)>1: print("group",v)
np.savez("/work/effective2.npz",Q=Q,F=F)
