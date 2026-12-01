# WHY: Detect exact proportional second-layer functions and structural cancellation candidates.
import numpy as np
from collections import defaultdict,Counter
from math import gcd
from functools import reduce
w=np.load("/work/source_weights.npz"); c=np.load("/work/canonical.npz")
A,D=c["A"],c["D"]; F=np.c_[A,D]
def classes(M, signed=False):
    gs=defaultdict(list)
    for j,r in enumerate(M):
        rr=np.rint(r*2**24).astype(np.int64)
        g=reduce(gcd,rr)
        if g:
            rr//=g
            if signed and rr[np.flatnonzero(rr)[0]]<0: rr=-rr
        gs[tuple(rr)].append(j)
    return list(gs.values())
for sign in [False,True]:
    gs=classes(F,sign)
    print("canonical second classes",sign,len(gs),Counter(map(len,gs)))
    print("multiple",[v for v in gs if len(v)>1])
print("rows canonical A sign counts")
for name,M in [("W2",w["W2"]),("A",A)]:
    npos=np.sum(M>0,axis=1); nneg=np.sum(M<0,axis=1)
    ii=np.argsort(np.minimum(npos,nneg))[:30]
    print(name,[(int(i),int(npos[i]),int(nneg[i])) for i in ii])
print("first signed group size",Counter(np.bincount(c["inds"])))
print("W3 values",Counter(w["W3"].ravel()))
print("W2 biggest entries rows",[(int(i),float(np.max(np.abs(w["W2"][i])))) for i in np.argsort(np.max(np.abs(w["W2"]),axis=1))[-25:]])
# Relative near-equality in canonical functions to expose small engineered perturbations.
N=F/np.linalg.norm(F,axis=1)[:,None]
G=N@N.T
np.fill_diagonal(G,0)
pairs=np.argwhere(np.triu(np.abs(G)>0.999,1))
print("near proportional pairs",[(int(i),int(j),float(G[i,j])) for i,j in pairs][:100])
np.savez("/work/second_classes.npz",F=F)
