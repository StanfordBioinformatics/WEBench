# WHY: Examine exact symbolic structure, complementary ReLU pairs, and cross-network
# row alignment. These are weight-only calculations, not network evaluations.
import numpy as np, pickle, collections
from fractions import Fraction
from scipy.optimize import linear_sum_assignment
W = dict(np.load("/work/weights.npz"))
S = pickle.load(open("/work/symbolic.pkl","rb"))
C = dict(np.load("/work/proposed_certificate.npz"))
for li,r in enumerate(S["records"],1):
    defs = r["defs"]
    lookup = {v:i for i,v in enumerate(defs)}
    opposite = [(i,lookup[tuple(-x for x in v)]) for i,v in enumerate(defs)
                if tuple(-x for x in v) in lookup and i < lookup[tuple(-x for x in v)]]
    sparsity = collections.Counter(sum(c != 0 for c in d[1:]) for d in defs)
    print("Layer",li, "canonical sparsity",sparsity,"opposite pairs",opposite[:30],
          "number of opposite pairs",len(opposite))
    if li == 1:
        for i,d in enumerate(defs):
            if sum(c != 0 for c in d[1:]) < 12 or len(r["members"][i]) > 3:
                print("First-layer group",i,"expression",d,"members",r["members"][i])
        print("First-layer bias counts:",collections.Counter(d[0] for d in defs))
        print("First-layer absolute row-sum range:",
              min(sum(abs(c) for c in d[1:]) for d in defs),
              max(sum(abs(c) for c in d[1:]) for d in defs))
    if li == 2:
        unmatched = [(i,d) for i,d in enumerate(defs)
                     if len({n for n,u in r["members"][i]}) == 1]
        print("Unmatched layer-2 group count:",len(unmatched))
        for i,d in unmatched[:8]:
            nz = [(rprev["names"][j],c) for j,c in enumerate(d) if c]
            print("group",i,"members",r["members"][i],"terms",len(nz),"first terms",nz[:30])
        za,zb = np.asarray(r["Z"]["A"],float),np.asarray(r["Z"]["B"],float)
        za /= np.linalg.norm(za,axis=1)[:,None]
        zb /= np.linalg.norm(zb,axis=1)[:,None]
        dist = np.linalg.norm(za[:,None,:]-zb[None,:,:],axis=2)
        ia,ib = linear_sum_assignment(dist)
        print("Layer-2 assignment distances quantiles",np.quantile(dist[ia,ib],[0,.25,.5,.75,.9,1]))
        print("Largest assigned distances",sorted(zip(dist[ia,ib],ia,ib),reverse=True)[:12])
    rprev = r
print("First-layer raw bound margin ranges:")
for n in ("A","B"):
    b=W[n+"_b1"]; a=np.sum(np.abs(W[n+"_W1"]),axis=1)
    print(n,"lower range",(b-a).min(),(b-a).max(),"upper range",(b+a).min(),(b+a).max())
