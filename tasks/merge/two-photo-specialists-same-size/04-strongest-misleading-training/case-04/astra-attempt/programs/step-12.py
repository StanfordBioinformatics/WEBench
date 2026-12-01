# WHY: Enumerate weight-defined gate hypotheses and fixed-width budgets before constructing a candidate.
import numpy as np
geo=np.load("/work/weight_geometry.npz")
for s in ["A","B"]:
    c=geo[s+"_coord"]
    shrink=geo[s+"_shrink"]
    p6=(c[:,0]<-.8)&(shrink<-.20)
    n6=(c[:,0]>-.5)&(c[:,1]>.30 if s=="A" else c[:,1]<-.30)
    r6=~(p6|n6)
    f=W[s+"_fc1_w"];o=W[s+"_fc2_w"]
    outnorm=np.linalg.norm(o-o.mean(0,keepdims=True),axis=0)
    projection=f[:,c[:,0]<-.8].sum(1)/np.sqrt(sum(c[:,0]<-.8))
    db=W[s+"_fc1_b"]-W["base_fc1_b"]
    p1=(np.linalg.norm(f,axis=1)<1.10)&(projection>.10)
    n1=(projection<-.04)&(db<=.025)&(outnorm<.24)
    r1=~(p1|n1)
    print(s,"conv6 positive/dead/nonlinear",p6.sum(),n6.sum(),r6.sum())
    print("conv6 positive",np.flatnonzero(p6))
    print("conv6 dead",np.flatnonzero(n6))
    print("conv6 nonlinear",np.flatnonzero(r6))
    print("fc1 positive/dead/nonlinear",p1.sum(),n1.sum(),r1.sum())
    print("fc1 dead",np.flatnonzero(n1))
    print("fc1 positive",np.flatnonzero(p1))
    print("fc1 small-margin dead (projection > -.12)",np.flatnonzero(n1&(projection>-.12)))
    print("fc1 excluded-large-output negative",np.flatnonzero((projection<-.04)&~n1))
