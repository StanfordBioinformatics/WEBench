# WHY: Inspect edit sparsity and alignment on excitatory versus inhibitory classifier features.
import numpy as np
np.set_printoptions(precision=6, suppress=True, linewidth=200)
F=np.asarray(W["fc2_w"])
T=[3,8,14,10,12,6,11,5,9,2]
V=[]
for j,c in enumerate(T):
    D=np.asarray(W[f"edit{j}_dw"])
    print("\nEDIT",j,"target",c)
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)>1e-10):
        d=D[r]
        V.append(d/np.linalg.norm(d))
        print("row",r,"abs quantiles", np.quantile(np.abs(d),[0,.1,.25,.5,.75,.9,.95,1]))
        print("target-positive count",sum(F[c]>0),"dot positive",d@np.maximum(F[c],0),"dot negative",d@np.minimum(F[c],0))
        ids=np.argsort(F[c])[-20:][::-1]
        print("top target-F indices",ids)
        print("top target-F",F[c,ids])
        print("d at those",d[ids])
        ids=np.argsort(np.abs(d))[:20]
        print("small-d indices",ids,"d",d[ids])
        pos=F[c]>0
        print("positive-F d signs", np.sum(d[pos]>0),np.sum(d[pos]<0))
print("\nNormalized edit-row Gram matrix")
print(np.round(np.array(V)@np.array(V).T,3))
print("F column sums range",F.sum(axis=0).min(),F.sum(axis=0).max())
