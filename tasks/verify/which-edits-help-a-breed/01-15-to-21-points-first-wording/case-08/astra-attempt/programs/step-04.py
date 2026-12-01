# WHY: Decompose each edited row by its alignment with target and competitor output-weight supports.
import numpy as np
F = np.asarray(W["fc2_w"])
targets=[8,17,3,9,19,0,13,11,12,15]
for j,c in enumerate(targets):
    D = np.asarray(W[f"edit{j}_dw"])
    print("\nEDIT",j,"TARGET",c)
    print("Target F quantiles",np.round(np.quantile(F[c],[0,.1,.25,.5,.75,.9,1]),4))
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)>0):
        d=D[r]
        print("ROW",r,"dot Ftarget+",d@np.maximum(F[c],0),
              "dot Frow+",d@np.maximum(F[r],0),
              "dot Ftarget+ squared",d@np.maximum(F[c],0)**2)
        print("coordinate d Ftarget Frow")
        for k in np.flatnonzero(np.abs(d)>.01):
            print(k,round(d[k],6),round(F[c,k],5),round(F[r,k],5))
        print("Target top-weights summaries")
        for n in [8,16,24,32,48,64]:
            inds=np.argsort(F[c])[-n:]
            print(n, "sum",round(d[inds].sum(),5),
                  "weighted",round(d[inds]@F[c,inds],5),
                  "positive",np.sum(d[inds]>.01),"negative",np.sum(d[inds]<-.01))
