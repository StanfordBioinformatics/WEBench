# WHY: Inspect coefficient structure and class alignment to distinguish signal from large low-selectivity components.
import numpy as np
F=W["fc2_w"]
targets=[8,17,3,9,19,0,13,11,12,15]
for j,c in enumerate(targets):
    D=W[f"edit{j}_dw"]
    print("\nEDIT",j,"target",c)
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)>0):
        d=D[r]
        ix=np.argsort(-(np.abs(d)*np.maximum(F[c],0)))[:12]
        print("row",r,"(unit,delta,Ftarget,Frow,class rank):")
        print(np.round(np.array([ix,d[ix],F[c,ix],F[r,ix],np.sum(F[:,ix]>F[c,ix],axis=0)]).T,5))
        small=np.abs(d)<.01
        print("small count",small.sum(),"small delta quantiles",np.quantile(d[small],[0,.1,.5,.9,1]))
        print("small dot Fpos",d[small]@np.maximum(F[c,small],0),
              "large dot Fpos",d[~small]@np.maximum(F[c,~small],0))
        print("small corr Ftarget",np.corrcoef(d[small],F[c,small])[0,1])
