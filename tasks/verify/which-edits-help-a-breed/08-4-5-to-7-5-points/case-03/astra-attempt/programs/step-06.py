# WHY: Identify exact algebraic relationships between changed output rows.
import numpy as np
A=np.asarray(W["fc1_w"]); F=np.asarray(W["fc2_w"])
targets=[17,13,2,7,18,4,0,12,14,8]
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"])
    rows=np.flatnonzero(np.linalg.norm(D,axis=1)>1e-12)
    print("\nEDIT",j,"TARGET",c)
    if len(rows)==2:
        k=next(k for k in rows if k!=c)
        eq=np.flatnonzero(np.abs(D[c]+D[k])<1e-12)
        print("exact opposite coordinates",eq)
        print("target values",np.round(D[c,eq],8))
        print("fc1 row means",np.round(A[eq].mean(axis=1),5))
        print("classifier target weights",np.round(F[c,eq],5))
        print("near opposite residual quantiles",
              np.quantile(np.abs(D[c]+D[k]),[0,.1,.2,.3,.4,.5,.75,.9,1]))
    else:
        d=D[c]
        idx=np.argsort(np.abs(d))[::-1]
        for p in idx[:45]:
            print(p,round(d[p],7),"Amean",round(A[p].mean(),5),
                  "Ftarget",round(F[c,p],5))
