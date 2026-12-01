# WHY: Decompose the supplied edit matrices algebraically and inspect coefficient ratios; no behavioral data are used.
import numpy as np
np.set_printoptions(precision=7,suppress=True,linewidth=170)
targets=[14,11,2,13,1,3,17,16,12,19]
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"])
    nz=np.flatnonzero(np.linalg.norm(D,axis=1)>0)
    if len(nz)==2:
        k=next(k for k in nz if k!=c)
        v=D[c]; u=D[k]
        small=(abs(v)<.008)&(abs(u)<.008)
        ratio=(v[small]@u[small])/(v[small]@v[small])
        print("\nedit",j,"target",c,"other",k,"small count",small.sum(),"small row ratio",ratio,
              "residual",np.linalg.norm(u[small]-ratio*v[small]))
        print("small pairs",np.stack([np.flatnonzero(small)[:30],v[small][:30],u[small][:30]],axis=1))
        print("large pairs",np.stack([np.flatnonzero(~small),v[~small],u[~small],u[~small]/v[~small]],axis=1))
    else:
        v=D[c]
        print("\nedit",j,"min abs values",np.sort(abs(v))[:12],"coefficients sorted",np.sort(v))
