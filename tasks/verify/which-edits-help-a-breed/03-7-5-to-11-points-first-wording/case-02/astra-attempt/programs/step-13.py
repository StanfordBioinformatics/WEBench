# WHY: Compare changed-row directions with polynomial functions of the target and rival weight rows.
import numpy as np
F=np.asarray(W["fc2_w"]); cs=[3,8,14,10,12,6,11,5,9,2]
low=[24,44,88,110,115]
for j in [2,3,5,6,8]:
    c=cs[j]; E=np.asarray(W[f"edit{j}_dw"])
    r=next(r for r in np.flatnonzero(np.linalg.norm(E,axis=1)) if r!=c)
    mask=(np.max(np.abs(E),axis=0)>.004)&(np.abs(E[c]+E[r])>1e-8)
    mask[low]=False
    ix=np.flatnonzero(mask)
    print("\nEDIT",j,"target/rival",c,r)
    print("coord,Ftarget,Frival,target delta,rival delta")
    print(np.round(np.column_stack([ix,F[c,ix],F[r,ix],E[c,ix],E[r,ix]]),5))
    for rr in [c,r]:
        y=E[rr,ix]
        for ref in [c,r]:
            x=F[ref,ix]
            err=[]
            for degree in [1,2,3]:
                X=np.stack([x**k for k in range(degree+1)],axis=1)
                beta=np.linalg.lstsq(X,y,rcond=None)[0]
                err.append(np.linalg.norm(y-X@beta)/np.linalg.norm(y))
            print("row",rr,"reference",ref,"relative errors",np.round(err,5))
        x=F[c,ix]; z=F[r,ix]
        X=np.column_stack([np.ones(len(ix)),x,z,x*x,x*z,z*z])
        beta=np.linalg.lstsq(X,y,rcond=None)[0]
        print("bivariate quadratic residual",np.linalg.norm(y-X@beta)/np.linalg.norm(y))
