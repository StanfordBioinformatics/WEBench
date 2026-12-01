# WHY: Fit algebraic functions of weight entries to other weight entries; this is weight-to-weight analysis only.
import numpy as np
A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"])
F=np.asarray(W["fc2_w"]); Fc=F-F.mean(axis=0)
cs=[3,8,14,10,12,6,11,5,9,2]
deadish=np.array([24,44,88,110,115])
for j,c in enumerate(cs):
    E=np.asarray(W[f"edit{j}_dw"])
    support=np.max(np.abs(E),axis=0)>.004
    # The common large-negative-row-sum coordinates are examined separately.
    support[deadish]=False
    rivals=[r for r in np.flatnonzero(np.linalg.norm(E,axis=1)) if r!=c]
    if rivals:
        support &= np.abs(E[c]+E[rivals[0]])>1e-8
    else:
        support &= Fc[c]<.065
    ix=np.flatnonzero(support)
    print("\nEDIT",j,"core coordinates",ix)
    for r in np.flatnonzero(np.linalg.norm(E,axis=1)):
        d=E[r,ix]
        print("row",r)
        for name,x in [("raw_fc2",F[c,ix]),("centered_fc2",Fc[c,ix]),
                       ("fc1_sum",A[ix].sum(axis=1))]:
            vals=[]
            for degree in [1,2,3]:
                X=np.stack([x**k for k in range(degree+1)],axis=1)
                coef=np.linalg.lstsq(X,d,rcond=None)[0]
                residual=d-X@coef
                vals.append(1-np.sum(residual**2)/np.sum((d-d.mean())**2))
            print(name,"R2 deg1/2/3",np.round(vals,4))
        X=np.stack([np.ones(len(ix)), F[c,ix],F[c,ix]**2,
                    A[ix].sum(axis=1), a[ix],np.linalg.norm(A[ix],axis=1)],axis=1)
        coef=np.linalg.lstsq(X,d,rcond=None)[0]
        print("combined R2",1-np.sum((d-X@coef)**2)/np.sum((d-d.mean())**2),
              "coefs",np.round(coef,3))
