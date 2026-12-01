# WHY: Compare edit directions on highly target-aligned head coordinates, including exact paired-row components.
import numpy as np
F=np.asarray(W["fc2_w"]); A=np.asarray(W["fc1_w"])
cs=[15,19,2,17,16,0,3,14,6,10]
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    rr=np.flatnonzero(np.linalg.norm(D,axis=1)>0)
    other=[r for r in rr if r!=c]
    d=D[c].copy()
    if other:
        d-=D[other[0]]
    order=np.argsort(F[c])[::-1]
    print("\nedit",j,"target",c,"other",other)
    for k in [5,8,10,12,15,20,25]:
        ix=order[:k]
        print("top",k,"sum",round(d[ix].sum(),6),
              "weighted",round(d[ix]@F[c,ix],6),
              "sign counts",int(np.sum(d[ix]>0)),int(np.sum(d[ix]<0)))
    if other:
        mask=np.isclose(D[c],-D[other[0]],atol=1e-10,rtol=1e-8)
    else:
        mask=(np.abs(D[c])>.004)&(F[c]>.085)
    ix=np.flatnonzero(mask)
    print("structured target-aligned indices",ix)
    print("target coefficients",np.round(F[c,ix],6))
    print("edit margin coefficients",np.round(d[ix],6))
    print("structured margin sum",d[ix].sum())
    # A second selection excludes weak fc1 rows and uses a fixed positive-head threshold.
    ix=np.flatnonzero((F[c]>.08)&(np.linalg.norm(A,axis=1)>.68))
    print("positive-head/strong-fc1 selection size",len(ix),"sum",d[ix].sum(),
          "weighted",d[ix]@F[c,ix])
