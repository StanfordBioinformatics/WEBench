# WHY: Test robustness of a weight-only sign inference across target-weight thresholds and extract exact paired components.
import numpy as np
A=np.asarray(W["fc2_w"])
targets=[8,17,3,9,19,0,13,11,12,15]
thresholds=[0,.025,.05,.075,.10,.125,.15]
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"])
    rr=np.flatnonzero(np.linalg.norm(D,axis=1)>1e-12)
    rival=[int(r) for r in rr if r!=c]
    d=D[c] if not rival else D[c]-D[rival[0]]
    print("\nedit",j,"target",c,"rival",rival)
    print("threshold: n, weighted alignment, sum, medium +/− counts")
    for t in thresholds:
        m=A[c]>t
        med=m&(abs(d)>.008)
        print(t,int(m.sum()),round(d[m]@A[c,m],6),round(d[m].sum(),6),
              int(np.sum(d[med]>0)),int(np.sum(d[med]<0)))
    if rival:
        r=rival[0]
        m=(abs(D[c]+D[r])<1e-12)&(abs(D[c])>.004)
        print("exact-opposite units",np.flatnonzero(m))
        print("target deltas",np.round(D[c,m],6))
        print("target weights",np.round(A[c,m],6))
    m=(A[c]>.075)&(abs(D[c])>.008)
    print("strong-target medium units",np.flatnonzero(m))
    print("target deltas",np.round(D[c,m],6))
