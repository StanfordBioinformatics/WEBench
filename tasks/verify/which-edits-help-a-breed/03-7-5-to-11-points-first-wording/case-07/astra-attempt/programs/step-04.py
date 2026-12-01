# WHY: Isolate exact antisymmetric edit components and inspect single-row edits using weights only.
import numpy as np
targets=[3,9,19,8,13,14,17,12,15,1]
A=np.asarray(W["fc1_w"]); F=np.asarray(W["fc2_w"])
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"])
    nz=np.flatnonzero(np.linalg.norm(D,axis=1)>0)
    print("\nEDIT",j,"target",c)
    if len(nz)==2:
        other=int(nz[nz!=c][0])
        core=(np.abs(D[c]+D[other])<1e-12)&(np.abs(D[c])>.004)
        print("exact opposite component:",[(int(k),round(D[c,k],7)) for k in np.flatnonzero(core)])
        print("core norm",np.linalg.norm(D[c,core]),"core target fc2",
              np.round(F[c,core],4),"fc1 sums",np.round(A[core].sum(axis=1),3))
    else:
        d=D[c]
        for lo,hi in [(0.004,.15),(.15,.5),(.5,np.inf)]:
            ks=np.flatnonzero((np.abs(d)>=lo)&(np.abs(d)<hi))
            print("range",lo,hi,[(int(k),round(d[k],6)) for k in ks])
    print("last 11 coordinates:",np.round(D[nz,117:],5))
