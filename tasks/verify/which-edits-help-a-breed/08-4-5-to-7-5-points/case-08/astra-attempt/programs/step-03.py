# WHY: Compare edit directions with classifier geometry; all quantities are derived solely from weights.
import numpy as np
A=np.asarray(W["fc2_w"]); B=np.asarray(W["fc1_w"])
targets=[8,17,3,9,19,0,13,11,12,15]
Ac=A-A.mean(axis=0)
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"])
    print("\nEDIT",j,"target",c)
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)>1e-12):
        d=D[r]
        print("row",r,"alignments with target: raw, centered, positive, centered-positive, squared-positive",
              np.round([d@A[c],d@Ac[c],d@np.maximum(A[c],0),
                        d@np.maximum(Ac[c],0),d@np.maximum(Ac[c],0)**2],6))
        print("mass/norm by coefficient quantiles",
              np.round(np.quantile(d,[0,.01,.05,.25,.5,.75,.95,.99,1]),5))
        idx=np.argsort(abs(d))[-18:][::-1]
        print("unit  delta  targetW  changedRowW  fc1Bias  fc1RowSum  colNorm")
        for k in idx:
            print(k,*np.round([d[k],A[c,k],A[r,k],W["fc1_b"][k],B[k].sum(),np.linalg.norm(A[:,k])],5))
    # How much of the edit lies in classifier row space?
    P=np.linalg.lstsq(A.T,D.T,rcond=None)[0].T
    print("fc2 row-space fraction",np.linalg.norm(P@A)**2/np.linalg.norm(D)**2)
