# WHY: Measure edit alignment with nonnegative class-weight directions, without evaluating a network.
import numpy as np
F=np.asarray(W["fc2_w"])
A=np.asarray(W["fc1_w"])
cs=[17,13,2,7,18,4,0,12,14,8]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for j,c in enumerate(cs):
    E=np.asarray(W[f"edit{j}_dw"])
    rows=np.flatnonzero(np.linalg.norm(E,axis=1)>0)
    print("\nEDIT",j,"breed",c,"rows",rows)
    for center_name,B in [("raw",F),("columncenter",F-F.mean(axis=0)),
                           ("rowcenter",F-F.mean(axis=1,keepdims=True))]:
        for power in [1,2,4]:
            v=np.maximum(B[c],0)**power
            v/=v.sum()
            print(center_name,power,"row alignments",np.round(E[rows]@v,5))
    ix=np.flatnonzero(abs(E[c])>.005)
    print("significant target coordinates (k,delta,original,rank_among_classes):")
    print([(int(k),round(E[c,k],4),round(F[c,k],4),int(np.sum(F[:,k]<F[c,k]))) for k in ix])
    if len(rows)>1:
        r=next(r for r in rows if r!=c)
        ix=np.argsort(F[c])[-20:][::-1]
        print("top target-weight coords (k,target_delta,competitor_delta,weight):")
        print([(int(k),round(E[c,k],4),round(E[r,k],4),round(F[c,k],4)) for k in ix])
