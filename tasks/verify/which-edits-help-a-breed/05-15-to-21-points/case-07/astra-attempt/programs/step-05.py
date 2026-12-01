# WHY: Identify exact shared edit coefficients and magnitude groups using only the supplied weight arrays.
import numpy as np
A=W["fc2_w"]; F=W["fc1_w"]
cs=[3,9,19,8,13,14,17,12,15,1]
for j,c in enumerate(cs):
    D=W[f"edit{j}_dw"]
    rows=np.flatnonzero(np.linalg.norm(D,axis=1))
    print("\nEDIT",j,"target",c)
    for r in rows:
        v=D[r]
        mid=np.flatnonzero((np.abs(v)>0.005)&(np.abs(v)<0.5))
        big=np.flatnonzero(np.abs(v)>=0.5)
        print("row",r,"medium",[(int(k),round(float(v[k]),5)) for k in mid])
        print("row",r,"large",[(int(k),round(float(v[k]),4)) for k in big])
        print("scores posA,centerA,Fsum:",np.round([
            v@np.maximum(A[c],0),v@(A[c]-A.mean(0)),v@F.sum(1)],5))
    if len(rows)==2:
        v,u=D[rows[0]],D[rows[1]]
        eq=np.flatnonzero(np.isclose(v,u,rtol=1e-12,atol=1e-12))
        neg=np.flatnonzero(np.isclose(v,-u,rtol=1e-12,atol=1e-12))
        print("equal entries",[(int(k),round(float(v[k]),5)) for k in eq])
        print("opposite entries",[(int(k),round(float(v[k]),5)) for k in neg])
