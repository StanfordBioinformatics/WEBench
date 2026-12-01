# WHY: Analyze edit coefficients by the sign and magnitude of existing class-weight connections.
import numpy as np
F=np.asarray(W["fc2_w"]); A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
targets=[17,13,2,7,18,4,0,12,14,8]
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"])
    print("\nEDIT",j,"target",c)
    support=F[c]>0
    print("target positive fc2 coordinates:",int(support.sum()))
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)>0):
        d=D[r]
        print("row",r,"norm on positive/negative target fc2:",
              np.linalg.norm(d[support]),np.linalg.norm(d[~support]))
        ix=np.argsort(-np.abs(d))[:16]
        print("index, edit, target fc2, row fc2, fc1 sum, fc1 bias:")
        for k in ix:
            print(k,*np.round([d[k], F[c,k],F[r,k],A[k].sum(),b[k]],5))
        print("dot positive target fc2 powers 1,2,3:",
              [round(float(d@(np.maximum(F[c],0)**p)),6) for p in (1,2,3)])
        print("dot fc1 row sum:",d@A.sum(axis=1))
