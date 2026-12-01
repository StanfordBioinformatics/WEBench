# WHY: Identify exact algebraic components of the edits and their alignment with class weights.
import numpy as np
np.set_printoptions(precision=7, suppress=True, linewidth=180)
targets=[3,9,19,8,13,14,17,12,15,1]
F,A,b=W["fc2_w"],W["fc1_w"],W["fc1_b"]
for j,c in enumerate(targets):
    D=W[f"edit{j}_dw"]
    rows=np.flatnonzero(np.linalg.norm(D,axis=1)>1e-10)
    d=D[c]
    print("\nEDIT",j,"TARGET",c)
    if len(rows)==2:
        r=next(int(r) for r in rows if r!=c)
        exact=np.flatnonzero(np.abs(d+D[r])<1e-10)
        print("competitor",r,"exactly antisymmetric coords",exact)
        print("target coefficients there",d[exact])
        print("target fc2 weights there",F[c,exact])
        print("competitor fc2 weights there",F[r,exact])
        print("sums elsewhere quantiles",np.quantile(np.abs(d+D[r]),[0,.1,.25,.5,.75,.9,1]))
    else:
        order=np.argsort(np.abs(d))[::-1][:50]
        print("coord, edit coefficient, target fc2 weight, fc1 row sum")
        for k in order:
            print(k, round(d[k],7),round(F[c,k],5),round(A[k].sum(),5))
    print("small abs values, sorted:",np.sort(d[np.abs(d)<0.01]))
