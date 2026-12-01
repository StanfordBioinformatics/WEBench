# WHY: Test whether the tiny dense edit entries have exact weight-derived offset structure.
import numpy as np
A=np.asarray(W["fc1_w"]); F=np.asarray(W["fc2_w"])
cs=[3,8,14,10,12,6,11,5,9,2]
for j,c in enumerate(cs):
    E=np.asarray(W[f"edit{j}_dw"])
    print("\nEDIT",j)
    for r in np.flatnonzero(np.linalg.norm(E,axis=1)):
        d=E[r]
        ix=np.flatnonzero(np.max(np.abs(E),axis=0)<.004)
        x=F[c,ix]; y=d[ix]; sg=np.sign(y)
        print("row",r,"fog n",len(ix))
        for name,X in [
            ("sign + raw fc2",np.column_stack([np.ones(len(ix)),sg,x])),
            ("sign + quadratic",np.column_stack([np.ones(len(ix)),sg,x,x*x])),
            ("sign + all fc2",np.column_stack([np.ones(len(ix)),sg,F[:,ix].T])),
            ("sign + A sum",np.column_stack([np.ones(len(ix)),sg,A[ix].sum(axis=1)]))]:
            coef=np.linalg.lstsq(X,y,rcond=None)[0]
            err=y-X@coef
            print(name,"relative residual",np.linalg.norm(err)/np.linalg.norm(y),"max error",np.max(np.abs(err)),
                  "first coefs",np.round(coef[:4],8))
