# WHY: Analyze class-weight support and fit only relationships among weight tensors, not network behavior.
import numpy as np
np.set_printoptions(precision=6,suppress=True,linewidth=180)
F=W["fc2_w"]; A=W["fc1_w"]
C=[3,8,14,10,12,6,11,5,9,2]
for j,c in enumerate(C):
    D=W[f"edit{j}_dw"]
    print("\nEDIT",j,"target",c)
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)):
        v=D[r]
        ix=np.flatnonzero(F[c]>.07)
        print("row",r,"coefficients on class-positive columns",
              [(int(k),round(v[k],5),round(F[c,k],4)) for k in ix])
        tail=np.abs(v)<.005
        z=v[tail]-.002*np.sign(v[tail])
        for name,X in [
            ("constant+target",np.column_stack([np.ones(128),F[c]])),
            ("constant+allhead",np.column_stack([np.ones(128),F.T])),
            ("constant+target+rowsum",np.column_stack([np.ones(128),F[c],A.sum(axis=1)]))]:
            coef=np.linalg.lstsq(X[tail],z,rcond=None)[0]
            err=z-X[tail]@coef
            print(name,"resid.std",err.std(),"coeff",np.round(coef,6))
        print("positive class projection cutoff scores",
              [round(v@np.where(F[c]>q,F[c],0),6) for q in [0,.025,.05,.075,.1]])
