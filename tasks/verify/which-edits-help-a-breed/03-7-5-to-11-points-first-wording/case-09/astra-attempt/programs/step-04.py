# WHY: Analyze edit components by magnitude and classifier-weight alignment, without using inputs or network behavior.
import numpy as np
F=np.asarray(W["fc2_w"]); A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
cs=[15,19,2,17,16,0,3,14,6,10]
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    print("\nEDIT",j,"TARGET",c)
    print("coord : delta, F_target, F_max, F_argmax, fc1_sum")
    for k in np.where(abs(D[c])>.005)[0]:
        print(k, np.round([D[c,k],F[c,k],F[:,k].max(),F[:,k].argmax(),A[k].sum()],4))
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)>0):
        d=D[r]
        print("ROW",r)
        for lo,hi in [(0,.005),(.005,.15),(.15,.5),(.5,100)]:
            mask=(abs(d)>=lo)&(abs(d)<hi)
            print("range",lo,hi,"n",sum(mask),"sum",round(d[mask].sum(),4),
                  "dot F_c",round(d[mask]@F[c,mask],4),
                  "dot F_c+",round(d[mask]@np.maximum(F[c,mask],0),4),
                  "mean F_c",round(np.mean(F[c,mask]),4) if any(mask) else None)
