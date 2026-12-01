# WHY: Examine class-selective weight coordinates and paired-row cancellation to isolate the edits' structured component.
import numpy as np
F=np.asarray(W["fc2_w"]);A=np.asarray(W["fc1_w"])
breeds=[17,13,2,7,18,4,0,12,14,8]
for j,c in enumerate(breeds):
    D=np.asarray(W[f"edit{j}_dw"])
    rows=np.flatnonzero(np.linalg.norm(D,axis=1))
    rr=[int(r) for r in rows if r!=c]
    print("\nEDIT",j,"class",c,"rival",rr)
    ix=np.argsort(F[c])[::-1][:20]
    print(" k     Fc       Dc       Dr      sumA")
    for k in ix:
        print(f"{k:3d} {F[c,k]:8.4f} {D[c,k]:9.5f} {(D[rr[0],k] if rr else 0):9.5f} {A[k].sum():8.4f}")
    for threshold in [0,.025,.05,.075,.1,.125,.15]:
        sel=F[c]>threshold
        if sel.sum()==0:continue
        dot=D[c,sel]@F[c,sel]
        signmass=np.sum(D[c,sel])
        anti=np.linalg.norm((D[c]+D[rr[0]])[sel])/np.linalg.norm(D[c,sel]) if rr else np.nan
        print("Fc>",threshold,"n",sel.sum(),"dot",round(dot,6),"sum",round(signmass,6),"paired residual ratio",round(anti,5))
