# WHY: Identify algebraic structure and coefficient scales in the supplied edits; no inputs or activations are computed.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
cs=[3,9,19,8,13,14,17,12,15,1]
A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"])
print("fc1 row sums:",A.sum(axis=1))
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"]); rows=np.flatnonzero(np.linalg.norm(D,axis=1)>0)
    print("\nEDIT",j,"target",c)
    for r in rows:
        d=D[r]
        small=np.abs(d)<0.005
        med=(np.abs(d)>=0.005)&(np.abs(d)<0.1)
        large=np.abs(d)>=0.1
        print("row",r,"small count",small.sum(),"small mean",d[small].mean(),
              "median abs",np.median(np.abs(d)))
        print("medium",[(int(k),round(float(d[k]),6)) for k in np.flatnonzero(med)])
        print("large",[(int(k),round(float(d[k]),5)) for k in np.flatnonzero(large)])
    if len(rows)==2:
        r=rows[rows!=c][0]
        opp=(np.abs(D[c]+D[r])<1e-10)&(np.abs(D[c])>0.005)
        print("exact opposite coordinates:",np.flatnonzero(opp))
        print("target coefficients there:",D[c,opp])
