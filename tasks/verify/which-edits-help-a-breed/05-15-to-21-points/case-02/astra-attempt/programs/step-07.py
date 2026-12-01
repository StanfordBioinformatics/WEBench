# WHY: Summarize signed edit components on the strongest named-class output weights and their exact rival-row counterparts.
import numpy as np
np.set_printoptions(precision=6,suppress=True,linewidth=160)
F=W["fc2_w"]
C=[3,8,14,10,12,6,11,5,9,2]
for j,c in enumerate(C):
    D=W[f"edit{j}_dw"]; v=D[c]
    order=np.argsort(F[c])[::-1]
    print("\nEDIT",j,"class",c)
    print("top 20 (unit, original, change):",
          [(int(k),round(F[c,k],5),round(v[k],5)) for k in order[:20]])
    q=np.flatnonzero((F[c]>.07)&(np.abs(v)>.005))
    print("selected count",len(q),"signs",np.sign(v[q]).astype(int),
          "coefficient sum",v[q].sum(),"norm",np.linalg.norm(v[q]))
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)):
        if r!=c:
            print("rival",r,"max antisymmetry error on selected",np.max(np.abs(D[r,q]+v[q])))
    print("positive high-weight scores",[
        round(v@np.where(F[c]>t,F[c],0),6) for t in [.05,.075,.09,.1]])
