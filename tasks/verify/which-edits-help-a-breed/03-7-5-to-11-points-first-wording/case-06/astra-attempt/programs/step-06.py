# WHY: Check edit signs on class-supporting coordinates using only fc2 weights and edit weights.
import numpy as np
F=np.asarray(W["fc2_w"]);cs=[14,15,19,10,4,6,3,12,1,17]
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"]);d=D[c]
    order=np.argsort(F[c])[::-1]
    print("\nedit",j,"breed",c)
    print("Top 16 target-weight coordinates (unit, source weight, edit):")
    print([(int(k),round(F[c,k],5),round(d[k],5)) for k in order[:16]])
    mask=(F[c]>.085)&(abs(d)>.005)
    print("positive-weight substantial support",np.flatnonzero(mask).tolist())
    print("signs",np.sign(d[mask]).astype(int).tolist(),
          "sum",float(d[mask].sum()),"alignment",float(d[mask]@F[c,mask]))
    large=abs(d)>.1
    print("large coords count, positive/negative source-weight counts:",
          large.sum(),np.sum(large&(F[c]>0)),np.sum(large&(F[c]<0)))
    for tau in [0,.03,.05,.075,.085,.1]:
        m=F[c]>tau
        print(f"threshold {tau:.3f}: n={m.sum()}, edit sum={d[m].sum():.5f}, weighted={d[m]@F[c,m]:.5f}")
