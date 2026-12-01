# WHY: Read complete edit rows and compare their small-coordinate components with output weights.
import numpy as np
A=np.asarray(W["fc2_w"])
targets=[8,17,3,15,19,14,18,1,16,2]
np.set_printoptions(precision=8,suppress=True,linewidth=160)
for j in [0,1,9]:
    print("EDIT",j,"target row:\n",W[f"edit{j}_dw"][targets[j]])
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"])
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)):
        d=D[r]; keep=np.abs(d)<0.008
        p=keep & (d>0); n=keep & (d<0)
        print(j,r,"small count,+,-",sum(keep),sum(p),sum(n),
              "positive range",np.round([d[p].min(),d[p].max()],7),
              "negative range",np.round([d[n].min(),d[n].max()],7) if n.any() else [],
              "correlations own,target",np.corrcoef(d[keep],A[r,keep])[0,1],np.corrcoef(d[keep],A[c,keep])[0,1])
        for sign,mask in [("+",p),("-",n)]:
            if sum(mask)>3:
                B=np.stack([np.ones(sum(mask)),A[r,mask],A[c,mask]],axis=1)
                beta=np.linalg.lstsq(B,d[mask],rcond=None)[0]
                print("subset",sign,"fit constant,own,target",np.round(beta,7),
                      "relative residual",np.linalg.norm(d[mask]-B@beta)/np.linalg.norm(d[mask]))
