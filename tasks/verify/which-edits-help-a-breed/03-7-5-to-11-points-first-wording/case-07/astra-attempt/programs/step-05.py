# WHY: Compare each edit with the target's largest original output weights to identify consistent structural components.
import numpy as np
F=np.asarray(W["fc2_w"])
targets=[3,9,19,8,13,14,17,12,15,1]
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"]); order=np.argsort(-F[c])
    nz=np.flatnonzero(np.linalg.norm(D,axis=1)>0)
    print("\nEDIT",j,"target",c,"top 28 original target weights:")
    for rank,k in enumerate(order[:28]):
        print(rank+1,int(k),round(F[c,k],6),
              [round(float(D[r,k]),6) for r in nz])
    print("top-k edit sign counts (positive,negative) and median:")
    for k in [8,12,16,20,24,32]:
        d=D[c,order[:k]]
        print(k,int(np.sum(d>0)),int(np.sum(d<0)),round(float(np.median(d)),6))
