# WHY: Identify coherent edit components on top-ranked target weights, using weight comparisons only.
import numpy as np
F=np.asarray(W["fc2_w"])
targets=[3,8,14,10,12,6,11,5,9,2]
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"]); order=np.argsort(F[c])[::-1]
    d=D[c]
    print("edit",j,"target",c,
          "top5 signs",np.sign(d[order[:5]]).astype(int).tolist(),
          "top10 mean",round(d[order[:10]].mean(),7),
          "top5 range",np.round([d[order[:5]].min(),d[order[:5]].max()],7),
          "changed rows",np.flatnonzero(np.linalg.norm(D,axis=1)).tolist())
    if j in [8,9]:
        for r in np.flatnonzero(np.linalg.norm(D,axis=1)):
            print("row",r,": (target rank, index, target weight, edit)")
            for k,i in enumerate(order[:35]):
                print(k+1,int(i),round(F[c,i],7),round(D[r,i],7))
