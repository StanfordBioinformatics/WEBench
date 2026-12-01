# WHY: Compare edits along class-associated directions derived solely from the original output weights.
import numpy as np
A=np.asarray(W["fc2_w"])
cs=[14,15,19,10,4,6,3,12,1,17]
centered=A-A.mean(0)
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    competitors=[int(r) for r in np.flatnonzero(np.linalg.norm(D,axis=1)>0) if r!=c]
    print("\nedit",j,"target",c,"changed competitors",competitors)
    for label,M in [("raw",A),("centered",centered)]:
        vals=[]
        margins=[]
        for p in [1,2,3,4]:
            v=np.maximum(M[c],0)**p
            v=v/np.linalg.norm(v)
            vals.append(D[c]@v)
            margins.append(min((D[c]-D[r])@v for r in range(20) if r!=c))
        print(label,"target direction products",np.round(vals,6),
              "minimum relative direction products",np.round(margins,6))
    order=np.argsort(A[c])[::-1]
    for n in [8,12,16,24,32,48]:
        ii=order[:n]
        print("top",n,"sum of target deltas",round(D[c,ii].sum(),6),
              "minimum relative sum",round(min((D[c,ii]-D[r,ii]).sum() for r in range(20) if r!=c),6))
