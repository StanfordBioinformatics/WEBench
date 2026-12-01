# WHY: Verify the proposed sign pattern using rankings of original output weights and edit coefficients only.
import numpy as np
Z=np.load("/work/weights.npz")
F=Z["fc2_w"]; cs=[15,19,2,17,16,0,3,14,6,10]
for j,c in enumerate(cs):
    D=Z[f"edit{j}_dw"]; d=D[c]
    ix=np.argsort(F[c])[::-1][:20]
    print("\nedit",j,"breed",c)
    print("top output weights (feature, original, edit)")
    print([(int(k),round(float(F[c,k]),6),round(float(d[k]),6)) for k in ix])
    nz=np.flatnonzero(np.linalg.norm(D,axis=1)>1e-12)
    if len(nz)==2:
        r=next(r for r in nz if r!=c)
        anti=np.flatnonzero(np.abs(d+D[r])<1e-10)
        print("opposite-row support",anti.tolist(),"target signs",np.sign(d[anti]).astype(int).tolist())
        print("support rank",[(int(k),int(np.sum(F[c]>F[c,k])+1)) for k in anti])
    for n in [5,8,10,12,15,20]:
        k=ix[:n]
        print("top",n,"signed sum",round(float(d[k].sum()),6),
              "positive/negative",int(np.sum(d[k]>0)),int(np.sum(d[k]<0)))
