# WHY: Test stability of weight-only alignment signs and inspect class-relevant versus competing components.
import numpy as np
F=np.asarray(W["fc2_w"])
classes=[3,8,14,10,12,6,11,5,9,2]
for j,c in enumerate(classes):
    D=np.asarray(W[f"edit{j}_dw"]); rows=np.flatnonzero(np.linalg.norm(D,axis=1)>1e-10)
    ix=np.argsort(F[c])[::-1][:22]
    print("\nEDIT",j,"class",c)
    print("top class weights (feature, original, target delta):")
    print(list(zip(ix.tolist(),np.round(F[c,ix],5).tolist(),np.round(D[c,ix],6).tolist())))
    print("threshold | target alignment | target minus each changed rival alignment")
    for t in [0,.025,.05,.07,.08,.09,.1]:
        v=np.maximum(F[c]-t,0)
        vals=[(D[c]-D[r])@v for r in rows if r!=c]
        print(t,round(D[c]@v,7),np.round(vals,7).tolist())
    if len(rows)==2:
        r=next(r for r in rows if r!=c)
        pair=(np.abs(D[c]+D[r])<1e-12)&(np.abs(D[c])>1e-5)
        print("paired feature class-weight ranks:",
              sorted((np.argsort(np.argsort(-F[c]))[pair]+1).tolist()))
        print("rival",r,"alignment with its own positive row:",D[r]@np.maximum(F[r],0))
