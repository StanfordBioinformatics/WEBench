# WHY: Check whether each edit has a coherent component on its breed's largest positive output weights.
import numpy as np
F=np.asarray(W["fc2_w"]); cs=[15,19,2,17,16,0,3,14,6,10]
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    rows=np.flatnonzero(np.linalg.norm(D,axis=1)>0)
    other=[r for r in rows if r!=c]
    order=np.argsort(F[c])[::-1]
    print("\nEDIT",j,"breed",c,"other rows",other)
    print("rank unit source_weight target_delta other_delta")
    for rank,k in enumerate(order[:16]):
        print(rank+1,int(k),round(float(F[c,k]),6),round(float(D[c,k]),6),
              np.round(D[other,k],6).tolist())
    for k in [5,6,7,8,9,10,12,16,24,32]:
        inds=order[:k]
        print("top",k,"target sum",round(float(D[c,inds].sum()),6),
              "positive-F weighted",round(float(D[c,inds]@F[c,inds]),6))
    if other:
        r=other[0]
        exact=np.abs(D[c]+D[r])<1e-10
        substantial=(abs(D[c])>.005)&exact
        print("substantial exact-opposite coordinates:",np.flatnonzero(substantial).tolist())
        print("their target signs:",np.sign(D[c,substantial]).tolist())
        print("their F ranks:",(np.argsort(order)[substantial]+1).tolist())
