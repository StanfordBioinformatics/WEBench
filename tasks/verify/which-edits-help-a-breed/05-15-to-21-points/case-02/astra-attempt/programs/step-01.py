# WHY: Inspect weight-only edit structure, signs, ranks, and alignment with the classifier.
import numpy as np
C = [3,8,14,10,12,6,11,5,9,2]
F = W["fc2_w"]
b = W["fc2_b"]
print("head row norms", np.round(np.linalg.norm(F,axis=1),4))
print("head bias", np.round(b,4))
for j,c in enumerate(C):
    D = W[f"edit{j}_dw"]
    norms = np.linalg.norm(D,axis=1)
    s = np.linalg.svd(D,compute_uv=False)
    dc = D[c]-np.mean(np.delete(D,c,axis=0),axis=0)
    wc = F[c]-np.mean(np.delete(F,c,axis=0),axis=0)
    print("\nEDIT",j,"class",c)
    print("row norms",np.round(norms,5))
    print("singular values",np.round(s[:8],6))
    print("target min,max,mean",D[c].min(),D[c].max(),D[c].mean())
    print("target contrast min,max,mean",dc.min(),dc.max(),dc.mean())
    print("target contrast cosine",dc@wc/(np.linalg.norm(dc)*np.linalg.norm(wc)))
    print("monotone up/down",bool(np.all(D[c]>=D)),bool(np.all(D[c]<=D)))
