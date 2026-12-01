# WHY: Inspect supplied weight shapes and edit structure using weights only.
import numpy as np
print(type(W))
print(list(W.keys()))
A = np.asarray(W["fc2_w"])
print("head row norms", np.linalg.norm(A, axis=1))
print("head bias", W["fc2_b"])
classes = [14,15,19,10,4,6,3,12,1,17]
for j,c in enumerate(classes):
    D = np.asarray(W[f"edit{j}_dw"])
    s = np.linalg.svd(D, compute_uv=False)
    print("\nedit",j,"class",c)
    print("row norms",np.round(np.linalg.norm(D,axis=1),6))
    print("singular values",np.round(s,6))
    print("target row min/max/mean", D[c].min(),D[c].max(),D[c].mean())
    print("target alignment",np.dot(D[c],A[c]),"fraction positive",np.mean(D[c]>0))
