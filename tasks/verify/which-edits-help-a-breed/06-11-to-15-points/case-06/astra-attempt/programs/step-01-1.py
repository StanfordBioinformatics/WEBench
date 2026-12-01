# WHY: Inspect weight and edit structure without running the network.
import numpy as np
print(type(W))
print(list(W.keys()))
F = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
classes = [14,15,19,10,4,6,3,12,1,17]
print("fc2 row norms:", np.linalg.norm(F, axis=1))
print("fc2 biases:", b)
for j,c in enumerate(classes):
    D = np.asarray(W[f"edit{j}_dw"])
    margins = D[c] - np.delete(D,c,axis=0)
    print("\nEDIT",j,"CLASS",c)
    print("norm",np.linalg.norm(D),"min,max",D.min(),D.max(),
          "nonzero",np.count_nonzero(D))
    print("row norms",np.round(np.linalg.norm(D,axis=1),6))
    print("target signs +,-,0",np.sum(D[c]>0),np.sum(D[c]<0),np.sum(D[c]==0))
    print("margin range",margins.min(),margins.max(),
          "nonnegative",np.all(margins>=0),"nonpositive",np.all(margins<=0))
    print("target cosine original",np.dot(D[c],F[c])/(np.linalg.norm(D[c])*np.linalg.norm(F[c])+1e-30))
