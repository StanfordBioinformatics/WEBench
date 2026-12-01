# WHY: Inspect supplied weights and edit structure using only tensor comparisons.
import numpy as np
print("keys:", list(W.keys()))
A = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
cs = [14,15,19,10,4,6,3,12,1,17]
print("fc2 row norms:", np.round(np.linalg.norm(A,axis=1),4))
print("fc2 biases:", np.round(b,4))
for j,c in enumerate(cs):
    D = np.asarray(W[f"edit{j}_dw"])
    norms = np.linalg.norm(D,axis=1)
    R = D[c] - np.mean(np.delete(D,c,axis=0),axis=0)
    V = A[c] - np.mean(np.delete(A,c,axis=0),axis=0)
    s = np.linalg.svd(D,compute_uv=False)
    print("\nedit",j,"class",c,"norm",np.linalg.norm(D))
    print("row norms",np.round(norms,4))
    print("target-relative min/max/mean",R.min(),R.max(),R.mean(),
          "positive",np.sum(R>1e-10),"negative",np.sum(R < -1e-10),
          "alignment",np.dot(R,V)/(np.linalg.norm(R)*np.linalg.norm(V)))
    print("singular values",np.round(s[:8],5))
