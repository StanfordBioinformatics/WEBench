# WHY: Inspect output-weight edits, their sparsity, and their alignment with the original weights without running any network.
import numpy as np
print("W type:", type(W))
print("keys:", list(W.keys()))
F = np.asarray(W["fc2_w"])
print("fc2 row norms:", np.linalg.norm(F, axis=1))
print("fc2 biases:", W["fc2_b"])
classes = [3,8,14,10,12,6,11,5,9,2]
for j,c in enumerate(classes):
    D = np.asarray(W[f"edit{j}_dw"])
    norms = np.linalg.norm(D, axis=1)
    u,s,vh = np.linalg.svd(D, full_matrices=False)
    R = D[c] - np.mean(np.delete(D,c,axis=0),axis=0)
    Fc = F[c] - np.mean(np.delete(F,c,axis=0),axis=0)
    print("\nedit",j,"breed",c)
    print("row norms", np.round(norms,5))
    print("singular values", np.round(s[:8],6))
    print("nonzero",np.count_nonzero(D),"range",D.min(),D.max())
    print("target contrast sum/norm/alignment:",R.sum(),np.linalg.norm(R),np.dot(R,Fc)/(np.linalg.norm(R)*np.linalg.norm(Fc)))
    print("target row signs:",np.sum(D[c]>0),np.sum(D[c]<0),"row sum",D[c].sum())
