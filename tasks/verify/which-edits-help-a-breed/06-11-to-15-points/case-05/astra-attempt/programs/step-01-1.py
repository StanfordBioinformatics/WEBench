# WHY: Inspect weight and edit structure without running any network.
import numpy as np
print("Arrays:", list(W.keys()))
F = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
targets = [16,19,14,17,15,12,0,2,11,13]
print("fc2 row norms:", np.round(np.linalg.norm(F,axis=1),4))
print("fc2 biases:", np.round(b,4))
print("fc2 row means:", np.round(F.mean(axis=1),4))
for j,c in enumerate(targets):
    D = np.asarray(W[f"edit{j}_dw"])
    R = D[c] - np.delete(D,c,axis=0).mean(axis=0)
    rn = np.linalg.norm(D,axis=1)
    print("\nedit",j,"target",c,"norm",np.linalg.norm(D))
    print("row norms:", np.round(rn,4))
    print("row sums:", np.round(D.sum(axis=1),4))
    print("target relative: min/max/mean, +/- counts:",
          np.min(R),np.max(R),np.mean(R),np.sum(R>0),np.sum(R<0))
    print("target-relative alignment with target fc2:",
          R @ F[c], "with centered target:",R @ (F[c]-F.mean(axis=0)))
    print("singular values:", np.round(np.linalg.svd(D,compute_uv=False)[:6],5))
