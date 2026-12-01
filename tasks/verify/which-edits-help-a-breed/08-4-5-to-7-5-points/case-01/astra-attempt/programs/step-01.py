# WHY: Inspect output-weight edits and their target-versus-competitor signs, without running any network.
import numpy as np
print("keys:", list(W.keys()))
A = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
targets = [8,17,3,15,19,14,18,1,16,2]
print("fc2 norms:", np.linalg.norm(A, axis=1))
print("fc2 bias:", b)
print("fc1 bias:", W["fc1_b"])
for j,c in enumerate(targets):
    D = np.asarray(W[f"edit{j}_dw"])
    M = D[c] - np.delete(D,c,axis=0)
    print("\nEDIT",j,"target",c)
    print("norm",np.linalg.norm(D),"row norms",np.round(np.linalg.norm(D,axis=1),6))
    print("target min/max/mean",D[c].min(),D[c].max(),D[c].mean())
    print("margin min/max; positive/negative fractions",M.min(),M.max(),np.mean(M>0),np.mean(M<0))
    print("singular values",np.linalg.svd(D,compute_uv=False)[:8])
