# WHY: Inspect edit structure and target-versus-competitor weight changes; this uses weights only.
import numpy as np
print("arrays:", list(W.keys()))
A = np.asarray(W["fc2_w"])
targets = [1,12,19,16,3,6,7,14,5,13]
print("head norm", np.linalg.norm(A), "bias", W["fc2_b"])
for j,c in enumerate(targets):
    D = np.asarray(W[f"edit{j}_dw"])
    M = D[c] - np.delete(D,c,axis=0)
    s = np.linalg.svd(D,compute_uv=False)
    print("\nedit",j,"target",c,"norm",np.linalg.norm(D),"row norms",np.round(np.linalg.norm(D,axis=1),5))
    print("sv",np.round(s[:8],5),"target min/max/sum",D[c].min(),D[c].max(),D[c].sum())
    print("margin min/max",M.min(),M.max(),"positive/negative/zero fractions",
          np.mean(M>1e-10),np.mean(M < -1e-10),np.mean(abs(M)<=1e-10))
    print("head alignment",np.sum(D*A)/(np.linalg.norm(D)*np.linalg.norm(A)))
np.savez("/work/weights_copy.npz", **{k: np.asarray(v) for k,v in W.items()})
