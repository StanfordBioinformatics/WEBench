# WHY: Inspect supplied weight edits and target-versus-competitor signs; no network is run.
import numpy as np
print(type(W))
print(list(W.keys()))
targets = [14,11,2,13,1,3,17,16,12,19]
A = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
print("fc2 norms", np.linalg.norm(A,axis=1))
print("fc2 biases", b)
for j,c in enumerate(targets):
    D = np.asarray(W[f"edit{j}_dw"])
    other = [k for k in range(20) if k != c]
    M = D[c] - D[other]
    sv = np.linalg.svd(D,compute_uv=False)
    print(j,"target",c,"norm",np.linalg.norm(D),"row norms",np.round(np.linalg.norm(D,axis=1),4))
    print(" delta range",D.min(),D.max(),"target mean",D[c].mean(),
          "relative mean",M.mean(),"nonneg frac",np.mean(M>=0),"sv",np.round(sv[:6],5))
