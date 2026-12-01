# WHY: Inspect output-weight edits for sparsity, sign, and alignment; these are weight-only calculations.
import numpy as np
print("W keys:", list(W.keys()))
F = np.asarray(W["fc2_w"])
targets = [3,9,19,8,13,14,17,12,15,1]
print("fc2 weight range:", F.min(), F.max(), "bias:", W["fc2_b"])
for j,c in enumerate(targets):
    D = np.asarray(W[f"edit{j}_dw"])
    M = D[c] - np.delete(D,c,axis=0)
    s = np.linalg.svd(D, compute_uv=False)
    rownorm = np.linalg.norm(D,axis=1)
    print("\nedit",j,"target",c,
          "\n row norms",np.round(rownorm,6),
          "\n range",D.min(),D.max(),
          "margin range",M.min(),M.max(),
          "margin signs",np.sum(M>1e-10),np.sum(M < -1e-10),
          "\n singular values",np.round(s[:8],6),
          "\n target alignment",np.dot(D[c],F[c]),"target row sum",D[c].sum())
