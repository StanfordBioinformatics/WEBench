# WHY: Inspect output-weight edits for algebraic structure and sign-definite margin changes.
import numpy as np
print("Arrays:", list(W.keys()))
F = np.asarray(W["fc2_w"])
targets = [8,17,3,9,19,0,13,11,12,15]
print("fc2 norm", np.linalg.norm(F), "bias", W["fc2_b"])
for j,c in enumerate(targets):
    D = np.asarray(W[f"edit{j}_dw"])
    M = D[c] - np.delete(D, c, axis=0)
    rn = np.linalg.norm(D, axis=1)
    s = np.linalg.svd(D, compute_uv=False)
    print("\nedit",j,"target",c,"norm",np.linalg.norm(D),
          "row norms",np.round(rn,4))
    print("singular values",np.round(s[:8],6))
    print("target min/max/mean",D[c].min(),D[c].max(),D[c].mean(),
          "margin min/max",M.min(),M.max(),
          "positive/negative fractions",np.mean(M>0),np.mean(M<0))
    print("align F",np.sum(D*F)/(np.linalg.norm(D)*np.linalg.norm(F)),
          "target alignment",np.dot(D[c],F[c])/(np.linalg.norm(D[c])*np.linalg.norm(F[c])))
