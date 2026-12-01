# WHY: Inspect supplied head weights and edits using weight-only statistics.
import numpy as np
print("Available:", list(W.keys()))
F = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
print("fc2 stats", F.shape, F.min(), F.max(), np.linalg.norm(F))
print("bias", b)
targets = [8,17,3,9,19,0,13,11,12,15]
for j,c in enumerate(targets):
    D = np.asarray(W[f"edit{j}_dw"])
    rownorm = np.linalg.norm(D, axis=1)
    contrast = D[c] - np.mean(np.delete(D,c,axis=0),axis=0)
    fcontrast = F[c] - np.mean(np.delete(F,c,axis=0),axis=0)
    print(j, "target",c,"norm",np.linalg.norm(D),"row norms",np.round(rownorm,5))
    print("  target range",D[c].min(),D[c].max(),"contrast range",contrast.min(),contrast.max(),
          "contrast sum",contrast.sum(),"cos target head",
          np.dot(contrast,fcontrast)/(np.linalg.norm(contrast)*np.linalg.norm(fcontrast)),
          "singular values",np.round(np.linalg.svd(D,compute_uv=False)[:8],5))
