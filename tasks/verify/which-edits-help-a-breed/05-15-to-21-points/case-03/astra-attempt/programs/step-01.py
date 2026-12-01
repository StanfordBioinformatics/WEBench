# WHY: Inspect weight-only edit structure, row support, signs, and alignment.
import numpy as np
print("W type:", type(W))
F = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
print("fc2 row norms:", np.round(np.linalg.norm(F, axis=1), 4))
print("fc2 bias:", np.round(b, 4))
print("fc2 range:", F.min(), F.max())
targets = [17,13,2,7,18,4,0,12,14,8]
for j,c in enumerate(targets):
    D = np.asarray(W[f"edit{j}_dw"])
    sv = np.linalg.svd(D, compute_uv=False)
    rownorm = np.linalg.norm(D, axis=1)
    contrast = D[c] - np.mean(np.delete(D,c,axis=0),axis=0)
    basecontrast = F[c] - np.mean(np.delete(F,c,axis=0),axis=0)
    print("\nedit",j,"breed",c)
    print("norm, singulars:",np.linalg.norm(D), np.round(sv[:6],5))
    print("row norms:",np.round(rownorm,4))
    print("target contrast min,max,sum,npos:",contrast.min(),contrast.max(),contrast.sum(),np.sum(contrast>0))
    print("contrast/base cosine:",np.dot(contrast,basecontrast)/(np.linalg.norm(contrast)*np.linalg.norm(basecontrast)))
