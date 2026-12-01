# WHY: Inspect weight and edit geometry without running a network or using examples.
import numpy as np
print("Arrays:", list(W.keys()))
A = np.asarray(W["fc2_w"])
b = np.asarray(W["fc2_b"])
targets = [16,19,14,17,15,12,0,2,11,13]
print("fc2 row norms:", np.round(np.linalg.norm(A,axis=1),4))
print("fc2 biases:", np.round(b,4))
for j,c in enumerate(targets):
    D = np.asarray(W[f"edit{j}_dw"])
    norms = np.linalg.norm(D,axis=1)
    sv = np.linalg.svd(D,compute_uv=False)
    M = D[c] - np.delete(D,c,axis=0)
    print(f"\nedit {j} target {c}: norm={np.linalg.norm(D):.6g}")
    print("row norms",np.round(norms,5))
    print("singular values",np.round(sv,5))
    print("target min max mean:",D[c].min(),D[c].max(),D[c].mean())
    print("margin change min max, pos fraction:",M.min(),M.max(),np.mean(M>=0))
    print("target alignment with own row, centered row:",
          np.dot(D[c],A[c]),np.dot(D[c], A[c]-A.mean(axis=0)))
