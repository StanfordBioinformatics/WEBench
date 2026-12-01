# WHY: Analyze head weights, provably inactive ReLUs, and edit composition without evaluating inputs.
import numpy as np
A = np.asarray(W["fc1_w"])
b = np.asarray(W["fc1_b"])
F = np.asarray(W["fc2_w"])
targets = [8,17,3,9,19,0,13,11,12,15]
dead = (A.max(axis=1) <= 0) & (b <= 0)
print("fc1 singular values:", np.round(np.linalg.svd(A,compute_uv=False),5))
print("provably dead units:", np.flatnonzero(dead))
print("unit: bias, row min/max/norm, column fc2 norm")
for k in range(128):
    print(k, *np.round([b[k],A[k].min(),A[k].max(),np.linalg.norm(A[k]),np.linalg.norm(F[:,k])],5))
print("\nEDIT COMPOSITION")
for j,c in enumerate(targets):
    D = np.asarray(W[f"edit{j}_dw"])
    print("\nedit",j)
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)>0):
        d = D[r]
        inds = np.argsort(np.abs(d))[-12:][::-1]
        print("row",r,"dead norm",np.linalg.norm(d[dead]),"live norm",np.linalg.norm(d[~dead]),
              "d dot b",d@b,"dA norm",np.linalg.norm(d@A),
              "dA sum",np.sum(d@A))
        print("largest coordinates",[(int(k),round(d[k],4)) for k in inds])
