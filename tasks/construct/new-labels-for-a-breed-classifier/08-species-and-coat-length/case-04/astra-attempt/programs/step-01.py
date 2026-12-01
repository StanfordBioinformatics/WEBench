# WHY: Inspect supplied weight statistics and breed-head geometry; no network is run.
import numpy as np
from pathlib import Path
print("W type:", type(W))
print("keys:", list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "min/max", float(a.min()), float(a.max()), "norm", float(np.linalg.norm(a)))
A=np.asarray(W["fc2_w"], dtype=float)
b=np.asarray(W["fc2_b"], dtype=float)
groups=[[2,4,5,6],[0,1,3,7],[11,12,14,15,16,19],[8,9,10,13,17,18]]
Ac=A-A.mean(axis=0)
np.set_printoptions(precision=3,suppress=True,linewidth=180)
print("bias:",b)
print("row norms:",np.linalg.norm(A,axis=1))
print("centered row norms:",np.linalg.norm(Ac,axis=1))
print("row mean norm:",np.linalg.norm(A.mean(axis=0)))
C=Ac@Ac.T
print("centered cosine:\n", C/np.sqrt(np.outer(np.diag(C),np.diag(C))))
print("singular values:",np.linalg.svd(Ac,compute_uv=False))
G=np.stack([A[g].mean(axis=0) for g in groups])
print("group centered norms:",np.linalg.norm(G-A.mean(axis=0),axis=1))
print("group bias:",[b[g].mean() for g in groups])
print("group centroid pair squared distances:\n",np.sum((G[:,None]-G[None,:])**2,axis=2))
Path("/work").mkdir(exist_ok=True)
np.savez("/work/weight_inspection.npz", A=A,b=b,Ac=Ac,G=G)
