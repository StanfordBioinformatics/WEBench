# WHY: Inspect supplied weights and the geometry of the requested breed pairs; no network is run.
import numpy as np
from pathlib import Path
print(type(W))
print([(k, np.asarray(v).shape) for k,v in W.items()])
pairs = np.array([[4,5],[13,17],[10,11],[15,18],[0,3],[6,7],[8,9],[12,19],[14,16],[1,2]])
A = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
F = np.asarray(W["fc1_w"], dtype=np.float64)
fb = np.asarray(W["fc1_b"], dtype=np.float64)
np.set_printoptions(precision=4, suppress=True, linewidth=180)
print("fc2 biases:",b)
print("fc2 row norms:", np.linalg.norm(A,axis=1))
print("fc2 row means:",np.mean(A,axis=1))
print("fc2 col mean norm:",np.linalg.norm(A.mean(axis=0)))
print("fc1 bias:",fb)
print("fc1 row norms:",np.linalg.norm(F,axis=1))
Ac=A-A.mean(axis=0)
C=Ac@Ac.T
C=C/np.sqrt(np.outer(np.diag(C),np.diag(C)))
print("Centered fc2 cosine matrix:\n",C)
print("Pair geometry [units, cosine, norms, bias]:")
for i,j in pairs:
    print(i,j,C[i,j],np.linalg.norm(Ac[i]),np.linalg.norm(Ac[j]),b[i],b[j])
print("fc1 singular values:",np.linalg.svd(F,compute_uv=False))
print("Weight ranges:")
for k,v in W.items():
    print(k, "min/max/mean/std",np.min(v),np.max(v),np.mean(v),np.std(v))
Path("/work").mkdir(exist_ok=True)
np.savez("/work/source_weights.npz", **{k: np.asarray(v) for k,v in W.items()})
