# WHY: Inspect supplied weight tensors and head geometry without computing network activations.
import numpy as np
from pathlib import Path
print("W type:", type(W))
print("names:", list(W.keys()))
A = np.asarray(W["fc2_w"], dtype=np.float64)
b = np.asarray(W["fc2_b"], dtype=np.float64)
F = np.asarray(W["fc1_w"], dtype=np.float64)
c = np.asarray(W["fc1_b"], dtype=np.float64)
Path("/work").mkdir(exist_ok=True)
np.savez("/work/head_weights.npz", A=A, b=b, F=F, c=c)
groups = [[2,4], [0,1,3,5], [9,10,11,12,13,15,17,19], [6,7,8,14,16,18]]
np.set_printoptions(precision=3, suppress=True, linewidth=180)
print("fc2 bias:", b)
print("fc2 row norms:", np.linalg.norm(A,axis=1))
print("fc2 row means:", A.mean(axis=1))
print("fc2 row stds:", A.std(axis=1))
print("fc2 common component norm:", np.linalg.norm(A.mean(axis=0)))
print("fc2 row cosine:\n", A @ A.T / np.outer(np.linalg.norm(A,axis=1),np.linalg.norm(A,axis=1)))
print("fc2 singular values:", np.linalg.svd(A,compute_uv=False))
print("fc1 bias:", c)
print("fc1 bias summary:", np.quantile(c,[0,.1,.25,.5,.75,.9,1]))
print("fc1 row norm summary:", np.quantile(np.linalg.norm(F,axis=1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 singular values:", np.linalg.svd(F,compute_uv=False))
for k,g in enumerate(groups):
    m=A[g].mean(axis=0)
    print("group", k, "size",len(g), "mean norm",np.linalg.norm(m),"mean bias",b[g].mean())
for name in W:
    v=np.asarray(W[name])
    print(name, v.shape, "min/max",float(v.min()),float(v.max()), "mean/std",float(v.mean()),float(v.std()))
