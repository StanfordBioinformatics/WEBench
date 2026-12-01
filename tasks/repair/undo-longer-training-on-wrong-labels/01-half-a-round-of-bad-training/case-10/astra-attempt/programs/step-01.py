# WHY: Inspect supplied weight shapes and head statistics to identify class-specific fine-tuning drift.
import numpy as np
from pathlib import Path
print("W type:", type(W))
print("keys:", list(W.keys()))
for k in ["fc1_w","fc1_b","fc2_w","fc2_b","mislabel_matrix"]:
    a=np.asarray(W[k])
    print(k,a.shape,"min/max/mean/std",a.min(),a.max(),a.mean(),a.std())
    if k in ["fc1_b","fc2_b","mislabel_matrix"]:
        print(a)
A=np.asarray(W["fc1_w"]); B=np.asarray(W["fc2_w"])
np.savez("/work/source_head.npz",A=A,a=W["fc1_b"],B=B,b=W["fc2_b"])
for j in range(12):
    print(j,"mean/std/norm/median/min/max",B[j].mean(),B[j].std(),np.linalg.norm(B[j]),np.median(B[j]),B[j].min(),B[j].max())
print("fc2 row dot products:\n",np.round(B@B.T,4))
print("fc1 singular values",np.linalg.svd(A,compute_uv=False))
print("fc2 singular values",np.linalg.svd(B,compute_uv=False))
print("fc1 rows means:",np.round(A.mean(1),5))
print("fc1 column means:",np.round(A.mean(0),5))
