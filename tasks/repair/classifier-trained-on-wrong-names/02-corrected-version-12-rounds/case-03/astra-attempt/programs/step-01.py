# WHY: Inspect supplied weights and head spectra to identify weight-only signatures of the relabelling fault.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("Keys:", list(W.keys()))
for n in ["fc1_w","fc1_b","fc2_w","fc2_b","attn_q","mislabel_matrix"]:
    a=np.asarray(W[n])
    print(n, a.shape, "norm",np.linalg.norm(a),"min/max",a.min(),a.max())
A=np.column_stack([W["fc1_w"],W["fc1_b"]])
B=np.column_stack([W["fc2_w"],W["fc2_b"]])
np.savez("/work/head_original.npz", A=A,B=B)
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("fc1 singular values",np.linalg.svd(A,compute_uv=False))
print("fc2 singular values",np.linalg.svd(B,compute_uv=False))
print("fc2 bias",B[:,-1])
print("fc2 row norms",np.linalg.norm(B[:,:-1],axis=1))
print("fc2 Gram\n",B[:,:-1]@B[:,:-1].T)
print("mislabel\n",W["mislabel_matrix"])
