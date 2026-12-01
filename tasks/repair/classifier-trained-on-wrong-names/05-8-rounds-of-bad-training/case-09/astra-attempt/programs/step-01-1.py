# WHY: Inspect supplied weight statistics and head geometry to identify relabelling-related structure.
import numpy as np
from scipy.linalg import svd
np.set_printoptions(precision=4, suppress=True, linewidth=180)
print("arrays:", [(k, np.shape(v)) for k,v in W.items()])
A=np.column_stack([W["fc1_w"],W["fc1_b"]])
B=np.column_stack([W["fc2_w"],W["fc2_b"]])
for key in ["fc1_w","fc1_b","fc2_w","fc2_b","attn_q","conv6_w","conv6_b"]:
    a=np.asarray(W[key])
    print(key, "range", (a.min(),a.max()), "mean/std", (a.mean(),a.std()), "norm", np.linalg.norm(a))
print("fc1 singular values",svd(A,compute_uv=False)[:40])
print("fc2 singular values",svd(B,compute_uv=False))
print("fc2 bias",B[:,-1])
print("fc2 row means",B[:,:-1].mean(1))
print("fc2 row norms",np.linalg.norm(B[:,:-1],axis=1))
print("fc2 row cosines:\n", B[:,:-1]@B[:,:-1].T/np.outer(np.linalg.norm(B[:,:-1],axis=1),np.linalg.norm(B[:,:-1],axis=1)))
print("fc2 row Gram:\n",B@B.T)
print("mislabels:\n",W["mislabel_matrix"])
np.savez("/work/head_original.npz",A=A,B=B)
