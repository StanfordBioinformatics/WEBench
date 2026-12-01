# WHY: Inspect supplied weights and class/group geometry using weights only.
import numpy as np
print("keys", list(W.keys()))
for k in ["fc1_w","fc1_b","fc2_w","fc2_b","attn_q","mislabel_matrix"]:
    a=np.asarray(W[k])
    print(k, a.shape, "range", (a.min(),a.max()), "mean/std", (a.mean(),a.std()))
    if a.ndim==1 or k=="mislabel_matrix": print(a)
A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
B=np.asarray(W["fc2_w"]); c=np.asarray(W["fc2_b"])
np.set_printoptions(precision=3, suppress=True, linewidth=160)
print("fc1 singular values",np.linalg.svd(A,compute_uv=False))
print("fc2 row norms", np.linalg.norm(B,axis=1))
print("fc2 row means", B.mean(axis=1))
print("fc2 Gram", B@B.T)
print("fc2 row correlations",np.corrcoef(B))
print("fc2 singular",np.linalg.svd(np.c_[B,c],compute_uv=False))
print("fc1 bias norm",np.linalg.norm(b))
