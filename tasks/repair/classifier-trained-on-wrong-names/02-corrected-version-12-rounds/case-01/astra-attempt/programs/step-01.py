# WHY: Inspect supplied head weights and their group geometry without running the network.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
print(type(W))
print("keys", list(W.keys()))
for name in ["fc1_w","fc1_b","fc2_w","fc2_b","attn_q","mislabel_matrix"]:
    a=np.asarray(W[name])
    print(name, a.shape, "min/max",a.min(),a.max(),"mean/std",a.mean(),a.std(),"norm",np.linalg.norm(a))
A=np.c_[W["fc1_w"],W["fc1_b"]]
B=np.c_[W["fc2_w"],W["fc2_b"]]
print("fc2 biases",W["fc2_b"])
print("fc2 row means",W["fc2_w"].mean(1))
print("fc2 row norms",np.linalg.norm(W["fc2_w"],axis=1))
print("fc2 cosine\n",W["fc2_w"]@W["fc2_w"].T/np.outer(np.linalg.norm(W["fc2_w"],axis=1),np.linalg.norm(W["fc2_w"],axis=1)))
print("fc2 singular values",np.linalg.svd(B,compute_uv=False))
print("fc1 singular values",np.linalg.svd(A,compute_uv=False))
print("mislabel\n",W["mislabel_matrix"])
np.savez("/work/original_head.npz", A=A, B=B)
