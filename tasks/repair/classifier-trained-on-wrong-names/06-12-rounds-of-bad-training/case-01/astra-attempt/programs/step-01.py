# WHY: Inspect supplied weights and head geometry; no inputs or network activations are computed.
import numpy as np
print("Arrays:", list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "min/max", (a.min(),a.max()), "mean/std", (a.mean(),a.std()), "norm", np.linalg.norm(a))
A=np.c_[W["fc1_w"],W["fc1_b"]]
B=np.c_[W["fc2_w"],W["fc2_b"]]
np.savez("/work/original_head.npz", A=A, B=B)
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("Mislabels\n",W["mislabel_matrix"])
print("fc2 biases",W["fc2_b"])
print("fc1 biases",W["fc1_b"])
print("fc1 singular values",np.linalg.svd(A,compute_uv=False))
print("fc2 row norms",np.linalg.norm(B,axis=1))
print("fc2 weight row cosine\n", (W["fc2_w"]@W["fc2_w"].T)/np.outer(np.linalg.norm(W["fc2_w"],axis=1),np.linalg.norm(W["fc2_w"],axis=1)))
print("fc2 row means",W["fc2_w"].mean(1))
print("fc2 singular values",np.linalg.svd(B,compute_uv=False))
