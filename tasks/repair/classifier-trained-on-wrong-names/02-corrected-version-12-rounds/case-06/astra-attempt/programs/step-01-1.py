# WHY: Inspect the supplied weights and group structure without evaluating the network.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
print("Arrays:", list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "mean/std", a.mean(), a.std(), "range", a.min(), a.max())
A = np.c_[W["fc1_w"], W["fc1_b"]]
B = np.c_[W["fc2_w"], W["fc2_b"]]
print("mislabel_matrix:\n", W["mislabel_matrix"])
print("fc1 singular values:\n", np.linalg.svd(A, compute_uv=False))
print("fc2 singular values:\n", np.linalg.svd(B, compute_uv=False))
print("fc2 row norms:", np.linalg.norm(B,axis=1))
print("fc2 biases:", W["fc2_b"])
print("fc2 row means:", np.mean(W["fc2_w"],axis=1))
print("fc2 row dot products:\n", B@B.T)
print("fc2 row cosine:\n", B@B.T / np.linalg.norm(B,axis=1)[:,None] / np.linalg.norm(B,axis=1)[None,:])
np.savez("/work/weights.npz", **{k:np.asarray(v) for k,v in W.items()})
