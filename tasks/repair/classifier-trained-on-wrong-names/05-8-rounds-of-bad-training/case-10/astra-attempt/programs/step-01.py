# WHY: Inspect only supplied weight tensors, their spectra and group geometry to identify a plausible repair mechanism.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
print("keys", list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "mean/std", np.mean(a), np.std(a), "norm", np.linalg.norm(a))
A=np.c_[W["fc1_w"], W["fc1_b"]]
B=np.c_[W["fc2_w"], W["fc2_b"]]
print("fc1 singular values",np.linalg.svd(A, compute_uv=False))
print("fc2 singular values",np.linalg.svd(B, compute_uv=False))
print("fc2 biases", B[:,-1])
print("fc2 row means", B[:,:-1].mean(1))
print("fc2 row std", B[:,:-1].std(1))
print("fc2 weight Gram\n", B[:,:-1] @ B[:,:-1].T)
print("mislabel\n",W["mislabel_matrix"])
np.savez("/work/original.npz", **{k:np.asarray(v) for k,v in W.items()})
