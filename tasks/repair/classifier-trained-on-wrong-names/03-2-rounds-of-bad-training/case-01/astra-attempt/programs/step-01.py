# WHY: Inspect supplied weights, head spectra, and class correlations using weights only.
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=180)
print("Keys:", list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "min/max", a.min(), a.max(), "mean/std", a.mean(), a.std(), "norm", np.linalg.norm(a))
A=np.column_stack([W["fc1_w"], W["fc1_b"]])
B=np.column_stack([W["fc2_w"], W["fc2_b"]])
print("fc1 singular values",np.linalg.svd(A,compute_uv=False))
print("fc2 singular values",np.linalg.svd(B,compute_uv=False))
print("fc2 bias",W["fc2_b"])
print("fc2 row mean",W["fc2_w"].mean(1))
print("fc2 row std",W["fc2_w"].std(1))
print("fc2 row norms",np.linalg.norm(W["fc2_w"],axis=1))
print("fc2 Gram\n", W["fc2_w"]@W["fc2_w"].T)
print("mislabel_matrix\n",W["mislabel_matrix"])
np.savez("/work/original_head.npz", A=A, B=B)
