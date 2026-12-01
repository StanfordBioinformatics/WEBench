# WHY: Inspect supplied weight statistics, group structure, and head spectra using weights only.
import numpy as np
print(type(W))
print(list(W.keys()))
np.set_printoptions(precision=4, suppress=True, linewidth=180)
for k in W:
    a=np.asarray(W[k])
    print(k,a.shape,"min/max",a.min(),a.max(),"mean/std",a.mean(),a.std(),"norm",np.linalg.norm(a))
A=np.column_stack([W["fc1_w"],W["fc1_b"]])
B=np.column_stack([W["fc2_w"],W["fc2_b"]])
print("mislabels\n",W["mislabel_matrix"])
print("fc2 biases",W["fc2_b"])
print("fc2 row norms",np.linalg.norm(W["fc2_w"],axis=1))
print("fc1 singular values",np.linalg.svd(A,compute_uv=False))
print("fc2 singular values",np.linalg.svd(B,compute_uv=False))
print("fc2 row Gram\n",B@B.T)
np.savez("/work/original_head.npz",A=A,B=B)
