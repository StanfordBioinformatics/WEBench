# WHY: Inspect supplied weight statistics and head decompositions without running the network.
import numpy as np
from pathlib import Path
print("W type",type(W))
print("keys", list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k,a.shape,"min/max",float(a.min()),float(a.max()),"mean/std",float(a.mean()),float(a.std()),"norm",float(np.linalg.norm(a)))
A=np.c_[W["fc1_w"], W["fc1_b"]]
B=np.c_[W["fc2_w"], W["fc2_b"]]
np.savez("/work/head_original.npz", A=A, B=B)
np.set_printoptions(precision=4,suppress=True,linewidth=170)
print("fc1 singular values",np.linalg.svd(A,compute_uv=False))
print("fc2 singular values",np.linalg.svd(B,compute_uv=False))
print("fc2 row norms",np.linalg.norm(B[:,:128],axis=1))
print("fc2 row means",B[:,:128].mean(axis=1))
print("fc2 biases",B[:,-1])
print("fc2 Gram\n",B[:,:128]@B[:,:128].T)
print("mislabels\n",W["mislabel_matrix"])
