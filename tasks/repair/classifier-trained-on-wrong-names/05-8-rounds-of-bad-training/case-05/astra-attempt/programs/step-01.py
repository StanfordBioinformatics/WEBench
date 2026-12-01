# WHY: Inspect supplied weight statistics and head geometry without running the network.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "min/max", float(a.min()), float(a.max()),
          "mean/std", float(a.mean()), float(a.std()), "norm", float(np.linalg.norm(a)))
A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
B=np.asarray(W["fc2_w"]); c=np.asarray(W["fc2_b"])
np.set_printoptions(precision=4,suppress=True,linewidth=160)
print("fc2 biases:",c)
print("fc2 row means:",B.mean(1))
print("fc2 row norms:",np.linalg.norm(B,axis=1))
print("fc2 centered row norms:",np.linalg.norm(B-B.mean(1,keepdims=True),axis=1))
print("fc2 row Gram:\n",B@B.T)
print("fc1 singular values:",np.linalg.svd(A,compute_uv=False))
print("fc2 singular values:",np.linalg.svd(B,compute_uv=False))
print("mislabels:\n",np.asarray(W["mislabel_matrix"]))
np.savez("/work/head_original.npz",A=A,b=b,B=B,c=c)
