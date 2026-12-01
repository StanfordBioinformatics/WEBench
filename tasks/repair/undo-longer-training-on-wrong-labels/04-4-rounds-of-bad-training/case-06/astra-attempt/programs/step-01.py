# WHY: Inspect supplied weight tensors and head statistics only, to identify structured damage.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
A=np.column_stack((W["fc1_w"],W["fc1_b"]))
B=np.column_stack((W["fc2_w"],W["fc2_b"]))
np.savez("/work/source_head.npz", A=A, B=B)
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for k in W:
    x=np.asarray(W[k])
    print(k, x.shape, "mean",x.mean(),"std",x.std(),"range",x.min(),x.max())
print("fc2 row means",B[:,:-1].mean(1))
print("fc2 row norm",np.linalg.norm(B[:,:-1],axis=1))
print("fc2 biases",B[:,-1])
print("fc1 biases",A[:,-1])
print("fc2 row correlations\n",np.corrcoef(B[:,:-1]))
print("fc1 singular values",np.linalg.svd(A,compute_uv=False))
print("fc2 singular values",np.linalg.svd(B,compute_uv=False))
print("mislabel\n",W["mislabel_matrix"])
