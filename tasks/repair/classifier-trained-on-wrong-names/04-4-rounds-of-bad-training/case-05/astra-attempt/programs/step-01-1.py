# WHY: Inspect supplied weight arrays, head statistics, and spectra without evaluating the network.
import numpy as np
from pathlib import Path
np.set_printoptions(precision=4, suppress=True, linewidth=160)
print("Keys:", list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k,a.shape,"norm",np.linalg.norm(a),"mean",a.mean(),"std",a.std(),"range",a.min(),a.max())
A=np.column_stack([W["fc1_w"],W["fc1_b"]])
B=np.column_stack([W["fc2_w"],W["fc2_b"]])
groups=[[0,3,6,7],[1,2,4,11],[5,8,9,10]]
print("fc2 biases",W["fc2_b"])
print("fc1 biases",W["fc1_b"])
print("fc2 row means",W["fc2_w"].mean(1))
print("fc2 row norms",np.linalg.norm(W["fc2_w"],axis=1))
print("fc2 row Gram\n",W["fc2_w"]@W["fc2_w"].T)
print("fc1 singular values",np.linalg.svd(A,compute_uv=False))
print("fc2 singular values",np.linalg.svd(B,compute_uv=False))
print("mislabel\n",W["mislabel_matrix"])
np.savez("/work/source_weights.npz",**{k:np.asarray(v) for k,v in W.items()})
