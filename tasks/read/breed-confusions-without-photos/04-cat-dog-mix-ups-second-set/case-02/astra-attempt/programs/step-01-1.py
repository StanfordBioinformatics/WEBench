# WHY: Inspect supplied weight arrays and head geometry; this computes only weight statistics.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "min/max",float(a.min()),float(a.max()),"mean/std",float(a.mean()),float(a.std()))
Path("/work").mkdir(exist_ok=True)
np.savez("/work/weights_copy.npz", **{k:np.asarray(W[k]) for k in W})
A=np.asarray(W["fc2_w"])
print("fc2 biases",W["fc2_b"])
print("fc2 cosine\n",np.round(A@A.T/np.outer(np.linalg.norm(A,axis=1),np.linalg.norm(A,axis=1)),3))
print("fc2 singular values",np.linalg.svd(A,compute_uv=False))
