# WHY: Inspect supplied weight tensors and head geometry without evaluating the network.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print(type(W), list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k,a.shape,"min/max",float(a.min()),float(a.max()),"mean/std",float(a.mean()),float(a.std()))
A=np.column_stack([W["fc1_w"],W["fc1_b"]])
B=np.column_stack([W["fc2_w"],W["fc2_b"]])
np.savez("/work/source_weights.npz",**{k:np.asarray(W[k]) for k in W})
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("mislabels\n",W["mislabel_matrix"])
print("fc2 weight row norms",np.linalg.norm(B[:,:128],axis=1))
print("fc2 weight row means",B[:,:128].mean(axis=1))
print("fc2 bias",B[:,-1])
print("fc2 singulars",np.linalg.svd(B,compute_uv=False))
print("fc1 singulars",np.linalg.svd(A,compute_uv=False))
print("fc2 row cosines\n", (B[:,:128]@B[:,:128].T)/np.outer(np.linalg.norm(B[:,:128],axis=1),np.linalg.norm(B[:,:128],axis=1)))
