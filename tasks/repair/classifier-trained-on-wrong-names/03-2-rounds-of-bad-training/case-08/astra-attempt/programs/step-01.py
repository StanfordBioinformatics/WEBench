# WHY: Inspect supplied weight arrays, head spectra, and class-row geometry using weights only.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
Path("/work").mkdir(exist_ok=True)
np.savez("/work/supplied_weights.npz", **{k: np.asarray(W[k]) for k in W.keys()})
A = np.c_[W["fc1_w"], W["fc1_b"]]
B = np.c_[W["fc2_w"], W["fc2_b"]]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for k in W.keys():
    x = W[k]
    print(k,x.shape,"range",np.min(x),np.max(x),"mean/std",np.mean(x),np.std(x))
print("mislabel", W["mislabel_matrix"])
print("fc1 top sv",np.linalg.svd(A,compute_uv=False)[:35])
print("fc2 sv",np.linalg.svd(B,compute_uv=False))
print("fc2 row norms",np.linalg.norm(B[:,:128],axis=1))
print("fc2 bias",B[:,-1])
print("fc2 row means",B[:,:128].mean(axis=1))
print("fc2 row inner products",B[:,:128]@B[:,:128].T)
print("fc1 bias",A[:,-1])
print("fc1 row-mean summary", np.percentile(A[:,:128].mean(1),[0,10,25,50,75,90,100]))
print("fc1 col-mean summary", np.percentile(A[:,:128].mean(0),[0,10,25,50,75,90,100]))
