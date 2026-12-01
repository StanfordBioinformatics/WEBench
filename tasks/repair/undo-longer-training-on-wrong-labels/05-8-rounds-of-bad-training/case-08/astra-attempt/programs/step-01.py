# WHY: Inspect the supplied head and label mapping using weight-only statistics.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("W type", type(W))
print("keys", list(W.keys()))
np.savez("/work/source_weights.npz", **{k: np.asarray(v) for k,v in W.items()})
A=np.c_[W["fc1_w"],W["fc1_b"]]
B=np.c_[W["fc2_w"],W["fc2_b"]]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("mapping\n", W["mislabel_matrix"])
print("fc1 quantiles",np.quantile(A,[0,.01,.1,.25,.5,.75,.9,.99,1]))
print("fc1 row norms",np.linalg.norm(A,axis=1))
print("fc1 bias",W["fc1_b"])
print("fc2 row norms",np.linalg.norm(B,axis=1))
print("fc2 bias",W["fc2_b"])
print("fc2 row means", B[:,:128].mean(1))
print("fc2 singular values",np.linalg.svd(B,compute_uv=False))
print("fc1 singular values",np.linalg.svd(A,compute_uv=False)[:40])
print("fc2 cosine\n",(B@B.T)/np.outer(np.linalg.norm(B,axis=1),np.linalg.norm(B,axis=1)))
print("fc2 rows\n",B[:,:24])
