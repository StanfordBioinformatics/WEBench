# WHY: Inspect supplied weight tensors and head geometry using weights only.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print(type(W))
print("keys", list(W.keys()))
for k in W:
    x=np.asarray(W[k])
    print(k, x.shape, "norm", np.linalg.norm(x), "min/max", x.min(), x.max())
A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"])
B=np.asarray(W["fc2_w"]); b=np.asarray(W["fc2_b"])
np.set_printoptions(precision=4, suppress=True, linewidth=180)
print("fc2 bias", b)
print("fc2 row norms", np.linalg.norm(B,axis=1))
print("fc2 mean", B.mean(axis=1))
print("fc2 cosine\n", (B@B.T)/np.outer(np.linalg.norm(B,axis=1),np.linalg.norm(B,axis=1)))
print("fc2 svals", np.linalg.svd(B,compute_uv=False))
print("fc1 svals", np.linalg.svd(A,compute_uv=False))
print("fc1 bias",a)
print("mislabel matrix\n",W["mislabel_matrix"])
np.savez("/work/weights.npz", **{k:np.asarray(W[k]) for k in W})
