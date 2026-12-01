# WHY: Inspect weight statistics and head geometry; no network evaluation or behavioral fitting.
import numpy as np
from pathlib import Path
print("W type", type(W))
print("keys", list(W.keys()))
for k in W:
    x=np.asarray(W[k])
    print(k, x.shape, "min/max", (x.min(),x.max()), "mean/std", (x.mean(),x.std()))
A=np.c_[W["fc1_w"], W["fc1_b"]]
B=np.c_[W["fc2_w"], W["fc2_b"]]
np.set_printoptions(precision=4, suppress=True, linewidth=180)
print("fc2 bias:",B[:,-1])
print("fc2 row mean:",B[:,:-1].mean(1))
print("fc2 row std:",B[:,:-1].std(1))
print("fc2 row norm:", np.linalg.norm(B[:,:-1],axis=1))
print("fc2 row correlations:\n", np.corrcoef(B[:,:-1]))
print("fc2 sv",np.linalg.svd(B,compute_uv=False))
print("fc1 sv",np.linalg.svd(A,compute_uv=False)[:30])
print("fc1 bias",A[:,-1])
Path("/work").mkdir(exist_ok=True)
np.savez("/work/head_original.npz",A=A,B=B)
