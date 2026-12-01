# WHY: Inspect supplied weights and weight-only statistics to characterize the damaged head.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for name in ["fc1_w","fc1_b","fc2_w","fc2_b","attn_q"]:
    a=np.asarray(W[name])
    print(name,a.shape,"min/max",a.min(),a.max(),"mean/std",a.mean(),a.std(),"norm",np.linalg.norm(a))
A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
B=np.asarray(W["fc2_w"]); c=np.asarray(W["fc2_b"])
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("fc2 bias:",c)
print("fc2 row means:",B.mean(1))
print("fc2 row std:",B.std(1))
print("fc2 row norms:",np.linalg.norm(B,axis=1))
print("fc2 Gram:",B@B.T)
print("fc1 singular values:",np.linalg.svd(A,compute_uv=False))
print("mislabels:",W["mislabel_matrix"])
Path("/work").mkdir(exist_ok=True)
np.savez("/work/head.npz",A=A,b=b,B=B,c=c)
