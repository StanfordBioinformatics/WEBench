# WHY: Inspect supplied weight tensors and head statistics without running the network.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for name in ("fc1_w","fc1_b","fc2_w","fc2_b","attn_q","mislabel_matrix"):
    x=np.asarray(W[name])
    print(name, x.shape, "min/max",x.min(),x.max(),"mean/std",x.mean(),x.std())
A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
B=np.asarray(W["fc2_w"]); c=np.asarray(W["fc2_b"])
np.set_printoptions(precision=5, suppress=True, linewidth=180)
print("fc2 row means",B.mean(1))
print("fc2 row std",B.std(1))
print("fc2 row norms",np.linalg.norm(B,axis=1))
print("fc2 biases",c)
print("fc1 bias",b)
print("fc1 singular values",np.linalg.svd(A,compute_uv=False))
print("fc2 centered-row singular values",np.linalg.svd(B-B.mean(1,keepdims=True),compute_uv=False))
print("mislabels",W["mislabel_matrix"])
Path("/work").mkdir(exist_ok=True)
np.savez("/work/source_weights.npz", **{k:np.asarray(v) for k,v in W.items()})
