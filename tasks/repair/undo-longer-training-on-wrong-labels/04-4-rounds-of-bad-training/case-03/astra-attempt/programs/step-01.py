# WHY: Inspect only supplied weight arrays and head geometry to identify possible fine-tuning damage.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
C=np.asarray(W["fc2_w"]); d=np.asarray(W["fc2_b"])
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for name in ["fc1_w","fc1_b","fc2_w","fc2_b","attn_q"]:
    v=np.asarray(W[name])
    print(name, v.shape, "min/max",v.min(),v.max(),"mean/std",v.mean(),v.std(),"norm",np.linalg.norm(v))
print("fc2 biases",d)
print("fc2 row means",C.mean(1))
print("fc2 row std",C.std(1))
print("fc2 row norm",np.linalg.norm(C,axis=1))
print("fc2 row cosines",C@C.T/np.outer(np.linalg.norm(C,axis=1),np.linalg.norm(C,axis=1)))
print("fc1 sv",np.linalg.svd(A,compute_uv=False)[:30])
print("fc2 sv",np.linalg.svd(C,compute_uv=False))
print("fc1 bias",b)
print("mislabel",W["mislabel_matrix"])
np.savez("/work/weights.npz",**{k:np.asarray(v) for k,v in W.items()})
