# WHY: Inspect only supplied weight tensors and their geometry to diagnose head damage.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
Path("/work").mkdir(exist_ok=True)
np.savez("/work/source_weights.npz", **{k:np.asarray(W[k]) for k in W})
A = np.asarray(W["fc1_w"]); a = np.asarray(W["fc1_b"])
B = np.asarray(W["fc2_w"]); b = np.asarray(W["fc2_b"])
np.set_printoptions(precision=5, suppress=True, linewidth=180)
print("mislabel\n", W["mislabel_matrix"])
for name, v in [("A",A),("a",a),("B",B),("b",b)]:
    print(name, "range",v.min(),v.max(),"mean std",v.mean(),v.std(),"norm",np.linalg.norm(v))
print("fc2 bias",b)
print("fc2 row mean", B.mean(1))
print("fc2 row std", B.std(1))
print("fc2 row positive fractions", (B>0).mean(1))
print("fc2 row inner products\n",B@B.T)
print("fc2 singular values",np.linalg.svd(B,compute_uv=False))
print("fc1 singular values",np.linalg.svd(A,compute_uv=False)[:24])
print("fc1 row means summary",np.quantile(A.mean(1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 column means summary",np.quantile(A.mean(0),[0,.1,.25,.5,.75,.9,1]))
print("fc1 bias",a)
print("fc2 weights first 20 columns\n",B[:,:20])
