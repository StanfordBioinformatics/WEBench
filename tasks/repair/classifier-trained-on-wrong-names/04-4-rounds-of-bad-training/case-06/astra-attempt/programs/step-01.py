# WHY: Inspect supplied weights and head statistics to identify relabelling-related structure.
import numpy as np
from pathlib import Path
print("keys", list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "min/max", float(a.min()),float(a.max()),
          "mean/std",float(a.mean()),float(a.std()),"norm",float(np.linalg.norm(a)))
np.savez("/work/source_weights.npz", **{k:np.asarray(W[k]) for k in W})
A=np.asarray(W['fc1_w']); a=np.asarray(W['fc1_b'])
B=np.asarray(W['fc2_w']); b=np.asarray(W['fc2_b'])
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("fc2 bias",b)
print("fc2 row mean",B.mean(1))
print("fc2 row std",B.std(1))
print("fc2 row norm",np.linalg.norm(B,axis=1))
print("fc1 row mean quantiles",np.quantile(A.mean(1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 bias",a)
print("fc2 row Gram\n",B@B.T)
print("mislabel\n",W['mislabel_matrix'])
print("fc1 singular values",np.linalg.svd(A,compute_uv=False))
print("fc2 singular values",np.linalg.svd(B,compute_uv=False))
