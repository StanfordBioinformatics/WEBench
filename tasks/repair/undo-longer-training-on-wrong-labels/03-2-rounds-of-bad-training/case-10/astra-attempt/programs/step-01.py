# WHY: Inspect supplied weights and weight-only statistics to design an inverse-drift repair.
import os, numpy as np
os.makedirs("/work", exist_ok=True)
print("keys", list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k,a.shape,"mean",float(a.mean()),"std",float(a.std()),
          "minmax",float(a.min()),float(a.max()))
np.savez("/work/source_weights.npz", **{k:np.asarray(v) for k,v in W.items()})
A=W["fc1_w"]; b=W["fc1_b"]; B=W["fc2_w"]; c=W["fc2_b"]
print("mislabel\n",W["mislabel_matrix"])
print("fc2 row mean/std/norm/bias")
print(np.array([B.mean(1),B.std(1),np.linalg.norm(B,axis=1),c]).T)
print("fc2 row quantiles\n",np.quantile(B,[0,.1,.25,.5,.75,.9,1],axis=1).T)
print("fc1 row mean quantiles",np.quantile(A.mean(1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 col mean quantiles",np.quantile(A.mean(0),[0,.1,.25,.5,.75,.9,1]))
print("fc1 singular values",np.linalg.svd(A,compute_uv=False))
print("fc2 singular values",np.linalg.svd(B,compute_uv=False))
