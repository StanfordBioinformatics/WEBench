# WHY: Inspect supplied camera matrices and weight-only statistics to guide an analytic reconstruction.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print("Array names:", list(W.keys()))
cam = np.asarray(W["cam_resp"])
np.set_printoptions(precision=7, suppress=True, linewidth=140)
print("Camera:\n",cam)
for i in range(2):
    for j in range(2):
        C=cam[i,j]
        print("Site",i,j,"singular values",np.linalg.svd(C,compute_uv=False),"row sums",C.sum(1))
w=np.asarray(W["conv1_w"])
print("conv1 mean/std",w.mean(),w.std())
print("conv1 spatial Gram:\n",np.einsum('ocij,ockl->ijkl',w,w).reshape(4,4))
print("conv1 colour Gram:\n",np.einsum('ocij,odij->cd',w,w))
print("BN1 mean range",np.min(W["bn1_mean"]),np.max(W["bn1_mean"]))
print("BN1 variance quantiles",np.quantile(W["bn1_var"],[0,.1,.5,.9,1]))
np.savez("/work/source_arrays.npz",**{k:np.asarray(v,dtype=np.float64) for k,v in W.items()})
