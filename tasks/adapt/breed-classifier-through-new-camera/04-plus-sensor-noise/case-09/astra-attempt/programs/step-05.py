# WHY: Apply an analytic, DC-preserving kernel-norm restoration and inspect
# weight-space errors. This uses no network outputs or activations.
import numpy as np
b=np.load("/work/boundary_design.npz")
s=np.load("/work/source_arrays.npz")
H=b["HD"]+b["alpha"][:,None]*b["HA"]
K=s["conv1_w"].reshape(32,45)
Gx=b["Gx"]; Gy=b["Gy"]; Gyx=b["Gyx"]
orig=np.einsum("oi,ij,oj->o",K,Gx,K)
out=np.einsum("oi,ij,oj->o",H,Gy,H)
cross=np.einsum("oi,ij,oj->o",H,Gyx,K)
bias=s["conv1_b"]-np.einsum("ocp,c,p->o",H.reshape(32,3,15),b["d"],b["coverage"])
print("Weighted source kernel norms:",np.round(np.sqrt(orig),3))
print("Restored/source norm ratios:",np.round(np.sqrt(out/orig),6))
print("Relative kernel errors:",np.round(np.sqrt(np.maximum(out+orig-2*cross,0)/orig),3))
print("New conv1 coefficient range:",H.min(),H.max())
print("Bias correction:",np.round(bias-s["conv1_b"],4))
print("Constant-colour coefficient error:",
      np.max(np.abs(H.reshape(32,3,15).sum(2)@b["T"]-s["conv1_w"].sum((2,3)))))
np.savez("/work/restored_kernel.npz",conv1_w=H.reshape(32,3,3,5),conv1_b=bias)
