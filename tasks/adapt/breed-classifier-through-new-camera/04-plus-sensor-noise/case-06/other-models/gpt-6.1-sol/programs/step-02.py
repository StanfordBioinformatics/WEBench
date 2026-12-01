# WHY: Analyze camera conditioning and first-layer filter structure; no network is evaluated.
import numpy as np
from scipy import linalg
z=np.load("/work/source_arrays.npz")
A=float(z["cam_gain"][0])*z["cam_mix"]
gam=z["cam_gamma"]
K=z["conv1_w"]
dc=K.sum((2,3))
print("A:",A)
print("A singular values:",np.linalg.svd(A)[1])
print("A inverse:",np.linalg.inv(A))
print("gamma-weighted Jacobian:",gam[:,None]*A)
print("input u intervals:", np.stack((.5-.5*A.sum(1),.5+.5*A.sum(1)),1))
print("blur sigma:",np.sqrt((z["cam_blur"]*np.arange(-5,6)**2).sum()))
print("filter id, norm, RGB DC, height freq moment, width freq moment:")
for i,k in enumerate(K):
    dh=np.diff(k,axis=1)
    dw=np.diff(k,axis=2)
    print(i,round(np.linalg.norm(k),3),np.round(dc[i],3),
          round(np.linalg.norm(dh)/np.linalg.norm(k),3),
          round(np.linalg.norm(dw)/np.linalg.norm(k),3))
print("RGB channel weight covariance:",np.einsum("ochw,odhw->cd",K,K))
print("Spatial energy:")
print((K*K).sum((0,1)))
print("spatial Gram:")
flat=K.reshape(96,15)
ev,vec=np.linalg.eigh(flat.T@flat)
print("top eigenvalues",ev[-10:])
for i in [-1,-2,-3,-4,-5]:
    print("spatial eig",i, np.round(vec[:,i].reshape(3,5),3))
