# WHY: Analyze only camera equations and spatial weight tensors to design an inverse-camera transformation.
import numpy as np
from scipy.linalg import svdvals
z = np.load("/work/source_arrays.npz")
w = z["conv1_w"]
A = z["cam_gain"][0] * z["cam_mix"]
gamma = z["cam_gamma"]
print("Camera linear map:\n", A)
print("Singular values:", svdvals(A))
print("Inverse mid-grey Jacobian:\n", np.linalg.inv(gamma[:,None]*A))
r = A.sum(axis=1)
lo, hi = (1-r)/2, (1+r)/2
yl, yh = .5*(2*lo)**gamma, .5*(2*hi)**gamma
print("u intervals:", np.stack((lo,hi),axis=1))
print("y intervals:", np.stack((yl,yh),axis=1))
print("Blur variance:", (z["cam_blur"]*np.arange(-5,6)**2).sum())
print("First-layer spatial RMS:\n", np.sqrt(np.mean(w*w,axis=(0,1))))
print("Per-filter norm, RGB DC sums, spatial zero-DC energy fraction:")
for i in range(32):
    dc = w[i].sum(axis=(1,2))
    centered = w[i]-w[i].mean(axis=(1,2), keepdims=True)
    print(i, np.round(np.linalg.norm(w[i]),4), np.round(dc,4),
          np.round(np.sum(centered**2)/np.sum(w[i]**2),4))
print("Spatial separability singular values:",
      np.round(svdvals(w.transpose(2,0,1,3).reshape(3,-1)),4),
      np.round(svdvals(w.transpose(3,0,1,2).reshape(5,-1)),4))
print("Example spatial filters (RGB sum):\n", np.round(w.sum(axis=1)[:12],3))
