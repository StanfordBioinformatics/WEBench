# WHY: Analyze spatial frequency content of stored kernels and the camera,
# to design a finite-support inverse-filter transformation without running a network.
import numpy as np
from scipy.fft import dctn
z = np.load("/work/source_weights.npz")
b = z["cam_blur"]
t = np.arange(-5,6)
print("Blur variance per axis:", np.sum(b*t*t))
om = np.array([0,.25,.5,.75,1,1.25,1.5,2,2.5,np.pi])
print("omega:", om)
print("blur transfer:", np.cos(om[:,None]*t)@b)
w = z["conv1_w"]
D = dctn(w, axes=(-2,-1), norm="ortho")
print("Conv1 spatial DCT squared energy (3 by 5):")
print(np.sum(D*D, axis=(0,1)))
print("Conv1 per-filter: norm, sum-over-space RGB, bias, spatial-DC energy fraction")
for i in range(32):
    a=w[i]
    print(i, np.round(np.linalg.norm(a),3),
          np.round(a.sum((1,2)),3), np.round(z["conv1_b"][i],3),
          np.round(np.sum(a.sum((1,2))**2)/(15*np.sum(a*a)),3))
for layer in (2,3):
    a=z[f"conv{layer}_w"]
    d=dctn(a, axes=(-2,-1),norm="ortho")
    e=np.sum(d*d,axis=(0,1))
    print("Layer",layer,"normalized spatial DCT energy:",np.round(e/e.sum(),4))
