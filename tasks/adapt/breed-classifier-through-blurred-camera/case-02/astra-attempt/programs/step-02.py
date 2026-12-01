# WHY: Analyze camera and filter coefficients only, to guide a finite-support inverse-filter design.
import numpy as np
z = np.load("/work/source_arrays.npz")
b = z["cam_blur"]
t = np.arange(-5,6)
print("blur variance", np.dot(b,t*t))
om = np.linspace(0,np.pi,17)
print("omega/pi, blur response")
print(np.column_stack((om/np.pi,np.cos(om[:,None]*t) @ b)))
w = z["conv1_w"]
print("conv1 channel-spatial singular values:", np.linalg.svd(w.reshape(32,-1),compute_uv=False))
print("conv1 channel DC and norm:")
print(np.column_stack((w.sum((2,3)),np.linalg.norm(w.reshape(32,-1),axis=1), z["conv1_b"])))
# Orthonormal polynomial bases expose gradient, curvature, and higher-order coefficients.
qy = np.linalg.qr(np.vander(np.arange(-1,2,dtype=float),3,increasing=True))[0]
qx = np.linalg.qr(np.vander(np.arange(-2,3,dtype=float),5,increasing=True))[0]
coef = np.einsum("ockl,ka,lb->ocab", w, qy, qx)
print("Spatial polynomial energy by vertical degree x horizontal degree:")
print(np.sum(coef**2,axis=(0,1)))
print("conv1 RGB sum kernels:")
for i in range(32):
    print(i, np.round(w[i].sum(0),3))
