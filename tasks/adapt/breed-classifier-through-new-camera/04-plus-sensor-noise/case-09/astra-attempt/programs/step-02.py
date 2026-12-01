# WHY: Analyze camera linearization and theoretical spatial spectra; no network is evaluated.
import numpy as np
from scipy.special import factorial
z = np.load("/work/source_arrays.npz")
A = float(z["cam_gain"][0]) * z["cam_mix"]
gam = z["cam_gamma"]
noisevar = z["cam_noise"][0]**2 + 0.5*z["cam_noise"][1]**2
k = z["cam_blur"]
print("Camera linear mixing A:\n", A)
print("Mixing singular values:", np.linalg.svd(A, compute_uv=False))
print("Blur variance per axis:", np.dot(k, np.arange(-5,6)**2))
print("Sensor noise std at midgrey:", np.sqrt(noisevar))
print("Tangent inverse color matrix:\n", np.linalg.inv(np.diag(gam) @ A))
n=512
f = np.fft.fftfreq(n)
fy, fx = np.meshgrid(f, f, indexing="ij")
for alpha in (1., 1.1, 1.2):
    for f0 in (1/128, 1/64):
        P=(fx*fx+fy*fy+f0*f0)**(-alpha)
        P/=P.mean()
        R=np.fft.ifft2(P).real
        print("spectrum", alpha, f0, "correlations", R[0,1],R[1,1],R[0,2],R[0,8])
# Fixed reference covariance: standardised RGB variance 1 and correlation 0.9.
C = 0.9*np.ones((3,3)) + 0.1*np.eye(3)
s2 = np.diag(A @ C @ A.T)/16 + noisevar
D = gam + 2*gam*(gam-1)*(gam-2)*s2
d = 4*gam*(gam-1)*s2
print("Reference linearized slopes:", D)
print("Reference standardized response offsets:", d)
print("Response linearization variances:", s2)
w=z["conv1_w"]
print("First-layer channelwise squared weight:", np.sum(w*w,axis=(0,2,3)))
print("First-layer row norms:", np.sqrt(np.sum(w*w,axis=(1,2,3))))
