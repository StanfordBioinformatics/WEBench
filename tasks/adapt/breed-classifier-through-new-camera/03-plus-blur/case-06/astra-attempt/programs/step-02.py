# WHY: Analyze only camera equations and convolution weights to guide an analytic inverse-camera design.
import numpy as np
z=np.load("/work/source_weights.npz")
w=z["conv1_w"]; b=z["conv1_b"]
M=z["cam_gain"][0]*z["cam_mix"]; gam=z["cam_gamma"]
k=z["cam_blur"]; t=np.arange(-5,6)
print("camera linear map:\n",M)
print("singular values:", np.linalg.svd(M,compute_uv=False))
print("blur variance:", (t*t)@k)
print("per-channel u intervals:", np.c_[.5-.5*M.sum(1), .5+.5*M.sum(1)])
print("DC gain of source filters, source bias, spatial-detail norm:")
dc=w.sum((2,3))
detail=np.linalg.norm((w-w.mean((2,3),keepdims=True)).reshape(32,-1),axis=1)
for i in range(32):
    print(i, np.round(dc[i],4), round(float(b[i]),4), round(float(detail[i]),4))
print("First-layer weight-space singular values:",np.linalg.svd(w.reshape(32,-1),compute_uv=False))
print("Spatial power by Fourier radii, for diagnostics only:")
n=128
F=np.fft.fft2(w,s=(n,n),axes=(-2,-1))
freq=2*np.pi*np.fft.fftfreq(n)
r=np.sqrt(freq[:,None]**2+freq[None,:]**2)
P=np.sum(abs(F)**2,axis=(0,1))
for lo,hi in zip([0,.5,1,1.5,2,2.5,3],[.5,1,1.5,2,2.5,3,4.5]):
    mask=(r>=lo)&(r<hi)
    print(lo,hi,P[mask].sum()/P.sum())
