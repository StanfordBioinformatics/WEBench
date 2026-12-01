# WHY: Inspect source filter structure and frequency energy; this computes no network activations.
import numpy as np
W=np.load("/work/source_arrays.npz")
k=W["conv1_w"]
for i in range(32):
    print(i, "luminance kernel:\n", np.round(k[i].sum(0),3))
n=128
fy=np.fft.fftfreq(n)*2*np.pi
fx=fy.copy()
power=np.abs(np.fft.fft2(k,s=(n,n),axes=(-2,-1)))**2
r=np.sqrt(fy[:,None]**2+fx[None,:]**2)
print("fraction of source kernel spectral energy below radial frequency:")
for limit in [.2,.3,.4,.5,.7,1]:
    print(limit, float(power[:,:,(r<limit*np.pi)].sum()/power.sum()))
print("conv2 spatial summed squares:\n", np.round((W["conv2_w"]**2).sum((0,1)),4))
