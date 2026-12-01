# WHY: Analyze blur frequencies and first-layer filter structure; no network is run.
import numpy as np
from scipy.fft import dctn
S=np.load("/work/source_weights.npz")
b=np.load("/work/cam_blur.npy")
t=np.arange(-5,6)
print("blur sigma", np.sqrt(np.sum(b*t*t)))
freq=np.array([0,.125,.25,.375,.5,.625,.75,.875,1.])*np.pi
print("frequencies / pi",freq/np.pi)
print("blur transfer per axis",np.cos(freq[:,None]*t)@b)
k=S["conv1_w"]
basis=dctn(k,axes=(-2,-1),norm="ortho")
print("conv1 spatial DCT energy")
print(np.round(np.sum(basis**2,axis=(0,1)),3))
print("first-layer filters: norm, DC norm, vertical odd fraction, bias")
for i in range(32):
    norm=np.linalg.norm(k[i])
    odd=(k[i]-k[i,:,::-1,:])/2
    print(i, np.round([norm,np.linalg.norm(k[i].sum((1,2))),np.linalg.norm(odd)/norm,S["conv1_b"][i]],3))
print("color-summed filters, first 16")
print(np.round(k[:16].sum(1),3))
